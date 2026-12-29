//! Keeps a value that was made from a slice of members, for the next time that slice comes along,
//! and drops it as soon as any of the members is dropped, on whatever thread.
//!
//! [`with_value`] neither locks nor writes to shared memory if the calling thread used the value
//! before. It needs no such protection, because of what a borrow means:
//!
//! - A value is only taken away when a [`Member`] it was made from is dropped, see
//!   [`Entry::revoke`]. Nothing else ends it but the last `Arc` of its entry.
//! - It is only read through [`Entry::value_for`], which compares the address of every member with
//!   those the value was made from. They are all borrowed until the read ends, so none of them can
//!   be dropped in the meantime.
//! - A member with the same address as one of them is that one. Had the old one been dropped, the
//!   entry would have been revoked before its memory was free for another. A [`Member`] is a box
//!   that never gives away what is in it, so it cannot move either.
//!
//! What a thread keeps of a revoked entry is the addresses, until it uses a new value or ends.

use std::{
    cell::{Cell, RefCell, UnsafeCell},
    ops::Deref,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, Weak,
        atomic::{AtomicBool, Ordering},
    },
    thread::LocalKey,
};

/// How many slices with a member in common can take turns without having their values made again.
const KEPT: usize = 16;
/// How many values a thread can find without a lock, a power of two. Many more than it mostly uses,
/// so that they rarely want the same slot.
const SLOTS: usize = 64;
/// In how many slots a value can be.
const PROBES: usize = 8;

/// Something with a [`Member`] in it.
pub(crate) trait HasMember {
    type Data;
    /// What gets made from a slice of these.
    type Value: 'static;
    fn member(&self) -> &Member<Self::Data, Self::Value>;
}

/// Data that values can be made from.
pub(crate) struct Member<D, V>(Box<Inner<D, V>>);

struct Inner<D, V> {
    data: D,
    /// Every entry with this member that may still have its value.
    entries: Mutex<Vec<Weak<Entry<V>>>>,
    /// Held while making a value for a slice that starts with this member.
    making: Mutex<()>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Nothing here is left half done by a panic.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<D, V> Member<D, V> {
    pub(crate) fn new(data: D) -> Self {
        Self(Box::new(Inner { data, entries: Mutex::default(), making: Mutex::default() }))
    }

    #[inline]
    fn address(&self) -> usize {
        (&raw const *self.0).addr()
    }

    /// Adds `entry`, and stops keeping the oldest others with this member if there are too many.
    /// Without that, members that are added one by one, with a value made after each, would leave
    /// one for every number of them. A thread that has one in its cache can use it until it adds
    /// another.
    fn join(&self, entry: &Arc<Entry<V>>) {
        let mut entries = lock(&self.0.entries);
        entries.retain(|other| other.strong_count() > 0);
        entries.push(Arc::downgrade(entry));
        let old = entries.len().saturating_sub(KEPT);
        let old: Vec<_> = entries[..old].iter().filter_map(Weak::upgrade).collect();
        drop(entries);
        old.iter().for_each(|old| old.let_go());
    }
}

impl<D, V> Deref for Member<D, V> {
    type Target = D;
    #[inline]
    fn deref(&self) -> &D {
        &self.0.data
    }
}

/// The clone is another member, that nothing was made from yet.
impl<D: Clone, V> Clone for Member<D, V> {
    fn clone(&self) -> Self {
        Self::new(self.0.data.clone())
    }
}

impl<D, V> Drop for Member<D, V> {
    fn drop(&mut self) {
        for entry in std::mem::take(&mut *lock(&self.0.entries)) {
            if let Some(entry) = entry.upgrade() {
                // SAFETY: this is a member of the entry, and being dropped, so it is not borrowed.
                unsafe { entry.revoke() };
            }
        }
    }
}

/// A value, and what it was made from.
struct Entry<V> {
    /// Of the members, in order.
    addresses: Box<[usize]>,
    revoked: AtomicBool,
    /// Written only by [`Self::revoke`].
    value: UnsafeCell<Option<V>>,
    /// Itself, so that the value stays when no thread has it in its cache. Every entry has members
    /// that end this when they are dropped.
    kept: Mutex<Option<Arc<Self>>>,
}

// SAFETY: threads share `&V` through `value_for`, which needs `V: Sync`. Any of them may drop the
// value, in `revoke` or with the last `Arc`, which needs `V: Send`. `revoke` has its own rules for
// not doing so while there is a `&V`. All other fields are `Sync`.
unsafe impl<V: Send + Sync> Sync for Entry<V> {}

impl<V> Entry<V> {
    /// The value, if it was made from exactly these members and none of them was dropped.
    #[inline]
    fn value_for<'a, S: HasMember<Value = V>>(&'a self, members: &'a [S]) -> Option<&'a V> {
        if self.addresses.len() != members.len() {
            return None;
        }
        // This runs for every call. With an exit only after every 16, the compiler uses vectors.
        let (addresses, last_addresses) = self.addresses.as_chunks::<16>();
        let (chunks, last_members) = members.as_chunks::<16>();
        let same = addresses.iter().zip(chunks).all(|(addresses, members)| {
            let pairs = addresses.iter().zip(members);
            pairs.fold(0, |differ, (a, m)| differ | (a ^ m.member().address())) == 0
        }) && last_addresses.iter().zip(last_members).all(|(a, m)| *a == m.member().address());
        if !same || self.revoked.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: `members` are at the addresses of those the value was made from, and the entry
        // was not revoked, so they are the same ones: before the memory of one is used again, its
        // drop has set `revoked`, and whoever got hold of the new one sees that. All are borrowed
        // for `'a`, as long as the result, so none is dropped until then, and only that would let
        // `revoke` write to the value.
        unsafe { &*self.value.get() }.as_ref()
    }

    /// Drops the value.
    ///
    /// # Safety
    /// Only for the drop of a member of this entry.
    unsafe fn revoke(&self) {
        // Two members can be dropped at the same time.
        if !self.revoked.swap(true, Ordering::AcqRel) {
            // SAFETY: only one call gets here. There is no reference to the value, because
            // `value_for` only returns one while all members are borrowed.
            // It is dropped where it is, so no copy of it is left behind.
            unsafe { *self.value.get() = None };
        }
        self.let_go();
    }

    /// Leaves the entry to the threads that have it in their cache.
    fn let_go(&self) {
        let kept = lock(&self.kept).take();
        drop(kept);
    }
}

/// The entries a thread used last.
pub(crate) struct Cache<V>([Slot<V>; SLOTS]);

struct Slot<V> {
    /// Tells most entries apart without looking at them.
    key: Cell<u64>,
    /// Borrowed while something looks at the value.
    entry: RefCell<Option<Arc<Entry<V>>>>,
}

impl<V> Cache<V> {
    pub(crate) const fn new() -> Self {
        Self([const { Slot { key: Cell::new(0), entry: RefCell::new(None) } }; SLOTS])
    }

    /// Slices that share the first member mostly end with another one.
    #[inline]
    fn key<S: HasMember<Value = V>>(first: &S, last: &S) -> u64 {
        let ends = first.member().address() ^ last.member().address().rotate_left(20);
        (ends as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    /// The slots where the entry with `key` can be, the best one first.
    #[inline]
    fn slots(&self, key: u64) -> impl Iterator<Item = &Slot<V>> {
        // The upper bits of the product depend on all bits of both addresses.
        let start = (key >> 32) as usize;
        (0..PROBES).map(move |i| &self.0[(start + i) % SLOTS])
    }

    /// Also drops the entries that are not kept any more, which this thread was the last to need.
    fn insert(&self, key: u64, entry: Arc<Entry<V>>) {
        let mut dropped = Vec::new();
        for slot in &self.0 {
            if let Ok(mut old) = slot.entry.try_borrow_mut()
                && old.as_ref().is_some_and(|old| lock(&old.kept).is_none())
            {
                dropped.push(old.take());
            }
        }
        let is_free = |slot: &&Slot<V>| slot.entry.try_borrow().is_ok_and(|old| old.is_none());
        let slot = self.slots(key).find(is_free).or_else(|| self.slots(key).next());
        if let Some(slot) = slot
            && let Ok(mut old) = slot.entry.try_borrow_mut()
        {
            slot.key.set(key);
            dropped.push(old.replace(entry));
        }
        // Now that no slot is borrowed.
        drop(dropped);
    }
}

/// Calls `look` with the value for `members`, made with `make` if there is none. `None` without any
/// members.
#[inline]
pub(crate) fn with_value<S: HasMember, R>(
    cache: &'static LocalKey<Cache<S::Value>>,
    members: &[S],
    make: impl FnOnce() -> S::Value,
    look: impl FnOnce(&S::Value) -> R,
) -> Option<R> {
    let key = Cache::key(members.first()?, members.last()?);
    let mut look = Some(look);
    // There is no cache while the thread ends.
    let result = cache.try_with(|cache| {
        cache.slots(key).filter(|slot| slot.key.get() == key).find_map(|slot| {
            let entry = slot.entry.try_borrow().ok()?;
            let value = entry.as_ref()?.value_for(members)?;
            look.take().map(|look| look(value))
        })
    });
    if let Ok(Some(result)) = result {
        return Some(result);
    }
    let entry = find_or_make(members, make);
    let _ = cache.try_with(|cache| cache.insert(key, Arc::clone(&entry)));
    let value = entry.value_for(members)?;
    look.map(|look| look(value))
}

#[cold]
fn find_or_make<S: HasMember>(
    members: &[S],
    make: impl FnOnce() -> S::Value,
) -> Arc<Entry<S::Value>> {
    // Each is asked once, so that the entry has the addresses of those that it is added to.
    let joined: Vec<_> = members.iter().map(HasMember::member).collect();
    let first = joined[0];
    // Other threads that want the same wait here. No thread ever waits for a second one of these.
    let making = lock(&first.0.making);
    let mut entries = lock(&first.0.entries).clone().into_iter().filter_map(|e| e.upgrade());
    if let Some(entry) = entries.find(|entry| entry.value_for(members).is_some()) {
        return entry;
    }
    let entry = Arc::new(Entry {
        addresses: joined.iter().map(|member| member.address()).collect(),
        revoked: AtomicBool::new(false),
        value: UnsafeCell::new(Some(make())),
        kept: Mutex::new(None),
    });
    // The first member comes last. Other threads find the entry through it, and by then every other
    // member has to be able to revoke it.
    joined[1..].iter().for_each(|member| member.join(&entry));
    *lock(&entry.kept) = Some(Arc::clone(&entry));
    first.join(&entry);
    drop(making);
    entry
}

impl<D, V> Member<D, V> {
    /// How many entries still have a value made from this member, and how many of those stay
    /// without a thread that has them in its cache.
    #[cfg(test)]
    pub(crate) fn entries(&self) -> (usize, usize) {
        let entries = lock(&self.0.entries).clone();
        let live: Vec<_> = entries
            .iter()
            .filter_map(Weak::upgrade)
            .filter(|entry| !entry.revoked.load(Ordering::Acquire))
            .collect();
        (live.len(), live.iter().filter(|entry| lock(&entry.kept).is_some()).count())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Barrier, atomic::AtomicUsize, mpsc};

    static LIVE: AtomicUsize = AtomicUsize::new(0);

    /// The sum of the members, on the heap, so that Miri sees a use after it was dropped.
    struct Sum(Box<usize>);

    impl Drop for Sum {
        fn drop(&mut self) {
            LIVE.fetch_sub(1, Ordering::SeqCst);
        }
    }

    struct Number(Member<usize, Sum>);

    impl HasMember for Number {
        type Data = usize;
        type Value = Sum;
        fn member(&self) -> &Member<usize, Sum> {
            &self.0
        }
    }

    fn number(n: usize) -> Number {
        Number(Member::new(n))
    }

    /// The sum of `numbers`, and whether it had to be made.
    fn sum(numbers: &[Number]) -> (usize, bool) {
        thread_local! {
            static CACHE: Cache<Sum> = const { Cache::new() };
        }
        let mut made = false;
        let make = || {
            made = true;
            LIVE.fetch_add(1, Ordering::SeqCst);
            Sum(Box::new(numbers.iter().map(|n| *n.0).sum()))
        };
        let sum = with_value(&CACHE, numbers, make, |sum| *sum.0).unwrap_or(0);
        (sum, made)
    }

    /// One test, because it counts all the values there are.
    #[test]
    fn a_value_goes_with_the_first_of_its_members() {
        let live = || LIVE.load(Ordering::SeqCst);

        assert_eq!(sum(&[]), (0, false));
        let mut numbers: Vec<_> = (1..=20).map(number).collect();
        assert_eq!(sum(&numbers), (210, true));
        assert_eq!(sum(&numbers), (210, false));
        numbers.swap(3, 9);
        assert_eq!(sum(&numbers), (210, true));
        assert_eq!(live(), 2);
        numbers.swap(3, 9);
        assert_eq!(sum(&numbers), (210, false), "both are kept");
        drop(numbers.remove(5));
        assert_eq!(live(), 0, "without waiting for the next call");
        assert_eq!(sum(&numbers), (204, true));
        drop(numbers);
        assert_eq!(live(), 0);

        // A new member mostly gets the memory of the one before.
        let mut one = vec![number(1), number(2)];
        for n in 0..200 {
            one[n % 2] = number(n);
            assert_eq!(sum(&one).0, *one[0].0 + *one[1].0);
        }
        // Added one by one.
        for n in 0..50 {
            one.push(number(n));
            assert!(sum(&one).1);
            assert!(live() <= KEPT + 1, "this thread has one that is not kept until the next call");
        }
        drop(one);
        assert_eq!(live(), 0);

        // Slices that take turns, with and without members in common.
        let numbers: Vec<_> = (0..KEPT * 20).map(number).collect();
        for step in [1, 20] {
            for turn in 0..5 {
                for i in 0..KEPT {
                    let slice = &numbers[i * step..][..20];
                    let (total, made) = sum(slice);
                    assert_eq!(total, slice.iter().map(|n| *n.0).sum());
                    assert!(!made || turn == 0, "slice {i} of step {step} was made again");
                }
            }
        }
        drop(numbers);
        assert_eq!(live(), 0);

        // Another thread has it in its cache, does not end, and does nothing.
        let mut numbers: Vec<_> = (1..=9).map(number).collect();
        std::thread::scope(|scope| {
            let (scanned, wait) = (mpsc::channel(), mpsc::channel::<()>());
            let shared = Arc::new(std::mem::take(&mut numbers));
            let theirs = Arc::clone(&shared);
            scope.spawn(move || {
                assert_eq!(sum(&theirs).0, 45);
                drop(theirs);
                scanned.0.send(()).unwrap();
                wait.1.recv().unwrap();
            });
            scanned.1.recv().unwrap();
            let mut shared = Arc::into_inner(shared).unwrap();
            assert_eq!(sum(&shared), (45, false), "found, not made again");
            assert_eq!(live(), 1);
            drop(shared.pop());
            assert_eq!(live(), 0, "whoever still has it in the cache");
            wait.0.send(()).unwrap();
        });

        // Threads that take members from each other's slices, and drop some at the same time.
        for round in 0..if cfg!(miri) { 8 } else { 300 } {
            let numbers: Arc<Vec<_>> = Arc::new((0..12).map(number).collect());
            // Only the threads have it, so one of them is the last.
            let copies: [_; 4] = std::array::from_fn(|_| Arc::clone(&numbers));
            drop(numbers);
            let barrier = Barrier::new(4);
            let split = Mutex::new(Vec::new());
            std::thread::scope(|scope| {
                for (thread, shared) in copies.into_iter().enumerate() {
                    let (barrier, split) = (&barrier, &split);
                    scope.spawn(move || {
                        for i in 0..8 {
                            let from = (thread * i + round) % 4;
                            assert_eq!(sum(&shared[from..]).0, (from..12).sum());
                        }
                        // The last one to let go gets the members, and every thread some.
                        if let Some(all) = Arc::into_inner(shared) {
                            split.lock().unwrap().extend(all);
                        }
                        barrier.wait();
                        let mine: Vec<_> = {
                            let mut split = split.lock().unwrap();
                            let left = split.len() - 3;
                            split.drain(left..).collect()
                        };
                        barrier.wait();
                        assert_eq!(sum(&mine).0, mine.iter().map(|n| *n.0).sum());
                        drop(mine);
                    });
                }
            });
        }
        assert_eq!(live(), 0);
    }

    #[test]
    fn a_call_from_within_another_works() {
        thread_local! {
            static CACHE: Cache<usize> = const { Cache::new() };
        }
        struct Unit(Member<(), usize>);
        impl HasMember for Unit {
            type Data = ();
            type Value = usize;
            fn member(&self) -> &Member<(), usize> {
                &self.0
            }
        }
        let units: Vec<_> = (0..12).map(|_| Unit(Member::new(()))).collect();
        for _ in 0..2 {
            let sum = with_value(&CACHE, &units, || 1, |one| {
                (0..12).filter_map(|i| with_value(&CACHE, &units[i..], || 10, |ten| one + ten)).sum()
            });
            assert!((11 * 11 + 2..=12 * 11).contains(&sum.unwrap_or(0)), "{sum:?}");
        }
    }
}
