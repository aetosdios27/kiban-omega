//! Hash tables that keep only a number per entry. What it stands for is stored once, elsewhere.

use std::hash::{BuildHasher, Hasher};

use super::seismic::FxBuildHasher;

const EMPTY: u32 = u32::MAX;

/// Finds the number of a thing by its hash. Never forgets one.
#[derive(Clone, Debug, Default)]
pub(crate) struct Numbers {
    /// A power of two of them, and at most two thirds are used.
    cells: Vec<u32>,
    used: usize,
}

impl Numbers {
    /// The cells to look at, in that order. The first empty one ends the search.
    fn probe(&self, hash: u64) -> impl Iterator<Item = usize> {
        let mask = self.cells.len() - 1;
        // `FxHasher` leaves the low bits of its result with little of the input.
        let start = (hash ^ hash >> 32).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        (start as usize..).map(move |i| i & mask)
    }

    pub(crate) fn find(&self, hash: u64, is_it: impl Fn(u32) -> bool) -> Option<u32> {
        if self.cells.is_empty() {
            return None;
        }
        let number = self.probe(hash).map(|cell| self.cells[cell]).find(|&n| n == EMPTY || is_it(n));
        number.filter(|&n| n != EMPTY)
    }

    /// Puts `new` where [`Self::find`] finds another number, if it does.
    pub(crate) fn replace(&mut self, hash: u64, is_it: impl Fn(u32) -> bool, new: u32) -> bool {
        if self.cells.is_empty() {
            return false;
        }
        let cell = self.probe(hash).find(|&c| self.cells[c] == EMPTY || is_it(self.cells[c])).unwrap();
        let found = self.cells[cell] != EMPTY;
        if found {
            self.cells[cell] = new;
        }
        found
    }

    /// Adds a number that is not here yet. `hash_of` gives the hash of any that is.
    pub(crate) fn add(&mut self, hash: u64, number: u32, hash_of: impl Fn(u32) -> u64) {
        assert!(number != EMPTY, "too many entries in one table");
        if (self.used + 1) * 3 > self.cells.len() * 2 {
            let cells = vec![EMPTY; (self.cells.len() * 2).max(16)];
            for old in std::mem::replace(&mut self.cells, cells) {
                if old != EMPTY {
                    self.put(hash_of(old), old);
                }
            }
        }
        self.put(hash, number);
        self.used += 1;
    }

    fn put(&mut self, hash: u64, number: u32) {
        let cell = self.probe(hash).find(|&cell| self.cells[cell] == EMPTY).unwrap();
        self.cells[cell] = number;
    }
}

/// The ids of things by their position. Takes no space while every id is its own position.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ids {
    len: usize,
    /// Empty until one is not.
    all: Vec<u64>,
}

impl Ids {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn at(&self, position: usize) -> u64 {
        debug_assert!(position < self.len);
        if self.all.is_empty() { position as u64 } else { self.all[position] }
    }

    pub(crate) fn push(&mut self, id: u64) {
        if self.all.is_empty() && id != self.len as u64 {
            self.all.extend(0..self.len as u64);
        }
        self.len += 1;
        if id != self.len as u64 - 1 || !self.all.is_empty() {
            self.all.push(id);
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = u64> {
        (0..self.len).map(|position| self.at(position))
    }

    pub(crate) fn ram_bytes(&self) -> usize {
        self.all.len() * size_of::<u64>()
    }
}

/// Texts, each stored once and numbered in the order they came.
#[derive(Clone, Debug, Default)]
pub(crate) struct Names {
    numbers: Numbers,
    /// All of them in one piece, and where each one ends.
    text: String,
    ends: Vec<u32>,
}

impl Names {
    fn hash(name: &str) -> u64 {
        let mut hasher = FxBuildHasher.build_hasher();
        hasher.write(name.as_bytes());
        hasher.finish()
    }

    pub(crate) fn len(&self) -> usize {
        self.ends.len()
    }

    fn get(&self, number: u32) -> &str {
        let start = number.checked_sub(1).map_or(0, |before| self.ends[before as usize]);
        &self.text[start as usize..self.ends[number as usize] as usize]
    }

    pub(crate) fn find(&self, name: &str) -> Option<u32> {
        self.numbers.find(Self::hash(name), |n| self.get(n) == name)
    }

    /// Adds a name that is not here yet, and returns its number.
    pub(crate) fn add(&mut self, name: &str) -> u32 {
        let number = self.ends.len() as u32;
        self.text.push_str(name);
        self.ends.push(u32::try_from(self.text.len()).expect("too much text in one index"));
        let mut numbers = std::mem::take(&mut self.numbers);
        numbers.add(Self::hash(name), number, |n| Self::hash(self.get(n)));
        self.numbers = numbers;
        number
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_found_by_what_they_are() {
        let mut names = Names::default();
        assert_eq!(names.find("x"), None);
        // The empty one, one that is the start of others, and a lot that are nearly the same.
        let mut all = vec![String::new(), "é".into(), "name".into()];
        all.extend((0..20_000).map(|i| format!("name{i}")));
        all.extend((0..1000).map(|i| "a".repeat(i + 1)));
        for (i, name) in all.iter().enumerate() {
            assert_eq!(names.find(name), None, "{name}");
            assert_eq!(names.add(name), i as u32);
        }
        assert_eq!(names.len(), all.len());
        for (i, name) in all.iter().enumerate() {
            assert_eq!(names.find(name), Some(i as u32), "{name}");
        }
        assert_eq!(names.find("name20000"), None);
    }

    #[test]
    fn ids_are_what_was_pushed() {
        for all in [vec![], vec![0, 1, 2], vec![7], vec![0, 1, 5, 3, 4], vec![0, 0, 2]] {
            let mut ids = Ids::default();
            all.iter().for_each(|&id| ids.push(id));
            assert_eq!((ids.len(), ids.iter().collect::<Vec<_>>()), (all.len(), all.clone()));
            assert_eq!(ids.ram_bytes() == 0, all.iter().zip(0..).all(|(&id, i)| id == i));
        }
    }

    #[test]
    fn equal_hashes_are_told_apart() {
        let mut numbers = Numbers::default();
        (0..100).for_each(|n| numbers.add(7, n, |_| 7));
        assert!((0..100).all(|n| numbers.find(7, |m| m == n) == Some(n)));
        assert_eq!(numbers.find(7, |_| false), None);
        assert!(numbers.replace(7, |m| m == 50, 200) && !numbers.replace(7, |m| m == 50, 201));
        assert_eq!([50, 200, 201].map(|n| numbers.find(7, |m| m == n)), [None, Some(200), None]);
    }
}
