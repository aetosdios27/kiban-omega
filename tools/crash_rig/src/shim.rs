//! Stands between the engine and Linux.
//!
//! These functions have the names of the ones in libc, so the whole program uses them, the standard
//! library included. Within the watched directory each change is logged in the order in which it
//! happened, and any of them can be made to fail. Elsewhere they only pass the call on.

use std::collections::HashSet;
use std::ffi::{CStr, c_char, c_int, c_long, c_uint, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

use crate::Rng;
use crate::model::{Event, Model};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hits {
    Syncs,
    Writes,
    /// Renames, removals, new files, and changes of a file's length.
    Names,
    Anything,
    /// Dropping what a failed sync left in memory. Only for [`KILL`].
    Forgets,
}

/// Instead of an error: the process ends before this call.
pub const KILL: i32 = -1;

/// The `first` to `last` call of this kind fail with `errno`. 0 stands for a write that stops halfway.
#[derive(Clone, Copy, Debug)]
pub struct Fault {
    pub hits: Hits,
    pub first: u64,
    pub last: u64,
    pub errno: i32,
    /// Only fail calls on a parity file.
    pub parity: bool,
}

struct Watch {
    root: String,
    log: c_int,
    log_path: String,
    known: HashSet<u64>,
    faults: Vec<Fault>,
    calls: [u64; 5],
    /// Files with a failed sync: what the cache has may not be on the disk.
    failed: HashSet<u64>,
    /// A safety step that this run leaves out, see `prove`.
    cheat: Option<String>,
    dropped: u64,
    /// Bytes logged so far.
    log_len: u64,
}

static ON: AtomicBool = AtomicBool::new(false);
static WATCH: Mutex<Option<Watch>> = Mutex::new(None);
/// Whether the file system has `O_DIRECT`. Some do not.
pub static DIRECT: AtomicBool = AtomicBool::new(true);
pub static FIRED: AtomicU64 = AtomicU64::new(0);
pub static PROGRESS: AtomicU64 = AtomicU64::new(0);

/// Starts to watch `root`, whose files the log at `log_path` already explains.
pub fn watch(root: &str, log_path: &str, model: &Model, faults: Vec<Fault>, cheat: Option<String>) {
    let path = std::ffi::CString::new(log_path).unwrap();
    let log = unsafe { raw(libc::SYS_open, [path.as_ptr() as _, (libc::O_WRONLY | libc::O_APPEND | libc::O_CREAT) as _, 0o600, 0, 0, 0]) };
    assert!(log >= 0);
    *WATCH.lock().unwrap() = Some(Watch {
        root: root.into(),
        log: log as c_int,
        log_path: log_path.into(),
        known: model.inodes.keys().copied().collect(),
        faults,
        calls: [0; 5],
        failed: model.inodes.iter().filter(|(_, f)| f.failed).map(|(&ino, _)| ino).collect(),
        cheat,
        dropped: 0,
        log_len: 0,
    });
    ON.store(true, SeqCst);
}

/// Logs something about the workload, in order with what the engine does to its files.
pub fn mark(text: &str) {
    PROGRESS.fetch_add(1, SeqCst);
    if let Some(w) = WATCH.lock().unwrap().as_mut() {
        w.log(&Event::Mark(text.into()));
    }
}

impl Watch {
    fn log(&mut self, event: &Event) {
        let bytes = event.encode();
        self.log_len += bytes.len() as u64;
        let mut at = 0;
        while at < bytes.len() {
            let n = unsafe { raw(libc::SYS_write, [self.log as _, bytes[at..].as_ptr() as _, (bytes.len() - at) as _, 0, 0, 0]) };
            assert!(n > 0, "the log of the rig cannot be written");
            at += n as usize;
        }
    }

    /// Counts a call, and says how it has to fail, if it has to.
    fn fault(&mut self, hits: Hits, call: &str, path: &str) -> Option<i32> {
        self.calls[hits as usize] += 1;
        self.calls[Hits::Anything as usize] += 1;
        let is_parity = path.ends_with(".par");
        let hit = self.faults.iter().find(|f| {
            let n = self.calls[f.hits as usize];
            (f.hits == hits || f.hits == Hits::Anything)
                && (!f.parity || is_parity)
                && (hits != Hits::Forgets || f.errno == KILL)
                && (f.first..=f.last).contains(&n)
                && (f.errno != 0 || hits == Hits::Writes)
        });
        let errno = hit.map(|f| f.errno);
        if errno == Some(KILL) {
            self.log(&Event::Mark(format!("killed before {call} {}", class(path, &self.root))));
            unsafe { raw(libc::SYS_exit_group, [0; 6]) };
        }
        if errno.is_some() {
            FIRED.fetch_add(1, SeqCst);
        }
        let class = class(path, &self.root);
        self.log(&Event::Seen(format!("{call} {class}{}", if errno.is_some() { " FAILED" } else { "" })));
        errno
    }

    fn cheats(&self, call: &str, path: &str) -> bool {
        self.cheat.as_deref().is_some_and(|c| c == format!("{call} {}", class(path, &self.root)))
    }

    /// The cheat does its harm now. Until this is in the log, a finding is not its doing.
    fn cheated(&mut self) {
        self.log(&Event::Mark("cheated".into()));
    }

    fn inside<'a>(&self, path: &'a str) -> Option<&'a str> {
        path.strip_prefix(&self.root).map(|p| p.trim_start_matches('/'))
    }
}

/// The name of a file without its numbers, to speak of all of its kind.
pub fn class(path: &str, root: &str) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path).trim_start_matches('/');
    if rel.is_empty() {
        return "the directory".into();
    }
    let mut out = String::new();
    for part in rel.split_inclusive(['.', '/', '-', '_']) {
        let (word, end) = part.split_at(part.trim_end_matches(['.', '/', '-', '_']).len());
        let digits = word.trim_start_matches("seg");
        let number = !digits.is_empty() && digits.chars().all(|c| c.is_ascii_hexdigit()) && digits.chars().any(|c| c.is_ascii_digit());
        if number {
            out.push_str(&word[..word.len() - digits.len()]);
            out.push('N');
        } else {
            out.push_str(word);
        }
        out.push_str(end);
    }
    out
}

fn on() -> bool {
    ON.load(SeqCst)
}

fn fail(errno: i32) -> c_int {
    unsafe { *libc::__errno_location() = errno };
    -1
}

fn ret(r: c_long) -> c_long {
    if (-4095..0).contains(&r) { fail(-r as i32) as c_long } else { r }
}

/// The path, inode and kind of a descriptor.
fn of(fd: c_int) -> (String, u64, bool) {
    let link = format!("/proc/self/fd/{fd}\0");
    let mut buf = [0u8; 4096];
    let n = unsafe { raw(libc::SYS_readlink, [link.as_ptr() as _, buf.as_mut_ptr() as _, buf.len() as _, 0, 0, 0]) };
    let path = String::from_utf8_lossy(&buf[..n.max(0) as usize]).trim_end_matches(" (deleted)").to_string();
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    unsafe { raw(libc::SYS_fstat, [fd as _, &raw mut st as _, 0, 0, 0, 0]) };
    (path, st.st_ino, st.st_mode & libc::S_IFMT == libc::S_IFDIR)
}

fn text(path: *const c_char) -> String {
    unsafe { CStr::from_ptr(path) }.to_str().unwrap().into()
}

fn at_dir(dir: c_int, path: *const c_char) -> String {
    let path = text(path);
    if path.starts_with('/') || dir == libc::AT_FDCWD { path } else { format!("{}/{path}", of(dir).0) }
}

#[cfg(target_arch = "x86_64")]
unsafe fn raw(n: c_long, a: [c_long; 6]) -> c_long {
    let r: c_long;
    unsafe {
        std::arch::asm!("syscall", inlateout("rax") n => r, in("rdi") a[0], in("rsi") a[1], in("rdx") a[2],
            in("r10") a[3], in("r8") a[4], in("r9") a[5], lateout("rcx") _, lateout("r11") _);
    }
    r
}

fn open_at(dir: c_int, path: *const c_char, flags: c_int, mode: c_uint) -> c_int {
    let go = || ret(unsafe { raw(libc::SYS_openat, [dir as _, path as _, flags as _, mode as _, 0, 0]) }) as c_int;
    let writes = flags & (libc::O_CREAT | libc::O_TRUNC) != 0 && flags & libc::O_TMPFILE != libc::O_TMPFILE;
    if on() && flags & libc::O_DIRECT != 0 && !DIRECT.load(SeqCst) {
        return fail(libc::EINVAL);
    }
    if !on() || !writes {
        return go();
    }
    let full = at_dir(dir, path);
    let mut watch = WATCH.lock().unwrap();
    let w = watch.as_mut().unwrap();
    let Some(rel) = w.inside(&full).map(str::to_string) else { return go() };
    if let Some(errno) = w.fault(Hits::Names, "create", &full) {
        return fail(if errno == 0 { libc::ENOSPC } else { errno });
    }
    let new = unsafe { raw(libc::SYS_faccessat, [dir as _, path as _, libc::F_OK as _, 0, 0, 0]) } < 0;
    let fd = go();
    if fd >= 0 {
        let ino = of(fd).1;
        assert_eq!(w.known.insert(ino), new, "the rig needs a file system that does not use inode numbers twice, such as tmpfs");
        if new {
            w.log(&Event::Create { path: rel, ino, dir: false });
        } else if flags & libc::O_TRUNC != 0 {
            w.log(&Event::Length { ino, len: 0 });
        }
    }
    fd
}

fn write_at(fd: c_int, data: *const c_void, n: usize, at: Option<i64>) -> isize {
    let go = |n: usize| match at {
        Some(at) => ret(unsafe { raw(libc::SYS_pwrite64, [fd as _, data as _, n as _, at as _, 0, 0]) }) as isize,
        None => ret(unsafe { raw(libc::SYS_write, [fd as _, data as _, n as _, 0, 0, 0]) }) as isize,
    };
    if !on() || fd <= 2 {
        return go(n);
    }
    let (path, ino, _) = of(fd);
    let mut watch = WATCH.lock().unwrap();
    let w = watch.as_mut().unwrap();
    if !w.known.contains(&ino) || w.inside(&path).is_none() {
        return go(n);
    }
    let mut n = n;
    let fault = w.fault(Hits::Writes, "write", &path);
    if w.cheats("drop", &path) {
        // Now and then, and not always the same one of each process.
        let fate = w.calls[Hits::Anything as usize] ^ w.log_len;
        if w.dropped < 3 && Rng::new(fate).below(8) == 0 {
            w.dropped += 1;
            w.cheated();
            return n as isize;
        }
    }
    match fault {
        Some(_) if w.cheat.as_deref() == Some("swallow writes") => {
            w.cheated();
            return n as isize;
        }
        Some(0) => n = (n / 2).max(1),
        Some(errno) => return fail(errno) as isize,
        None => {}
    }
    let from = at.unwrap_or_else(|| unsafe { raw(libc::SYS_lseek, [fd as _, 0, libc::SEEK_CUR as _, 0, 0, 0]) });
    let append = at.is_none() && unsafe { raw(libc::SYS_fcntl, [fd as _, libc::F_GETFL as _, 0, 0, 0, 0]) } as c_int & libc::O_APPEND != 0;
    assert!(!append, "the rig does not know O_APPEND");
    let done = go(n);
    if w.cheat.as_deref() == Some("hide a write") && w.calls[Hits::Writes as usize] == 20 {
        w.cheated();
        return done;
    }
    if done > 0 {
        let data = unsafe { std::slice::from_raw_parts(data as *const u8, done as usize) };
        w.log(&Event::Write { ino, at: from as u64, data: data.to_vec() });
    }
    done
}

fn sync(fd: c_int, call: &str, nr: c_long) -> c_int {
    if !on() {
        return ret(unsafe { raw(nr, [fd as _, 0, 0, 0, 0, 0]) }) as c_int;
    }
    let (path, ino, dir) = of(fd);
    let mut watch = WATCH.lock().unwrap();
    let w = watch.as_mut().unwrap();
    let Some(rel) = w.inside(&path).map(str::to_string) else { return 0 };
    if let Some(errno) = w.fault(Hits::Syncs, call, &path) {
        if !dir {
            let direct = unsafe { raw(libc::SYS_fcntl, [fd as _, libc::F_GETFL as _, 0, 0, 0, 0]) } as c_int & libc::O_DIRECT != 0;
            if !direct {
                w.failed.insert(ino);
            }
            let rel = w.inside(&path).unwrap_or(&path).to_string();
            w.log(&Event::Mark(format!("failed-sync {rel} {ino} direct={direct}")));
            w.log(&Event::SyncFailed { ino, direct });
        }
        if w.cheat.as_deref() == Some("swallow syncs") {
            w.cheated();
            return 0;
        }
        return fail(if errno == 0 { libc::EIO } else { errno });
    }
    if w.cheats(call, &path) {
        w.cheated();
    } else {
        w.log(&if dir { Event::SyncDir { path: rel } } else { Event::Sync { ino } });
    }
    0
}

fn length(fd: c_int, len: i64) -> c_int {
    let go = || ret(unsafe { raw(libc::SYS_ftruncate, [fd as _, len as _, 0, 0, 0, 0]) }) as c_int;
    if !on() {
        return go();
    }
    let (path, ino, _) = of(fd);
    let mut watch = WATCH.lock().unwrap();
    let w = watch.as_mut().unwrap();
    if !w.known.contains(&ino) {
        return go();
    }
    if let Some(errno) = w.fault(Hits::Names, "truncate", &path) {
        return fail(errno);
    }
    let r = go();
    if r == 0 {
        w.log(&Event::Length { ino, len: len as u64 });
    }
    r
}

fn name(call: &str, path: String, go: impl FnOnce() -> c_long, event: impl FnOnce(String, &mut Watch) -> Option<Event>) -> c_int {
    if !on() {
        return ret(go()) as c_int;
    }
    let mut watch = WATCH.lock().unwrap();
    let w = watch.as_mut().unwrap();
    let Some(rel) = w.inside(&path).map(str::to_string) else { return ret(go()) as c_int };
    if let Some(errno) = w.fault(Hits::Names, call, &path) {
        return fail(errno);
    }
    let r = ret(go()) as c_int;
    if r == 0
        && let Some(event) = event(rel, w)
    {
        w.log(&event);
    }
    r
}

fn made_dir(path: &str, rel: String, w: &mut Watch) -> Event {
    let ino = std::os::unix::fs::MetadataExt::ino(&std::fs::metadata(path).unwrap());
    w.known.insert(ino);
    Event::Create { path: rel, ino, dir: true }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn open64(path: *const c_char, flags: c_int, mode: c_uint) -> c_int {
    open_at(libc::AT_FDCWD, path, flags, mode)
}
/// `mode` is the optional argument. On x86-64 it comes in the same register either way.
#[allow(invalid_runtime_symbol_definitions)]
#[unsafe(no_mangle)]
unsafe extern "C" fn open(path: *const c_char, flags: c_int, mode: c_uint) -> c_int {
    open_at(libc::AT_FDCWD, path, flags, mode)
}
#[unsafe(no_mangle)]
unsafe extern "C" fn openat64(dir: c_int, path: *const c_char, flags: c_int, mode: c_uint) -> c_int {
    open_at(dir, path, flags, mode)
}
#[unsafe(no_mangle)]
unsafe extern "C" fn openat(dir: c_int, path: *const c_char, flags: c_int, mode: c_uint) -> c_int {
    open_at(dir, path, flags, mode)
}
#[unsafe(no_mangle)]
unsafe extern "C" fn write(fd: c_int, data: *const c_void, n: usize) -> isize {
    write_at(fd, data, n, None)
}
#[unsafe(no_mangle)]
unsafe extern "C" fn pwrite64(fd: c_int, data: *const c_void, n: usize, at: i64) -> isize {
    write_at(fd, data, n, Some(at))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn pwrite(fd: c_int, data: *const c_void, n: usize, at: i64) -> isize {
    write_at(fd, data, n, Some(at))
}
/// Writes the first part only, which is allowed. Callers go on with the rest.
#[unsafe(no_mangle)]
unsafe extern "C" fn writev(fd: c_int, parts: *const libc::iovec, n: c_int) -> isize {
    let parts = unsafe { std::slice::from_raw_parts(parts, n as usize) };
    parts.iter().find(|p| p.iov_len > 0).map_or(0, |p| write_at(fd, p.iov_base, p.iov_len, None))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn pwritev(fd: c_int, parts: *const libc::iovec, n: c_int, at: i64) -> isize {
    let parts = unsafe { std::slice::from_raw_parts(parts, n as usize) };
    parts.iter().find(|p| p.iov_len > 0).map_or(0, |p| write_at(fd, p.iov_base, p.iov_len, Some(at)))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn pwritev64(fd: c_int, parts: *const libc::iovec, n: c_int, at: i64) -> isize {
    unsafe { pwritev(fd, parts, n, at) }
}
#[unsafe(no_mangle)]
unsafe extern "C" fn fsync(fd: c_int) -> c_int {
    sync(fd, "fsync", libc::SYS_fsync)
}
#[unsafe(no_mangle)]
unsafe extern "C" fn fdatasync(fd: c_int) -> c_int {
    sync(fd, "fdatasync", libc::SYS_fdatasync)
}
#[unsafe(no_mangle)]
unsafe extern "C" fn ftruncate64(fd: c_int, len: i64) -> c_int {
    length(fd, len)
}
#[unsafe(no_mangle)]
unsafe extern "C" fn ftruncate(fd: c_int, len: i64) -> c_int {
    length(fd, len)
}
#[unsafe(no_mangle)]
unsafe extern "C" fn fallocate(fd: c_int, mode: c_int, at: i64, len: i64) -> c_int {
    let go = || ret(unsafe { raw(libc::SYS_fallocate, [fd as _, mode as _, at as _, len as _, 0, 0]) }) as c_int;
    if !on() {
        return go();
    }
    let (path, ino, _) = of(fd);
    let mut watch = WATCH.lock().unwrap();
    let w = watch.as_mut().unwrap();
    if !w.known.contains(&ino) {
        return go();
    }
    if let Some(errno) = w.fault(Hits::Names, "allocate", &path) {
        return fail(errno);
    }
    let r = go();
    if r == 0 {
        let (at, len) = (at as u64, len as u64);
        w.log(&if mode & libc::FALLOC_FL_PUNCH_HOLE != 0 { Event::Hole { ino, at, len } } else { Event::Grow { ino, len: at + len } });
    }
    r
}
#[unsafe(no_mangle)]
unsafe extern "C" fn fallocate64(fd: c_int, mode: c_int, at: i64, len: i64) -> c_int {
    unsafe { fallocate(fd, mode, at, len) }
}
#[unsafe(no_mangle)]
unsafe extern "C" fn rename(from: *const c_char, to: *const c_char) -> c_int {
    let to_path = text(to);
    name("rename to", to_path, || unsafe { raw(libc::SYS_rename, [from as _, to as _, 0, 0, 0, 0]) }, |to, w| {
        let from = text(from);
        Some(Event::Rename { from: w.inside(&from).expect("a file from outside").into(), to })
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn unlink(path: *const c_char) -> c_int {
    name("remove", text(path), || unsafe { raw(libc::SYS_unlink, [path as _, 0, 0, 0, 0, 0]) }, |path, _| Some(Event::Remove { path }))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn rmdir(path: *const c_char) -> c_int {
    name("remove", text(path), || unsafe { raw(libc::SYS_rmdir, [path as _, 0, 0, 0, 0, 0]) }, |path, _| Some(Event::Remove { path }))
}
#[unsafe(no_mangle)]
unsafe extern "C" fn unlinkat(dir: c_int, path: *const c_char, flags: c_int) -> c_int {
    name("remove", at_dir(dir, path), || unsafe { raw(libc::SYS_unlinkat, [dir as _, path as _, flags as _, 0, 0, 0]) }, |path, _| {
        Some(Event::Remove { path })
    })
}
#[unsafe(no_mangle)]
unsafe extern "C" fn mkdir(path: *const c_char, mode: c_uint) -> c_int {
    let full = text(path);
    name("make", full.clone(), || unsafe { raw(libc::SYS_mkdir, [path as _, mode as _, 0, 0, 0, 0]) }, |rel, w| Some(made_dir(&full, rel, w)))
}
/// Starts to write, and promises nothing.
#[unsafe(no_mangle)]
unsafe extern "C" fn sync_file_range(_: c_int, _: i64, _: i64, _: c_uint) -> c_int {
    0
}
/// After a failed sync, Linux has pages that it takes for clean and the disk does not have. This
/// drops them, so that the file reads as the disk has it.
#[unsafe(no_mangle)]
unsafe extern "C" fn posix_fadvise(fd: c_int, at: i64, len: i64, advice: c_int) -> c_int {
    if !on() || advice != libc::POSIX_FADV_DONTNEED {
        return 0;
    }
    let (path, ino, _) = of(fd);
    let mut watch = WATCH.lock().unwrap();
    let w = watch.as_mut().unwrap();
    if !w.failed.contains(&ino) {
        return 0;
    }
    w.fault(Hits::Forgets, "forget", &path);
    if w.cheat.as_deref() == Some("forget") {
        w.cheated();
        return 0;
    }
    w.log(&Event::Forget { ino, at: at as u64, len: len as u64 });
    let bytes = read_log(&w.log_path);
    let mut model = Model::default();
    Event::decode_all(&bytes, |_, event| model.apply(&event));
    let file = &model.inodes[&ino].cache;
    // The descriptor may be for reading only.
    let path = format!("/proc/self/fd/{fd}\0");
    unsafe {
        let fd = raw(libc::SYS_open, [path.as_ptr() as _, libc::O_WRONLY as _, 0, 0, 0, 0]);
        assert!(fd >= 0);
        raw(libc::SYS_ftruncate, [fd, file.len() as _, 0, 0, 0, 0]);
        let mut at = 0;
        while at < file.len() {
            let n = raw(libc::SYS_pwrite64, [fd, file[at..].as_ptr() as _, (file.len() - at) as _, at as _, 0, 0]);
            assert!(n > 0);
            at += n as usize;
        }
        raw(libc::SYS_close, [fd, 0, 0, 0, 0, 0]);
    }
    0
}
/// Without `io_uring`, all writes come through here. The engine then uses `pwrite`.
#[unsafe(no_mangle)]
unsafe extern "C" fn syscall(n: c_long, a: c_long, b: c_long, c: c_long, d: c_long, e: c_long, f: c_long) -> c_long {
    if n == libc::SYS_io_uring_setup {
        return fail(libc::ENOSYS) as c_long;
    }
    ret(unsafe { raw(n, [a, b, c, d, e, f]) })
}
/// Ways to change a file that the engine does not use. If it starts to, the rig has to learn them.
macro_rules! unknown {
    ($($name:ident)*) => {$(
        #[unsafe(no_mangle)]
        extern "C" fn $name() -> isize {
            if on() {
                eprintln!("the rig does not know {}", stringify!($name));
                std::process::abort();
            }
            fail(libc::ENOSYS) as isize
        }
    )*};
}
unknown!(copy_file_range sendfile sendfile64 splice link linkat symlink symlinkat renameat renameat2 truncate truncate64 msync);

pub fn read_log(path: &str) -> Vec<u8> {
    std::fs::read(path).unwrap_or_default()
}

/// Ends this process between two calls, never within one.
pub fn stop(code: i32) -> ! {
    let _all = WATCH.lock().unwrap_or_else(|broken| broken.into_inner());
    unsafe { raw(libc::SYS_exit_group, [code as _, 0, 0, 0, 0, 0]) };
    unreachable!()
}
