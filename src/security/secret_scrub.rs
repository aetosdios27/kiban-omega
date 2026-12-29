//! Pre-WAL secret & credential scrubber (ported from Hyperion's `env_cmd.rs` + `ghost.rs`).
//!
//! Enforces the Zero-Secret Law before any cognitive memory touches the Light-Cone WAL,
//! vector/BM25/graph indices, or exported `.kbn` files:
//! - 25+ known provider prefixes (`sk_live_`, `ghp_`, `AKIA`, `hf_`, `npm_`, `pypi-`, `whsec_`, …)
//! - `sk-...` OpenAI/Anthropic keys (requires 16+ token chars after `sk-` to skip locales like `sk-SK`)
//! - PEM private-key blocks (`-----BEGIN ... PRIVATE KEY----- ... -----END ...-----`)
//! - URLs carrying embedded credentials (`postgres://user:pass@host/db`)
//! - `.env`-style `KEY=VALUE` assignments matching credential key names (`_KEY`, `_SECRET`,
//!   `_TOKEN`, `PASSWORD`, `_DSN`, …) with `_CLIENT_ID` exemption, on a line of their own or inside
//!   a sentence. The second kind has stricter rules, see `inline_assignment`.
//! - High-entropy random tokens (UUID- and version-exempt Shannon entropy `>= 4.0` + class switches)
//! - Optional known-secret multi-encoding scrubbing (raw, URL-encoded, JSON-escaped, Base64,
//!   and masked fingerprints like `sk-...1234`)
//!
//! A marker holds a short hash of what it replaced, so that the same secret gets the same marker
//! within a store. The hash has a random key that belongs to that store, see [`MarkerKey`].

use super::lease::random_bytes;
use crate::{
    group_cache::{Cache, HasMember, Member, with_value},
    simd::secret_scan::{self, Form, KnownFilter, Visitor},
    wipe::{wipe_array, wipe_string, wipe_vec},
};
use std::{
    borrow::Cow,
    fs,
    io::{self, Write},
    ops::Range,
    path::{Path, PathBuf},
    sync::OnceLock,
};

/// How Kiban reacts when a secret or credential is detected on a cognitive write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SecretGuardMode {
    /// Disable secret scanning (explicit opt-out for synthetic/legacy callers).
    Off,
    /// Replace detected secrets with `[REDACTED:kbn:<rule>:<hash8>]` markers before writing to the
    /// WAL or indices. The hash is keyed per store, see [`MarkerKey`].
    #[default]
    Redact,
    /// Fail closed with `PermissionDenied` if any secret is detected.
    Reject,
}

/// Which rule family caught a secret.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecretSignal {
    ProviderPrefix,
    PemPrivateKey,
    UrlCredentials,
    EnvKeyName,
    HighEntropy,
    KnownSecret,
}

impl SecretSignal {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::ProviderPrefix => "prefix",
            Self::PemPrivateKey => "pem",
            Self::UrlCredentials => "url",
            Self::EnvKeyName => "env",
            Self::HighEntropy => "entropy",
            Self::KnownSecret => "known",
        }
    }
}

/// One detected secret finding (never stores the raw secret itself).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScrubFinding {
    pub signal: SecretSignal,
    /// The hash in the marker. It means nothing outside the store whose [`MarkerKey`] made it.
    pub fingerprint: String,
}

/// What a store's secret guard did to a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardAction {
    /// There was nothing to do, or the guard is off.
    Pass,
    Redact,
    Reject,
}

impl GuardAction {
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Redact => "redact",
            Self::Reject => "reject",
        }
    }
}

/// The answer of [`crate::KibanOmega::scrub_text`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardedText {
    pub action: GuardAction,
    /// What a write would store. Empty if the guard rejects it.
    pub text: String,
    /// The rules that found something, each of them once.
    pub rules: Vec<SecretSignal>,
}

/// The key of the hashes in redaction markers.
///
/// Without a key, whoever gets hold of a marker can hash a list of likely passwords and see which
/// one it stands for, and a weak password has the same marker in every store. So every store has
/// 32 random bytes of its own. They are made when the first secret is redacted and kept in the
/// file `marker.key` (mode 0600) in the store's directory, not in the WAL and not in `.kbn`
/// archives. Somebody who can read that file can still test guesses against the markers of this
/// store. Markers written before there were keys stay as they are.
pub struct MarkerKey {
    key: OnceLock<[u8; 32]>,
    dir: Option<PathBuf>,
}

impl MarkerKey {
    pub const FILE: &str = "marker.key";

    /// The key of the store in `dir`. Without a directory it lasts as long as this value.
    pub(crate) const fn new(dir: Option<PathBuf>) -> Self {
        Self {
            key: OnceLock::new(),
            dir,
        }
    }

    fn get(&self) -> &[u8; 32] {
        self.key.get_or_init(|| {
            // Without the file the markers still have a key, only not the same after a restart.
            let kept = self.dir.as_deref().map(Self::load_or_create);
            kept.and_then(Result::ok).unwrap_or_else(random_key)
        })
    }

    fn load_or_create(dir: &Path) -> io::Result<[u8; 32]> {
        let path = dir.join(Self::FILE);
        match fs::read(&path) {
            Ok(mut bytes) => {
                let key = <[u8; 32]>::try_from(bytes.as_slice());
                wipe_vec(&mut bytes);
                if let Ok(key) = key {
                    return Ok(key);
                }
                // Cut short by a crash. The markers it was for keep their text.
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let key = random_key();
        let new = dir.join("marker.key.new");
        let mut options = fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.open(&new)?;
        file.write_all(&key)?;
        file.sync_all()?;
        fs::rename(&new, &path)?;
        Ok(key)
    }

    fn fingerprint(&self, raw: &[u8]) -> String {
        let h = blake3::keyed_hash(self.get(), raw);
        let b = h.as_bytes();
        format!("{:02x}{:02x}{:02x}{:02x}", b[0], b[1], b[2], b[3])
    }
}

impl Drop for MarkerKey {
    fn drop(&mut self) {
        if let Some(key) = self.key.get_mut() {
            wipe_array(key);
        }
    }
}

impl std::fmt::Debug for MarkerKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MarkerKey([REDACTED])")
    }
}

/// Never falls back to a fixed key.
fn random_key() -> [u8; 32] {
    use std::hash::{BuildHasher, RandomState};
    random_bytes().unwrap_or_else(|_| {
        // The standard library seeds this from the operating system in its own way.
        let mut key = [0; 32];
        for (i, part) in key.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            *part = RandomState::new().hash_one(i).to_le_bytes();
        }
        key
    })
}

/// For the functions that belong to no store.
static PROCESS_KEY: MarkerKey = MarkerKey::new(None);

/// Result of scrubbing one text payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScrubOutcome {
    pub text: String,
    pub findings: Vec<ScrubFinding>,
}

impl ScrubOutcome {
    #[must_use]
    pub fn had_secrets(&self) -> bool {
        !self.findings.is_empty()
    }
}

/// A caller-registered raw secret value whose exact, URL-encoded, JSON-escaped, Base64, and
/// masked (`prefix...tail`) forms must never enter memory.
#[derive(Clone)]
pub struct KnownSecret {
    /// Drops the lists that were made with it for slices, as soon as it is dropped.
    body: Member<SecretBody, KnownList>,
}

#[derive(Clone)]
pub(crate) struct SecretBody {
    needles: Box<[Needle]>,
    name: Box<str>,
}

impl HasMember for KnownSecret {
    type Data = SecretBody;
    type Value = KnownList;
    #[inline]
    fn member(&self) -> &Member<SecretBody, KnownList> {
        &self.body
    }
}

/// One form of a secret, wiped when dropped.
#[derive(Clone)]
struct Needle(String);

impl Drop for Needle {
    fn drop(&mut self) {
        wipe_string(std::mem::take(&mut self.0));
    }
}

impl KnownSecret {
    #[must_use]
    pub fn new(name: impl Into<String>, raw: impl Into<Vec<u8>>) -> Self {
        let body = SecretBody { needles: needles(raw.into()), name: name.into().into() };
        Self { body: Member::new(body) }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.body.name
    }
}

impl std::fmt::Debug for KnownSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KnownSecret({}: [REDACTED])", self.body.name)
    }
}

/// Every form of `raw` to look for. None if it is too short or not UTF-8.
fn needles(raw: Vec<u8>) -> Box<[Needle]> {
    let raw = match String::from_utf8(raw) {
        Ok(raw) if raw.len() >= MIN_NEEDLE => raw,
        Ok(short) => {
            wipe_string(short);
            return Box::default();
        }
        Err(err) => {
            wipe_vec(&mut err.into_bytes());
            return Box::default();
        }
    };

    // Raw comes first, both for replacement priority and for fingerprinting every form.
    let mut needles = Vec::with_capacity(8);
    needles.extend([
        percent_encode(raw.as_bytes()),
        json_escape_minimal(&raw),
        base64_encode(raw.as_bytes()),
    ]);
    if raw.len() >= 12 {
        let (prefix, suffix) = masked_ends(&raw);
        for mask in MASKS {
            // Unlike `format!` this allocates once.
            needles.push([prefix, mask, suffix].concat());
        }
    }
    needles.insert(0, raw);
    let (long, short): (Vec<_>, Vec<_>) =
        needles.into_iter().partition(|n| n.len() >= MIN_NEEDLE);
    short.into_iter().for_each(wipe_string);
    long.into_iter().map(Needle).collect()
}

/// Shorter secrets, and shorter forms of a secret, are not looked for.
const MIN_NEEDLE: usize = secret_scan::MIN_FORM;
const MASKS: [&str; 4] = ["...", "****", "***", "••••"];

/// One to four bytes from each end of a secret, without splitting a code point.
fn masked_ends(raw: &str) -> (&str, &str) {
    let prefix = (0..=4).rev().find_map(|i| raw.get(..i)).unwrap();
    let suffix = (0..=4)
        .rev()
        .find_map(|i| raw.get(raw.len() - i..))
        .unwrap();
    (prefix, suffix)
}

/// Which secret, and which of its needles. Secrets are redacted in this order.
type Place = (u32, u32);

/// What it takes to look for all the needles of a list of secrets at once.
pub(crate) struct KnownList {
    filter: KnownFilter,
    /// Every place of every needle, ordered by needle. Many are the same: a secret of letters and
    /// digits is its own percent-encoded and its own JSON-escaped form. The filter knows each
    /// only once.
    places: Box<[Place]>,
    /// Where in `places` those of a needle begin, by the number the filter knows it by, and the
    /// end of the last ones.
    starts: Box<[u32]>,
}

impl KnownList {
    fn new(known: &[KnownSecret]) -> Self {
        let mut forms: Vec<(Form<'_>, Place)> = (0..)
            .zip(known)
            .flat_map(|(i, secret)| {
                (0..secret.body.needles.len()).map(move |j| (secret.form(j), (i, j as u32)))
            })
            .collect();
        forms.sort_unstable();
        let mut starts = vec![0];
        for same in forms.chunk_by(|(a, _), (b, _)| a == b) {
            starts.push(starts[starts.len() - 1] + same.len() as u32);
        }
        let different = starts[..starts.len() - 1].iter().map(|&start| forms[start as usize].0);
        Self {
            filter: KnownFilter::new(different),
            places: forms.iter().map(|(_, place)| *place).collect(),
            starts: starts.into(),
        }
    }

    /// Where the needle with the number `needle` is, in order. There is at least one place.
    #[inline]
    fn places(&self, needle: usize) -> &[Place] {
        &self.places[self.starts[needle] as usize..self.starts[needle + 1] as usize]
    }
}

impl KnownSecret {
    fn form(&self, j: usize) -> Form<'_> {
        let text = self.body.needles[j].0.as_bytes();
        let (prefix, suffix) = masked_ends(&self.body.needles[0].0);
        let masked = j > 0
            && MASKS.iter().any(|mask| {
                text.len() == prefix.len() + mask.len() + suffix.len()
                    && text[prefix.len()..].starts_with(mask.as_bytes())
            });
        if masked {
            Form::Masked(text, prefix.len())
        } else {
            Form::Plain(text)
        }
    }
}

/// Secrets, together with the list that was made for them.
#[derive(Clone, Copy)]
struct Known<'a> {
    secrets: &'a [KnownSecret],
    list: &'a KnownList,
}

impl<'a> Known<'a> {
    #[inline]
    fn needle(self, (i, j): Place) -> &'a str {
        &self.secrets[i as usize].body.needles[j as usize].0
    }

    fn is_in(self, text: &str) -> bool {
        text.len() >= MIN_NEEDLE
            && self.list.filter.scan(text.as_bytes(), |needle, at| {
                let needle = self.needle(self.list.places(needle)[0]);
                text.as_bytes()[at..].starts_with(needle.as_bytes())
            })
    }

    /// The first needle in `text`, by its place in the list and not in the text, from `from` on.
    fn first_in(self, text: &str, from: Place) -> Option<Place> {
        if text.len() < MIN_NEEDLE {
            return None;
        }
        let mut first = None;
        self.list.filter.scan(text.as_bytes(), |needle, at| {
            let places = self.list.places(needle);
            if let Some(&place) = places.get(places.partition_point(|place| *place < from))
                && first.is_none_or(|first| place < first)
                && text.as_bytes()[at..].starts_with(self.needle(place).as_bytes())
            {
                first = Some(place);
            }
            false
        });
        first
    }

    /// Replaces known secrets one needle after the other. Later needles see earlier replacements.
    /// `None` if there are none.
    #[inline]
    fn scrub(self, input: &str, key: &MarkerKey) -> Option<Box<ScrubOutcome>> {
        self.first_in(input, (0, 0)).map(|first| self.scrub_from(input, first, key))
    }

    #[inline(never)]
    fn scrub_from(self, input: &str, first: Place, key: &MarkerKey) -> Box<ScrubOutcome> {
        let mut text = Cow::Borrowed(input);
        let mut findings = Vec::new();
        let mut found = Some(first);
        while let Some((i, j)) = found {
            let raw = self.needle((i, 0)).as_bytes();
            let marker = redact(SecretSignal::KnownSecret, raw, key, &mut findings);
            let edits: Vec<_> = text
                .match_indices(self.needle((i, j)))
                .map(|(at, needle)| Edit { range: at..at + needle.len(), marker: &marker })
                .collect();
            let replaced = rewrite(&text, &edits);
            replace_cow_owned(&mut text, replaced);
            found = self.first_in(&text, (i, j + 1));
        }
        Box::new(ScrubOutcome { text: text.into_owned(), findings })
    }
}

/// Registered secrets, compiled to be looked for in many texts. It never changes, so a scan does
/// not touch a secret unless the text seems to have it.
///
/// The functions that take a slice, like [`contains_secret_with_known`], have to compare every
/// secret in it with those they last saw, for every text. Dropping the registry wipes the secrets
/// and all that was made from them.
#[derive(Default)]
pub struct SecretRegistry {
    secrets: Box<[KnownSecret]>,
    /// `None` without any needles.
    list: Option<KnownList>,
}

impl SecretRegistry {
    #[must_use]
    pub fn new(secrets: Vec<KnownSecret>) -> Self {
        let any = secrets.iter().any(|secret| !secret.body.needles.is_empty());
        Self {
            list: any.then(|| KnownList::new(&secrets)),
            secrets: secrets.into(),
        }
    }

    #[must_use]
    pub fn secrets(&self) -> &[KnownSecret] {
        &self.secrets
    }

    #[inline]
    fn known(&self) -> Option<Known<'_>> {
        let list = self.list.as_ref()?;
        Some(Known { secrets: &self.secrets, list })
    }

    /// Like [`contains_secret_with_known`].
    #[must_use]
    pub fn contains_secret(&self, input: &str) -> bool {
        contains_builtin(input) || self.known().is_some_and(|known| known.is_in(input))
    }

    /// Whether [`SecretGuardMode::Reject`] refuses `input`: the answer of
    /// [`Self::contains_secret`], from a scan that ends at the first secret it can confirm.
    pub(crate) fn refuses(&self, input: &str) -> bool {
        secret_scan::scan(input.as_bytes(), &mut RejectFinder::new(input))
            || self.known().is_some_and(|known| known.is_in(input))
    }

    /// Like [`scrub_text_with_known`].
    #[must_use]
    pub fn scrub_text(&self, input: &str) -> ScrubOutcome {
        self.scrub_text_with_key(input, &PROCESS_KEY)
    }

    /// [`Self::scrub_text`] with the markers of the store that `key` belongs to.
    pub(crate) fn scrub_text_with_key(&self, input: &str, key: &MarkerKey) -> ScrubOutcome {
        let new = scrub_builtin(input, self.scrub_known(input, key), key);
        new.map_or_else(|| unchanged(input), |new| *new)
    }

    /// The text is `Cow::Borrowed(input)`, without any allocation, if it has no secret.
    pub(crate) fn scrub<'a>(
        &self,
        input: &'a str,
        key: &MarkerKey,
    ) -> (Cow<'a, str>, Vec<ScrubFinding>) {
        match scrub_builtin(input, self.scrub_known(input, key), key) {
            None => (Cow::Borrowed(input), Vec::new()),
            Some(new) => (Cow::Owned(new.text), new.findings),
        }
    }

    #[inline]
    fn scrub_known(&self, input: &str, key: &MarkerKey) -> Option<Box<ScrubOutcome>> {
        self.known()?.scrub(input, key)
    }
}

impl std::fmt::Debug for SecretRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SecretRegistry({} secrets)", self.secrets.len())
    }
}

/// Calls `look` with the list for `known`, which is made now if there is none.
///
/// The list goes as soon as one of the secrets does. If more than 16 slices take turns that have a
/// secret in common, they get a new list each time, and are better off with a [`SecretRegistry`]
/// each.
#[inline]
fn with_list<R>(known: &[KnownSecret], look: impl FnOnce(Known<'_>) -> R) -> Option<R> {
    thread_local! {
        static LISTS: Cache<KnownList> = const { Cache::new() };
    }
    let look = |list: &KnownList| look(Known { secrets: known, list });
    with_value(&LISTS, known, || KnownList::new(known), look)
}

const ENV_KEY_EXACT: &[&str] = &["SECRET", "TOKEN", "PASSWORD", "AUTH", "DSN"];
const ENV_KEY_CONTAINS: &[&str] = &[
    "_KEY",
    "_SECRET",
    "_TOKEN",
    "_PASS",
    "PASSWORD",
    "PASSWD",
    "PGPASS",
    "MYSQL_PWD",
    "_AUTH",
    "_CREDENTIAL",
    "_DSN",
    "_WEBHOOK",
    "APIKEY",
];

const RANDOM_MIN_LEN: usize = 24;
const RANDOM_MIN_BITS_PER_CHAR: f64 = 4.0;
/// Fewer different characters than 2^4 cannot have 4 bits of entropy each.
const RANDOM_MIN_DISTINCT: u32 = 16;
const RANDOM_CHARS_PER_SWITCH: usize = 5;

/// Adds what was found at `raw` to `findings` and returns what to put in its place.
fn redact(
    signal: SecretSignal,
    raw: &[u8],
    key: &MarkerKey,
    findings: &mut Vec<ScrubFinding>,
) -> String {
    let fingerprint = key.fingerprint(raw);
    let marker = format!("[REDACTED:kbn:{}:{fingerprint}]", signal.tag());
    findings.push(ScrubFinding { signal, fingerprint });
    marker
}

struct Edit<M> {
    range: Range<usize>,
    marker: M,
}

/// `input` with every range replaced. They have to be in order and may not overlap.
///
/// What is left can have secrets that a later rule finds. The result has its final size from the
/// start, because growing would leave copies of them behind.
fn rewrite<M: AsRef<str>>(input: &str, edits: &[Edit<M>]) -> String {
    let removed: usize = edits.iter().map(|edit| edit.range.len()).sum();
    let added: usize = edits.iter().map(|edit| edit.marker.as_ref().len()).sum();
    let len = input.len() - removed + added;
    let mut out = String::with_capacity(len);
    let mut copied = 0;
    for Edit { range, marker } in edits {
        out.push_str(&input[copied..range.start]);
        out.push_str(marker.as_ref());
        copied = range.end;
    }
    out.push_str(&input[copied..]);
    debug_assert_eq!(out.len(), len);
    out
}

/// [`rewrite`] with what `next` returns until it has no more. `None` if there is nothing.
fn rewrite_each(input: &str, mut next: impl FnMut() -> Option<Edit<String>>) -> Option<String> {
    let first = next()?;
    // Mostly there is only one, which needs no vector.
    let Some(second) = next() else {
        return Some(rewrite(input, &[first]));
    };
    let edits: Vec<_> = [first, second].into_iter().chain(std::iter::from_fn(next)).collect();
    Some(rewrite(input, &edits))
}

/// Scrubs free text using all heuristic & format detectors. The hashes in the markers have a key
/// that this process made up, so they differ from those of any store and of the next process.
#[must_use]
pub fn scrub_text(input: &str) -> ScrubOutcome {
    scrub_text_with_known(input, &[])
}

/// Scrubs free text against both caller-supplied [`KnownSecret`] values (including URL, JSON,
/// Base64, and masked forms) and all built-in secret detectors. For the markers see [`scrub_text`].
#[must_use]
pub fn scrub_text_with_known(input: &str, known: &[KnownSecret]) -> ScrubOutcome {
    scrub_text_with_key(input, known, &PROCESS_KEY)
}

/// [`scrub_text_with_known`] with the markers of the store that `key` belongs to.
fn scrub_text_with_key(input: &str, known: &[KnownSecret], key: &MarkerKey) -> ScrubOutcome {
    let new = if known.is_empty() { None } else { scrub_known(input, known, key) };
    scrub_builtin(input, new, key).map_or_else(|| unchanged(input), |new| *new)
}

/// Not inlined, to keep [`scrub_text`] short.
#[inline(never)]
fn scrub_known(input: &str, known: &[KnownSecret], key: &MarkerKey) -> Option<Box<ScrubOutcome>> {
    if input.len() < MIN_NEEDLE {
        return None;
    }
    with_list(known, |known| known.scrub(input, key)).flatten()
}

#[inline]
fn unchanged(input: &str) -> ScrubOutcome {
    ScrubOutcome { text: input.to_owned(), findings: Vec::new() }
}

#[inline]
fn replace_cow_owned<'a>(slot: &mut Cow<'a, str>, next: String) {
    if let Cow::Owned(prev) = std::mem::replace(slot, Cow::Owned(next)) {
        wipe_string(prev);
    }
}

/// Applies the built-in rules to `input`, or to `new`, which is what it was replaced with when it
/// had known secrets. `None` if it had no secret at all.
///
/// Most texts have none. So nothing is made for them, and what a scrub returns is behind a pointer.
#[inline]
fn scrub_builtin(
    input: &str,
    new: Option<Box<ScrubOutcome>>,
    key: &MarkerKey,
) -> Option<Box<ScrubOutcome>> {
    let text = new.as_ref().map_or(input, |new| &new.text);
    let mut found = Finder::new(text, Want::All);
    secret_scan::scan(text.as_bytes(), &mut found);
    let Finder { pem, assignment, .. } = found;
    if !pem && !assignment && found.token.is_none() {
        return new;
    }
    let token = found.token;
    rewrite_found(input, new, pem, assignment, token, key)
}

/// The order is known secrets, PEM blocks, assignments and then tokens. Every rewrite can move
/// line and token boundaries, so tokens found before one are looked for again.
#[inline(never)]
fn rewrite_found(
    input: &str,
    new: Option<Box<ScrubOutcome>>,
    pem: bool,
    assignment: bool,
    mut token: Option<(Range<usize>, SecretSignal)>,
    key: &MarkerKey,
) -> Option<Box<ScrubOutcome>> {
    let (mut text, mut findings) = match new {
        None => (Cow::Borrowed(input), Vec::new()),
        Some(new) => (Cow::Owned(new.text), new.findings),
    };
    let mut rewritten = false;
    if pem && let Some(out) = scrub_pem_blocks(&text, key, &mut findings) {
        replace_cow_owned(&mut text, out);
        rewritten = true;
    }
    if (assignment || rewritten)
        && let Some(out) = scrub_env_assignments(&text, key, &mut findings)
    {
        replace_cow_owned(&mut text, out);
        rewritten = true;
    }
    if rewritten {
        token = first_token(&text);
    }
    let mut from = 0;
    let out = rewrite_each(&text, || {
        let (range, signal) = token.take()?;
        let range = from + range.start..from + range.end;
        from = range.end;
        token = first_token(&text[from..]);
        let marker = redact(signal, text[range.clone()].as_bytes(), key, &mut findings);
        Some(Edit { range, marker })
    });
    if let Some(out) = out {
        replace_cow_owned(&mut text, out);
    }
    match text {
        // What looked like a secret was none.
        Cow::Borrowed(_) => None,
        Cow::Owned(text) => Some(Box::new(ScrubOutcome { text, findings })),
    }
}

/// Returns whether scrubbing would produce any findings, without allocating or hashing.
#[must_use]
pub fn contains_secret_with_known(input: &str, known: &[KnownSecret]) -> bool {
    contains_builtin(input)
        || input.len() >= MIN_NEEDLE
            && with_list(known, |known| known.is_in(input)).unwrap_or(false)
}

fn contains_builtin(input: &str) -> bool {
    secret_scan::scan(input.as_bytes(), &mut Finder::new(input, Want::Any))
}

fn first_token(text: &str) -> Option<(Range<usize>, SecretSignal)> {
    let mut finder = Finder::new(text, Want::Token);
    secret_scan::scan(text.as_bytes(), &mut finder);
    finder.token
}

/// When a [`Finder`] has seen enough.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Want {
    /// Whether there is any secret.
    Any,
    /// Whether there is any secret, with fast paths for the write guard.
    Reject,
    /// Only the first token, no PEM blocks or assignments.
    Token,
    /// The first token, and whether there are PEM blocks or assignments anywhere.
    All,
}

/// Applies the built-in rules to the places [`secret_scan::scan`] reports.
///
/// Nothing here may go over the same bytes again for every place reported, or a text made for it
/// would take quadratic time. Looking back always ends at the previous place of that kind, and a
/// token is classified only once.
struct Finder<'a> {
    text: &'a str,
    want: Want,
    pem: bool,
    pem_checked: bool,
    assignment: bool,
    token: Option<(Range<usize>, SecretSignal)>,
    /// The last token that turned out to be harmless.
    harmless: Range<usize>,
}

impl<'a> Finder<'a> {
    fn new(text: &'a str, want: Want) -> Self {
        Self {
            text,
            want,
            pem: false,
            pem_checked: false,
            assignment: false,
            token: None,
            harmless: 0..0,
        }
    }

    /// Classifies the token around `at`. Returns whether the scan can end.
    fn token_at(&mut self, at: usize) -> bool {
        // In the block with the first match there may be an earlier token still to come.
        if self.harmless.contains(&at) || self.token.as_ref().is_some_and(|(t, _)| at >= t.start) {
            return false;
        }
        let bytes = self.text.as_bytes();
        let delimiter = |b: &u8| IS_DELIM[usize::from(*b)];
        let start = bytes[..at].iter().rposition(delimiter).map_or(0, |i| i + 1);
        let end = bytes[at..]
            .iter()
            .position(delimiter)
            .map_or(bytes.len(), |i| at + i);
        let flags = bytes[start..end]
            .iter()
            .fold(0, |flags, &b| flags | BYTE_CLASS[usize::from(b)]);
        let core = self.text[start..end].trim_end_matches(['.', '!', '?']);
        match classify_token_range(core, flags) {
            Some((range, signal)) => {
                self.token = Some((start + range.start..start + range.end, signal));
                self.want != Want::All
            }
            None => {
                self.harmless = start..end;
                false
            }
        }
    }

    /// Where the provider prefix starts that has its first `_` or `-` at `at`.
    #[inline]
    fn provider_prefix(&self, at: usize) -> Option<usize> {
        let bytes = self.text.as_bytes();
        let len = match &bytes[at.saturating_sub(3)..=at] {
            [.., b's' | b'r' | b'p', b'k', b'_']
            | [.., b's', b'k', b'-']
            | [.., b'r', b'e', b'_']
            | [.., b'h', b'f', b'_'] => 2,
            [b'g', b'h', b'p' | b'o' | b's' | b'u', b'_']
            | [b'n', b'p', b'm', b'_']
            | [b's', b'b', b'p', b'_']
            | [b'h', b'y', b'p', b'_']
            | [b'k', b'b', b'n', b'_'] => 3,
            [b'o', b'x', b'b' | b'p' | b'a', b'-'] | [b'y', b'p', b'i', b'-'] => 4,
            [b'p', b'a', b't', b'-'] | [b's', b'e', b'c', b'_'] => 5,
            [b'h', b'u', b'b', b'_'] => 6,
            _ => return None,
        };
        self.provider_token(at.checked_sub(len)?)
    }

    /// Confirms a provider prefix starting at `start` for a yes/no scan.
    #[inline]
    fn any_provider_at(&mut self, start: usize) -> bool {
        if self.harmless.contains(&start) {
            return false;
        }
        let bytes = self.text.as_bytes();
        if (start == 0 || IS_DELIM[usize::from(bytes[start - 1])])
            && let Some(rule) = provider_rule(&bytes[start..])
            && !rule.check_tail
        {
            let at = start + rule.min_len - 1;
            if at < bytes.len()
                && !IS_DELIM[usize::from(bytes[at])]
                && !matches!(bytes[at], b'.' | b'!' | b'?')
            {
                return true;
            }
        }
        self.token_at(start)
    }

    /// `start`, if a part of a token begins there that has a provider prefix.
    #[inline]
    fn provider_token(&self, start: usize) -> Option<usize> {
        let bytes = self.text.as_bytes();
        if start > 0 {
            let before = bytes[start - 1];
            let class = BYTE_CLASS[usize::from(before)];
            if class & (DELIM | COLON | EQUALS | QUERY_AMP) == 0 && before != b'/' {
                return None;
            }
        }
        // No rule looks further than this: `github_pat_` with 8 bytes or `sk-` with 16.
        let head = &bytes[start..bytes.len().min(start + 19)];
        let end = head.iter().position(|&b| IS_DELIM[usize::from(b)]);
        matches_provider_prefix(&head[..end.unwrap_or(head.len())]).then_some(start)
    }

    /// Whether the `=` at `at` is the one of an assignment to a credential.
    #[inline]
    fn assignment_at(&self, at: usize) -> bool {
        // Both rules want a name in uppercase in front. In code, most have one in lowercase.
        let before = self.text.as_bytes()[..at].iter().rfind(|b| **b != b' ');
        let ends_name = |b: &u8| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_';
        before.is_some_and(|b| ends_name(b) || !b.is_ascii_graphic()) && self.names_secret_at(at)
    }

    #[inline(never)]
    fn names_secret_at(&self, at: usize) -> bool {
        self.line_assignment_at(at) || inline_assignment(self.text, at).is_some()
    }

    /// The same for an assignment that has the line to itself.
    fn line_assignment_at(&self, at: usize) -> bool {
        let bytes = self.text.as_bytes();
        // Any other byte that `str::trim` might remove is part of a longer code point.
        let space = |b: &u8| *b != b'\n' && (b.is_ascii_whitespace() || *b == 0x0B || *b >= 0x80);
        let back = |to: usize, keep: &dyn Fn(&u8) -> bool| {
            bytes[..to]
                .iter()
                .rposition(|b| !keep(b))
                .map_or(0, |i| i + 1)
        };
        let key_end = back(at, &space);
        let key = back(key_end, &|b| {
            b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_'
        });
        if key == key_end {
            return false;
        }
        let mut start = back(key, &space);
        if start < key && bytes[..start].ends_with(b"export") {
            start = back(start - 6, &space);
        }
        if start > 0 && bytes[start - 1] != b'\n' {
            return false;
        }
        let end = bytes[at..].iter().position(|&b| b == b'\n');
        let line = &self.text[start..end.map_or(bytes.len(), |i| at + i)];
        env_assignment(line).is_some()
    }

    fn pem_at(&mut self, at: usize) -> bool {
        let bytes = self.text.as_bytes();
        if !bytes[at + 1..].starts_with(b"BEGIN ") || !bytes[..at].ends_with(b"----") {
            return false;
        }
        // Looks through all of the text from here on, so once is enough.
        if !std::mem::replace(&mut self.pem_checked, true) {
            self.pem = private_pem_header(&self.text[at - 4..]).is_some();
        }
        self.pem
    }
}

/// A [`Finder`] that only asks whether there is any secret. Its `ANY` answer is a constant, so
/// the scan does not pay for a runtime question on the clean path.
struct RejectFinder<'a>(Finder<'a>);

impl<'a> RejectFinder<'a> {
    #[inline]
    fn new(text: &'a str) -> Self {
        Self(Finder::new(text, Want::Reject))
    }
}

impl Visitor for RejectFinder<'_> {
    const ANY: bool = true;

    #[inline]
    fn mark(&mut self, at: usize) -> bool {
        self.0.mark(at)
    }

    #[inline]
    fn run(&mut self, start: usize) -> bool {
        self.0.token_at(start)
    }

    const DELIMITER: &'static [bool; 256] = &IS_DELIM;
}

impl Visitor for Finder<'_> {
    #[inline]
    fn mark(&mut self, at: usize) -> bool {
        let bytes = self.text.as_bytes();
        match bytes[at] {
            b'=' if self.want != Want::Token && !self.assignment => {
                // In a row of `=` only the first one can follow a key.
                self.assignment = at > 0 && bytes[at - 1] != b'=' && self.assignment_at(at);
                self.assignment && matches!(self.want, Want::Any | Want::Reject)
            }
            mark @ (b'_' | b'-') => {
                if mark == b'-' && self.want != Want::Token && self.pem_at(at) {
                    return matches!(self.want, Want::Any | Want::Reject);
                }
                match self.provider_prefix(at) {
                    Some(start) => {
                        if self.want == Want::Reject {
                            self.any_provider_at(start)
                        } else {
                            self.token_at(start)
                        }
                    }
                    None => false,
                }
            }
            b'@' => {
                // `user:password@` directly after `://`, so without another `/` or `@`.
                let mut i = at;
                while i > 0 && !ENDS_USER[usize::from(bytes[i - 1])] {
                    i -= 1;
                }
                bytes[..i].ends_with(b"://") && self.token_at(at)
            }
            b'A' | b'a' if at >= 3 => {
                matches!(&bytes[at - 3..=at], b"AKIA" | b"ASIA" | b"AIza")
                    && self.provider_token(at - 3).is_some_and(|start| {
                        if self.want == Want::Reject {
                            self.any_provider_at(start)
                        } else {
                            self.token_at(start)
                        }
                    })
            }
            _ => false,
        }
    }

    #[inline]
    fn run(&mut self, start: usize) -> bool {
        self.token_at(start)
    }

    const DELIMITER: &'static [bool; 256] = &IS_DELIM;
}

/// Where `needle` first is in `text`. For a few bytes in a short text this takes less than
/// `str::find`, which prepares every search.
#[inline]
fn find_short<const N: usize>(text: &[u8], needle: &[u8; N]) -> Option<usize> {
    text.windows(N).position(|w| w == needle)
}

/// The first header of a private key in `input`, from its `-----BEGIN ` to the closing `-----`.
fn private_pem_header(input: &str) -> Option<Range<usize>> {
    let bytes = input.as_bytes();
    let mut from = 0;
    loop {
        let start = from + find_short(&bytes[from..], b"-----BEGIN ")?;
        let name = start + 11;
        let end = name + find_short(&bytes[name..], b"-----")? + 5;
        let header = &bytes[start..end];
        if find_short(header, b"PRIVATE KEY").is_some()
            || find_short(header, b"RSA PRIVATE").is_some()
            || find_short(header, b"EC PRIVATE").is_some()
            || find_short(header, b"OPENSSH PRIVATE").is_some()
            || find_short(header, b"PGP PRIVATE").is_some()
        {
            return Some(start..end);
        }
        // Advance only past "-----BEGIN " (not past the closing "-----") so overlapping
        // headers like "-----BEGIN X-----BEGIN PRIVATE KEY-----" cannot swallow the real header.
        from = name;
    }
}

fn next_pem_block(input: &str) -> Option<Range<usize>> {
    let header = private_pem_header(input)?;
    let body = &input[header.end..];
    let end = body
        .find("-----END ")
        .and_then(|e| {
            body[e + 9..]
                .find("-----")
                .map(|k| header.end + e + 9 + k + 5)
        })
        .unwrap_or(input.len());
    Some(header.start..end)
}

fn scrub_pem_blocks(
    input: &str,
    key: &MarkerKey,
    findings: &mut Vec<ScrubFinding>,
) -> Option<String> {
    let mut from = 0;
    rewrite_each(input, || {
        let range = next_pem_block(&input[from..])?;
        let range = from + range.start..from + range.end;
        from = range.end;
        let raw = input[range.clone()].as_bytes();
        let marker = redact(SecretSignal::PemPrivateKey, raw, key, findings);
        Some(Edit { range, marker })
    })
}

fn scrub_env_assignments(
    input: &str,
    key: &MarkerKey,
    findings: &mut Vec<ScrubFinding>,
) -> Option<String> {
    let mut start = 0;
    let mut lines = input.split('\n');
    // A line that is no assignment as a whole, where it starts, and how far it was looked through
    // for assignments in the middle of it.
    let mut inline = ("", 0, 0);
    rewrite_each(input, || {
        loop {
            let (line, line_start, from) = &mut inline;
            while let Some(at) = line[*from..].find('=').map(|i| *from + i) {
                let Some(value) = inline_assignment(line, at) else {
                    *from = at + 1;
                    continue;
                };
                *from = value.end;
                let raw = line[value.clone()].as_bytes();
                let marker = redact(SecretSignal::EnvKeyName, raw, key, findings);
                let range = *line_start + value.start..*line_start + value.end;
                return Some(Edit { range, marker });
            }
            let line = lines.next()?;
            let line_start = start;
            start += line.len() + 1;
            let Some((lead, raw_key, value)) = env_assignment(line) else {
                inline = (line, line_start, 0);
                continue;
            };
            inline = ("", 0, 0);
            // All after the `=`, also the quotes and spaces around the value.
            let range = line_start + lead.len() + raw_key.len() + 1..line_start + line.len();
            let marker = redact(SecretSignal::EnvKeyName, value.as_bytes(), key, findings);
            return Some(Edit { range, marker });
        }
    })
}

fn env_assignment(line: &str) -> Option<(&str, &str, &str)> {
    let trimmed = line.trim_start();
    let lead_len = line.len() - trimmed.len();
    let (export_len, body) = match trimmed.strip_prefix("export") {
        Some(after) if after.starts_with([' ', '\t']) => {
            let body = after.trim_start_matches([' ', '\t']);
            (trimmed.len() - body.len(), body)
        }
        _ => (0, trimmed),
    };
    let (raw_key, raw_val) = body.split_once('=')?;
    let key = raw_key.trim();
    if key.is_empty()
        || !key
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        || !key.bytes().any(|b| b.is_ascii_uppercase())
    {
        return None;
    }
    let val_trimmed = raw_val.trim();
    let unquoted = val_trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| {
            val_trimmed
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))
        })
        .unwrap_or(val_trimmed);
    if !names_a_credential(key) || is_exempt_value(key, unquoted) {
        return None;
    }
    Some((&line[..lead_len + export_len], raw_key, unquoted))
}

fn names_a_credential(key: &str) -> bool {
    ENV_KEY_EXACT.contains(&key) || ENV_KEY_CONTAINS.iter().any(|needle| key.contains(needle))
}

fn is_exempt_value(key: &str, value: &str) -> bool {
    value.is_empty()
        || value.starts_with("[REDACTED:kbn:")
        || value.starts_with("HYP_GHOST_")
        || value.starts_with('$')
        || is_placeholder_value(value)
        || (key.ends_with("_CLIENT_ID") && !matches_provider_prefix(value.as_bytes()))
}

/// How much of a value is looked at to decide what it is. Anything longer is not a placeholder.
/// This keeps a text full of `=` from taking quadratic time.
const INLINE_WINDOW: usize = 512;

/// The value that the `=` at `at` gives to a credential in the middle of a line, as in `the local
/// setup uses DB_PASSWORD=hunter22`.
///
/// Most of what has this shape in prose and code is not a secret: `MAX_TOKENS=4096`,
/// `SORT_KEY=created_at`, `connect(API_KEY=api_key)`. So the name, the value or both have to say
/// more than [`env_assignment`] asks for, which has only `.env` lines to deal with.
fn inline_assignment(text: &str, at: usize) -> Option<Range<usize>> {
    let bytes = text.as_bytes();
    // `==`, `=>` and `=~` assign nothing.
    if matches!(bytes.get(at + 1)?, b'=' | b'>' | b'~') {
        return None;
    }
    let is_blank = |b: &u8| matches!(b, b' ' | b'\t');
    let key_end = bytes[..at].iter().rposition(|b| !is_blank(b))? + 1;
    let in_key = |b: &u8| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_';
    let key_start = bytes[..key_end].iter().rposition(|b| !in_key(b)).map_or(0, |i| i + 1);
    let before = key_start.checked_sub(1).map(|i| bytes[i]);
    let key = &text[key_start..key_end];
    if before.is_some_and(|b| b.is_ascii_lowercase()) || !names_a_credential(key) {
        return None;
    }

    let start = at + 1 + bytes[at + 1..].iter().position(|b| !is_blank(b))?;
    let spaced = key_end != at || start != at + 1;
    let quote = bytes[start];
    if matches!(quote, b'"' | b'\'' | b'`') {
        // `"DB_PASSWORD="` is a string that ends here.
        if before == Some(quote) {
            return None;
        }
        let start = start + 1;
        let end = start + end_of_quoted(&bytes[start..], quote);
        let value = &text[start..end];
        // The same for `"export TOKEN=", token, "\n"`.
        if value.starts_with([' ', '\t', ',', ')', ';', '+']) {
            return None;
        }
        return is_inline_credential(key, clip(value), false, false).then_some(start..end);
    }

    if spaced && is_declared(&text[..key_start]) {
        return None;
    }
    let window = &bytes[start..bytes.len().min(start + INLINE_WINDOW)];
    match end_of_plain(window) {
        Some(len) => {
            let end = start + without_punctuation(&window[..len]);
            is_inline_credential(key, &text[start..end], true, spaced).then_some(start..end)
        }
        None if start + window.len() == bytes.len() => {
            let end = start + without_punctuation(window);
            is_inline_credential(key, &text[start..end], true, spaced).then_some(start..end)
        }
        None => is_inline_credential(key, clip(&text[start..]), true, spaced).then(|| {
            let len = end_of_plain(&bytes[start..]).unwrap_or(bytes.len() - start);
            start..start + without_punctuation(&bytes[start..start + len])
        }),
    }
}

/// Whether the line that ends with `before` declares something, like `pub const VK_A: VIRTUAL_KEY`
/// in front of ` = 65;`. No language takes a string without quotes there, so it is not a secret.
fn is_declared(before: &str) -> bool {
    let bytes = before.as_bytes();
    let from = bytes.len().saturating_sub(INLINE_WINDOW);
    let Some(start) = bytes[from..].iter().rposition(|&b| b == b'\n').map(|i| from + i + 1).or((from == 0).then_some(0))
    else {
        return false;
    };
    before[start..]
        .split_ascii_whitespace()
        .find(|word| !(word.starts_with("pub") || matches!(*word, "export" | "declare")))
        .is_some_and(|word| matches!(word, "const" | "static" | "type" | "let" | "var"))
}

fn clip(value: &str) -> &str {
    let mut end = value.len().min(INLINE_WINDOW);
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// Up to the closing quote, or to the end of the line if there is none.
fn end_of_quoted(bytes: &[u8], quote: u8) -> usize {
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'\n' => return i,
            _ if escaped => escaped = false,
            b'\\' => escaped = true,
            _ if b == quote => return i,
            _ => {}
        }
    }
    bytes.len()
}

/// Up to the next space, or to a quote that closes something around the assignment. Other quotes
/// may be part of a password.
fn end_of_plain(bytes: &[u8]) -> Option<usize> {
    bytes.iter().enumerate().position(|(i, b)| {
        b.is_ascii_whitespace()
            || (matches!(b, b'"' | b'\'' | b'`')
                && bytes.get(i + 1).is_none_or(|next| {
                    next.is_ascii_whitespace() || b",:;.!?)]}>\\".contains(next)
                }))
    })
}

/// The length of `value` without what belongs to the sentence or brackets around it. `!` and `?`
/// stay, as passwords end in those too.
fn without_punctuation(value: &[u8]) -> usize {
    let mut len = value.len();
    for _ in 0..8 {
        let opens = match value[..len].last() {
            Some(b'.' | b',' | b';' | b':' | b'\\' | b'"' | b'\'' | b'`') => None,
            Some(b')') => Some(b'('),
            Some(b']') => Some(b'['),
            Some(b'}') => Some(b'{'),
            Some(b'>') => Some(b'<'),
            _ => break,
        };
        if opens.is_some_and(|open| value[..len].contains(&open)) {
            break;
        }
        len -= 1;
    }
    len
}

/// What `SOMETHING_KEY` is when it names no credential.
const PLAIN_KEYS: &[&str] = &[
    "ANON", "CACHE", "COMPOSITE", "FACT", "FOREIGN", "GROUP", "HASH", "HOT", "IDEMPOTENCY", "INDEX",
    "LOOKUP", "MODEL", "OBJECT", "PARTITION", "PRIMARY", "PUBLIC", "PUBLISHABLE", "RANGE", "REGISTRY",
    "ROUTING", "ROW", "SHARD", "SORT", "STORAGE", "UNIQUE",
];

/// What people write where a credential would be.
const NOT_VALUES: &[&str] = &[
    "apikey", "disabled", "dummy", "empty", "enabled", "foobar", "hidden", "here", "insert",
    "invalid", "missing", "optional", "password", "required", "secret", "something", "string",
    "token", "undefined", "unset", "value", "whatever",
];

/// `plain` is a value without quotes, and `spaced` one with a space on either side of the `=`.
fn is_inline_credential(key: &str, value: &str, plain: bool, spaced: bool) -> bool {
    if value.len() < 4 || is_exempt_value(key, value) || is_stand_in(key, value) {
        return false;
    }
    let bytes = value.as_bytes();
    let last = key.rsplit('_').find(|word| !word.is_empty()).unwrap_or(key);
    let is_word = bytes.iter().all(|b| b.is_ascii_alphabetic() || *b == b'_');
    let password = ["PASSWORD", "PASSWD", "PASSPHRASE", "PGPASS", "PWD"].iter().any(|end| last.ends_with(end))
        // `FIRST_PASS=done` is about something else.
        || (last == "PASS" && (!is_word || bytes.len() >= 8));
    if plain {
        if is_expression(key, value) {
            return false;
        }
        // `const TOKEN = token_from(x)`, `SECRET = 5` and `the TOKEN = whatever you like`.
        let is_number = bytes.iter().all(u8::is_ascii_digit);
        if spaced && (is_word || (is_number && !password)) {
            return false;
        }
    }
    let named = password
        || matches!(last, "SECRET" | "TOKEN" | "CREDENTIAL" | "CREDENTIALS")
        || last.ends_with("APIKEY")
        || (last == "KEY" && bytes.len() >= 8 && {
            let kind = key.trim_end_matches('_').trim_end_matches("_KEY").rsplit('_').next();
            !kind.is_some_and(|kind| PLAIN_KEYS.contains(&kind))
        });
    let is_url = (key.contains("_WEBHOOK") || last == "DSN") && value.contains("://") && bytes.len() >= 20;
    // Any other name, such as `API_TOKENS`, `SECRET_KEY_BASE` or `CACHE_KEY`: only what looks made up.
    let random = || {
        let token = bytes.iter().all(|b| b.is_ascii_alphanumeric() || b"_-+/=.".contains(b));
        token && bytes.len() >= 12 && class_switches(bytes).0 >= 3 && !is_canonical_uuid(bytes)
    };
    named || is_url || random()
}

/// Whether `value` only shows where the credential goes: `<token>`, `{{ token }}`, `****`,
/// `xxxxxxxx`, `your-token`, or the name once more as in `API_KEY=api_key`.
fn is_stand_in(key: &str, value: &str) -> bool {
    let bytes = value.as_bytes();
    if matches!((bytes[0], bytes[bytes.len() - 1]), (b'<', b'>') | (b'{', b'}') | (b'[', b']') | (b'%', b'%')) {
        return true;
    }
    let letters = |s: &str| -> String {
        s.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
    };
    let word = letters(value);
    value.chars().all(|c| matches!(c, '*' | '.' | '…' | '•' | '-' | '_' | '#' | 'x' | 'X'))
        || value.get(..5).is_some_and(|s| s.eq_ignore_ascii_case("your-"))
        || NOT_VALUES.contains(&word.as_str())
        || (word.len() >= 4 && letters(key).ends_with(&word))
}

/// Whether `value` is code that gets the credential from somewhere: `os.environ["TOKEN"]`,
/// `load_key(path)`, `self.config.api_key`.
fn is_expression(key: &str, value: &str) -> bool {
    let bytes = value.as_bytes();
    let in_path = |b: &u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':');
    if bytes[0].is_ascii_digit() {
        return false;
    }
    let Some(end) = bytes.iter().position(|b| !in_path(b)) else {
        // Only a path. It counts if it starts or ends in a way that no password does.
        let roots = ["process.env.", "os.environ", "import.meta.env.", "std::env::", "self.", "this."];
        let name = value.rsplit(['.', ':']).next().unwrap_or(value);
        return roots.iter().any(|root| value.starts_with(root))
            || (name.len() < value.len() && name.len() >= 3 && is_stand_in(key, name));
    };
    match (bytes[end], bytes.get(end + 1)) {
        _ if end == 0 => false,
        (b'(' | b'[', None | Some(b'"' | b'\'')) => true,
        (b'(', Some(_)) => bytes.ends_with(b")") || bytes.ends_with(b"?"),
        _ => false,
    }
}

fn is_placeholder_value(val: &str) -> bool {
    [
        "true",
        "false",
        "null",
        "none",
        "changeme",
        "example",
        "placeholder",
        "xxx",
        "redacted",
    ]
    .iter()
    .any(|s| val.eq_ignore_ascii_case(s))
        || ["your_", "<your", "replace_"].iter().any(|prefix| {
            val.get(..prefix.len())
                .is_some_and(|s| s.eq_ignore_ascii_case(prefix))
        })
}

const LOWER: u8 = 1;
const UPPER: u8 = 2;
const DIGIT: u8 = 4;
const DELIM: u8 = 8;
const COLON: u8 = 16;
const EQUALS: u8 = 32;
const QUERY_AMP: u8 = 128;
const BYTE_CLASS: [u8; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = match i as u8 {
            b'a'..=b'z' => LOWER,
            b'A'..=b'Z' => UPPER,
            b'0'..=b'9' => DIGIT,
            b':' => COLON,
            b'=' => EQUALS,
            b'?' | b'&' => QUERY_AMP,
            b'"' | b'\'' | b'`' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'(' | b')' | b','
            | b';' => DELIM,
            b if b.is_ascii_whitespace() => DELIM,
            _ => 0,
        };
        i += 1;
    }
    table
};

const IS_DELIM: [bool; 256] = {
    let mut table = [false; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = BYTE_CLASS[i] == DELIM;
        i += 1;
    }
    table
};

/// What cannot be in the user and password of a URL, or not after an earlier `@` was looked at.
const ENDS_USER: [bool; 256] = {
    let mut table = IS_DELIM;
    table[b'/' as usize] = true;
    table[b'@' as usize] = true;
    table
};

fn is_valid_ghost_token(token: &str) -> bool {
    token.strip_prefix("HYP_GHOST_").is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    })
}

fn classify_token_range(token: &str, flags: u8) -> Option<(std::ops::Range<usize>, SecretSignal)> {
    if is_valid_ghost_token(token) {
        return None;
    }
    if flags & COLON != 0 && url_has_password(token) {
        return Some((0..token.len(), SecretSignal::UrlCredentials));
    }
    if matches_provider_prefix(token.as_bytes()) {
        return Some((0..token.len(), SecretSignal::ProviderPrefix));
    }
    // Check sub-tokens separated by `=`, `?`, `&`, or `:` (e.g. `STRIPE=sk_live_...`,
    // `Authorization:sk_live_...`, `https://api.example.com?key=sk_live_...&foo=1`), plus `/`
    // segments for unambiguous provider prefixes (`https://host/path/sk_live_...`).
    let bytes = token.as_bytes();
    if flags & (EQUALS | QUERY_AMP | COLON) != 0 {
        let mut seg_start = 0usize;
        while seg_start < bytes.len() {
            let mut seg_end = seg_start;
            while seg_end < bytes.len() && !matches!(bytes[seg_end], b'=' | b'?' | b'&' | b':') {
                seg_end += 1;
            }
            if seg_end - seg_start >= 11 {
                let seg = &token[seg_start..seg_end];
                if !is_valid_ghost_token(seg) && matches_provider_prefix(seg.as_bytes()) {
                    return Some((seg_start..seg_end, SecretSignal::ProviderPrefix));
                }
            }
            seg_start = seg_end + 1;
        }
    }
    if bytes.contains(&b'/') {
        let mut seg_start = 0usize;
        while seg_start < bytes.len() {
            let mut seg_end = seg_start;
            while seg_end < bytes.len()
                && !matches!(bytes[seg_end], b'/' | b'=' | b'?' | b'&' | b':')
            {
                seg_end += 1;
            }
            if seg_end - seg_start >= 11 {
                let seg = &token[seg_start..seg_end];
                if !is_valid_ghost_token(seg) && matches_unambiguous_provider_prefix(seg) {
                    return Some((seg_start..seg_end, SecretSignal::ProviderPrefix));
                }
            }
            seg_start = seg_end + 1;
        }
    }
    let classes = flags & (LOWER | UPPER | DIGIT);
    if token.len() >= RANDOM_MIN_LEN && classes.count_ones() >= 2 && looks_random(token) {
        return Some((0..token.len(), SecretSignal::HighEntropy));
    }
    None
}

/// Unambiguous provider prefixes safe to match inside `/`-separated URL paths without false
/// positives on ordinary path slugs such as `/re_architecture` or `/hf_checkpoint`.
fn matches_unambiguous_provider_prefix(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.len() < 11 {
        return false;
    }
    if matches!(&bytes[..2], b"re" | b"hf") {
        return false;
    }
    matches_provider_prefix(bytes)
}

#[derive(Clone, Copy)]
struct ProviderRule {
    min_len: usize,
    check_tail: bool,
}

#[inline(always)]
fn provider_rule(bytes: &[u8]) -> Option<ProviderRule> {
    let rest = bytes.get(2..)?;
    let none = |min_len| {
        Some(ProviderRule {
            min_len,
            check_tail: false,
        })
    };
    match bytes.get(..2)? {
        b"sk" if rest.first() == Some(&b'-') => Some(ProviderRule {
            min_len: 19,
            check_tail: true,
        }),
        b"sk" | b"rk" if rest.starts_with(b"_live_") || rest.starts_with(b"_test_") => none(16),
        b"pk" if rest.starts_with(b"_live_") => none(16),
        b"gh"
            if rest
                .get(..2)
                .is_some_and(|r| matches!(r, [b'p' | b'o' | b's' | b'u', b'_'])) =>
        {
            none(12)
        }
        b"gi" if rest.starts_with(b"thub_pat_") => none(19),
        b"xo"
            if rest
                .get(..3)
                .is_some_and(|r| matches!(r, [b'x', b'b' | b'p' | b'a', b'-'])) =>
        {
            none(13)
        }
        b"re" | b"hf" if rest.starts_with(b"_") => none(11),
        b"AK" | b"AS" if rest.starts_with(b"IA") => none(12),
        b"AI" if rest.starts_with(b"za") => none(12),
        b"gl" if rest.starts_with(b"pat-") => none(14),
        b"np" if rest.starts_with(b"m_") => none(12),
        b"py" if rest.starts_with(b"pi-") => none(13),
        b"sb" if rest.starts_with(b"p_") => none(12),
        b"wh" if rest.starts_with(b"sec_") => none(14),
        b"hy" if rest.starts_with(b"p_lease_") => none(18),
        b"kb" if rest.starts_with(b"n_lease_") => none(18),
        _ => None,
    }
}

#[inline]
fn matches_provider_prefix(bytes: &[u8]) -> bool {
    if bytes.len() < 11 {
        return false;
    }
    let Some(rule) = provider_rule(bytes) else {
        return false;
    };
    if bytes.len() < rule.min_len {
        return false;
    }
    !rule.check_tail
        || bytes[3..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

fn url_has_password(value: &str) -> bool {
    let Some((_, rest)) = value.split_once("://") else {
        return false;
    };
    let authority = rest.find(['/', '?', '#']).map_or(rest, |end| &rest[..end]);
    let Some((userinfo, host)) = authority.rsplit_once('@') else {
        return false;
    };
    if userinfo.is_empty() || host.is_empty() {
        return false;
    }
    match userinfo.split_once(':') {
        Some((_, password)) => !password.is_empty(),
        None => true,
    }
}

/// Ported directly from Hyperion's `looks_random`: UUID- and version-exempt Shannon entropy +
/// character-class transition check.
fn looks_random(value: &str) -> bool {
    let bytes = value.as_bytes();
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || b"_-+/=.".contains(b))
        || is_canonical_uuid(bytes)
        || is_version_like(bytes)
    {
        return false;
    }
    let (switches, alnum) = class_switches(bytes);
    alnum > 0
        && switches * RANDOM_CHARS_PER_SWITCH >= alnum
        && distinct(bytes) >= RANDOM_MIN_DISTINCT
        && shannon_entropy(bytes) >= RANDOM_MIN_BITS_PER_CHAR
}

/// How many different bytes there are, all of them below 0x80.
fn distinct(ascii: &[u8]) -> u32 {
    ascii
        .iter()
        .fold(0u128, |seen, &b| seen | 1 << (b & 0x7F))
        .count_ones()
}

fn shannon_entropy(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for &b in bytes {
        counts[usize::from(b)] += 1;
    }
    let len = bytes.len() as f64;
    counts
        .iter()
        .filter(|&&count| count > 0)
        .map(|&count| {
            let p = count as f64 / len;
            -p * p.log2()
        })
        .sum()
}

fn is_canonical_uuid(bytes: &[u8]) -> bool {
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => *b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

fn is_version_like(bytes: &[u8]) -> bool {
    let rest = bytes
        .strip_prefix(b"v")
        .or_else(|| bytes.strip_prefix(b"V"))
        .unwrap_or(bytes);
    let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
    digits > 0
        && rest.get(digits) == Some(&b'.')
        && rest.get(digits + 1).is_some_and(u8::is_ascii_digit)
}

fn class_switches(bytes: &[u8]) -> (usize, usize) {
    let mut prev = 0;
    let mut switches = 0;
    let mut alnum = 0;
    for &b in bytes {
        let cur = BYTE_CLASS[usize::from(b)] & (UPPER | LOWER | DIGIT);
        if cur != 0 {
            alnum += 1;
            if prev != 0 && prev != cur && !(prev == UPPER && cur == LOWER) {
                switches += 1;
            }
        }
        prev = cur;
    }
    (switches, alnum)
}

// The builders below know the size of the result before they write any of it. Growing would copy
// it, and leave the old copy behind for whoever gets that memory next.

fn percent_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let plain = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
    let len = bytes.iter().map(|&b| if plain(b) { 1 } else { 3 }).sum();
    let mut out = String::with_capacity(len);
    for &b in bytes {
        if plain(b) {
            out.push(char::from(b));
        } else {
            out.push('%');
            out.push(char::from(HEX[usize::from(b >> 4)]));
            out.push(char::from(HEX[usize::from(b & 0x0f)]));
        }
    }
    debug_assert_eq!(out.len(), len);
    out
}

fn json_escape_minimal(s: &str) -> String {
    let escape = |c: char| {
        Some(match c {
            '"' => "\\\"",
            '\\' => "\\\\",
            '/' => "\\/",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            _ => return None,
        })
    };
    let len = s.chars().map(|c| escape(c).map_or(c.len_utf8(), str::len)).sum();
    let mut out = String::with_capacity(len);
    for c in s.chars() {
        match escape(c) {
            Some(escaped) => out.push_str(escaped),
            None => out.push(c),
        }
    }
    debug_assert_eq!(out.len(), len);
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((n >> 18) & 63) as usize]));
        out.push(char::from(TABLE[((n >> 12) & 63) as usize]));
        out.push(if chunk.len() > 1 {
            char::from(TABLE[((n >> 6) & 63) as usize])
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            char::from(TABLE[(n & 63) as usize])
        } else {
            '='
        });
    }
    out
}

/// The key of the markers in the tests that compare with the reference.
#[cfg(test)]
const TEST_KEY: [u8; 32] = [0x5A; 32];

#[cfg(test)]
#[path = "../../tests/secret_reference/mod.rs"]
mod reference;

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 16) % n as u64) as usize
        }
        fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
            from[self.below(from.len())]
        }
    }

    fn test_key() -> MarkerKey {
        MarkerKey {
            key: OnceLock::from(TEST_KEY),
            dir: None,
        }
    }

    /// The same secrets for the scanner under test and for the reference.
    struct Pair {
        new: Vec<KnownSecret>,
        registry: SecretRegistry,
        old: Vec<reference::KnownSecret>,
    }

    impl Pair {
        fn new(raw: &[String]) -> Self {
            let new: Vec<_> = raw
                .iter()
                .map(|s| KnownSecret::new("k", s.as_bytes()))
                .collect();
            Self {
                registry: SecretRegistry::new(new.clone()),
                new,
                old: raw
                    .iter()
                    .map(|s| reference::KnownSecret::new(s.as_bytes()))
                    .collect(),
            }
        }

        /// Compares every way through the scanner with the reference. Returns whether `text`
        /// has a secret.
        fn check(&self, text: &str) -> bool {
            let old = reference::scrub_text_with_known(text, &self.old);
            let expected = !old.findings.is_empty();
            assert_eq!(
                reference::contains_secret_with_known(text, &self.old),
                expected,
                "the reference disagrees with itself on {text:?}"
            );
            assert_eq!(
                contains_secret_with_known(text, &self.new),
                expected,
                "detection differs on {text:?}"
            );
            assert_eq!(
                self.registry.refuses(text),
                expected,
                "reject detection differs on {text:?}"
            );
            assert_eq!(
                self.registry.contains_secret(text),
                expected,
                "detection with a registry differs on {text:?}"
            );
            let new = scrub_text_with_key(text, &self.new, &test_key());
            let same = self.registry.scrub_text_with_key(text, &test_key());
            assert_eq!(same, new, "scrubbing differs on {text:?}");
            assert_eq!(new.text, old.text, "scrubbed text differs on {text:?}");
            let old: Vec<_> = old
                .findings
                .iter()
                .map(|f| (f.signal.tag(), &f.fingerprint))
                .collect();
            let new: Vec<_> = new
                .findings
                .iter()
                .map(|f| (f.signal.tag(), &f.fingerprint))
                .collect();
            assert_eq!(new, old, "findings differ on {text:?}");

            // Without vector instructions, as on other CPUs. The dispatch above has already
            // picked AVX2 where there is any.
            let mut any = Finder::new(text, Want::Any);
            let portable = secret_scan::scan_portable(text.as_bytes(), &mut any);
            let builtin = reference::contains_secret_with_known(text, &[]);
            assert_eq!(portable, builtin, "portable detection differs on {text:?}");
            let [a, b] = [false, true].map(|portable| {
                let mut all = Finder::new(text, Want::All);
                if portable {
                    secret_scan::scan_portable(text.as_bytes(), &mut all);
                } else {
                    secret_scan::scan(text.as_bytes(), &mut all);
                }
                (all.pem, all.assignment, all.token)
            });
            assert_eq!(a, b, "the two scans differ on {text:?}");
            expected
        }
    }

    const TAIL: &str = "aaaaaaaaaaaaaaaaaaaaaaaa";

    /// One of everything the rules catch, including what used to slip through.
    fn secrets() -> Vec<String> {
        let mut out: Vec<String> = VALUE_PREFIXES
            .iter()
            .map(|prefix| format!("{prefix}12345678"))
            .collect();
        let stripe = format!("sk_live_{TAIL}");
        out.extend([
            stripe.clone(),
            "sk-0123456789ab-_cd".into(),
            "AKIA1234\x005678".into(),
            "a1B2c3D4e5F6g7H8i9J0kLmN".into(),
            "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6".into(),
            "Zm9vYmFyMTIzNDU2Nzg5MGFiY2RlZg+/QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo5ODc2NTQzMjEwYQ=="
                .into(),
            "a1B2c3D4e5F6g7H8i9J0kLmN!?.".into(),
            // Exactly 4 bits of entropy per character.
            "a1b2c3d4e5f6g7h8a1b2c3d4e5f6g7h8".into(),
            // Only shaped like a UUID.
            "a1b2c3d4-e5f6-7a8b-9c0d-1e2f3g4h5i6j".into(),
            "://a@b".into(),
            "postgres://admin:pass@host/db".into(),
            "https://token@host?x".into(),
            "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----".into(),
            "x-----BEGIN EC PRIVATE KEY-----\nbody".into(),
            "-----BEGIN X-----BEGIN PRIVATE KEY-----\nQUJDRA==\n-----END PRIVATE KEY-----".into(),
            "-------BEGIN RSA PRIVATE KEY-----".into(),
            "\nTOKEN=supersecretvalue".into(),
            "\nexport API_KEY='quiet value'".into(),
            "\nexport\tDB_PASSWORD=supersecretvalue".into(),
            "\n  \u{a0}DB_TOKEN \u{3000}\x0b = quiet\r\n".into(),
            "\nMY_DSN   =x".into(),
            "\nMY_TOKEN\u{a0}=x".into(),
            "\nMY_DSN\u{3000}=x".into(),
            format!("STRIPE={stripe}"),
            format!("?key={stripe}"),
            format!("https://api.example.com/v1?key={stripe}&ok=1"),
            concat!(
                "https://api.example.com/v1?",
                "AK",
                "IA",
                "IOSFODNN7EXAMPLE"
            )
            .into(),
            format!("Authorization:{stripe}"),
            format!("https://api.example.com/v1/tokens/{stripe}"),
            format!("/v1/tokens/{stripe}"),
            format!("HYP_GHOST_x={stripe}"),
            "HYP_GHOST_https://user:pass@db.internal/app".into(),
        ]);
        out
    }

    #[test]
    fn every_secret_is_found_at_every_offset() {
        let none = Pair::new(&[]);
        let filler = "a snake_case-word: see https://x.io/a?b=c, π {\"k_e\": 1} "
            .chars()
            .cycle();
        let mut found = 0;
        let mut cases = 0;
        for secret in secrets() {
            for before in ["", " ", "\n", "(", "=", "/", "x", "`", "é", "["] {
                for offset in 0..=132 {
                    // Not just any number of bytes: `filler` has some two-byte characters.
                    let mut text = String::new();
                    for c in filler.clone() {
                        if text.len() + c.len_utf8() > offset {
                            break;
                        }
                        text.push(c);
                    }
                    text.push_str(&" ".repeat(offset - text.len()));
                    text.push_str(before);
                    text.push_str(&secret);
                    // Once at the very end of the input, once with more after it.
                    for after in ["", " and_more: text=1, to scan-over after it"] {
                        found += usize::from(none.check(&format!("{text}{after}")));
                        cases += 1;
                    }
                }
            }
        }
        // With an `x` or `=` before them, or text after a PEM header, not all of them count.
        assert!(found * 10 > cases * 6, "{found} of {cases}");
    }

    #[test]
    fn every_form_of_a_known_secret_is_found_at_every_offset() {
        // The shortest secret decides how densely texts are sampled.
        for shortest in ["zebra-q/\"42x", "zebra-q", "zebra/"] {
            let raw = [shortest, "abcd/0123 wxyz", "é🔑 and 東京"].map(String::from);
            let pair = Pair::new(&raw);
            for raw in &raw {
                let mut forms = vec![
                    raw.clone(),
                    percent_encode(raw.as_bytes()),
                    json_escape_minimal(raw),
                    base64_encode(raw.as_bytes()),
                ];
                if raw.len() >= 12 {
                    let (start, end) = masked_ends(raw);
                    forms.extend(MASKS.map(|mask| format!("{start}{mask}{end}")));
                }
                for form in forms {
                    for offset in 0..=140 {
                        for after in [0, 1, 2, 3, 5, 7, 30, 64, 65, 66, 100] {
                            let text = format!("{}{form}{}", ".".repeat(offset), "*".repeat(after));
                            assert!(pair.check(&text), "{text:?}");
                        }
                    }
                }
            }
        }
    }

    /// Pieces that rules are made of or just miss, to be strung together at random.
    const PIECES: &[&str] = &[
        "sk_",
        "sk-",
        "live_",
        "test_",
        "rk_",
        "pk_",
        "gh",
        "p_",
        "o_",
        "u_",
        "github_",
        "pat_",
        "xox",
        "b-",
        "a-",
        "re_",
        "hf_",
        "AKIA",
        "ASIA",
        "AIza",
        "AK",
        "IA",
        "A",
        "za",
        "glpat-",
        "npm_",
        "pypi-",
        "sbp_",
        "whsec_",
        "hyp_lease_",
        "kbn_lease_",
        "HYP_GHOST_",
        "12345678",
        "aaaaaaaa",
        "0123456789ab",
        "a1B2c3D4e5F6",
        "g7H8i9J0kLmN",
        "Zz9",
        "abcdefghijklmnop",
        "://",
        ":",
        "//",
        "/",
        "@",
        "@b",
        "user:pass@",
        "https://",
        "host",
        "?",
        "&",
        "=",
        "==",
        " = ",
        "key=",
        "_",
        "-",
        "--",
        "-----",
        "-----BEGIN ",
        "-----BEGIN",
        "BEGIN ",
        "PRIVATE KEY",
        "RSA PRIVATE",
        "CERTIFICATE",
        "-----END ",
        "PRIVATE KEY-----",
        "\n",
        "\r\n",
        "\t",
        " ",
        "  ",
        "\x0b",
        "\0",
        "\u{a0}",
        "\u{3000}",
        "é",
        "π",
        "東京",
        "🔑",
        "export",
        "export ",
        "export\t",
        "TOKEN",
        "PASSWORD",
        "DB_",
        "_KEY",
        "API_KEY",
        "SECRET=",
        "DSN",
        "_CLIENT_ID",
        "AUTH = ",
        "$HOME",
        "true",
        "changeme",
        "your_",
        "[REDACTED:kbn:",
        "]",
        "[",
        "{",
        "}",
        "\"",
        "'",
        "`",
        "(",
        ")",
        ",",
        ";",
        "<",
        ">",
        ".",
        "!",
        "?!.",
        "+",
        "|",
        "\\",
        "~",
        "\x7f",
        "%",
        "#",
        "550e8400-e29b-41d4-a716-446655440000",
        "v1.27.3-gke.100+build.4f9c2e1",
        "word",
        "the",
        "snake_case_name",
        "store_",
        "task_id",
        "inte",
        "internal:",
        "...",
        "****",
        "***",
        "••••",
        "•",
        "DB_PASSWORD=",
        "hunter22",
        "\"",
        "'",
    ];

    fn random_text(rng: &mut Rng, known: &[String]) -> String {
        let mut text = String::new();
        // Mostly short, so that much happens around the ends and the block boundaries.
        let len = [16, 40, 70, 140, 300][rng.below(5)];
        let len = rng.below(len);
        let kind = rng.below(4);
        while text.len() < len {
            match (kind, rng.below(24)) {
                (_, 0) if !known.is_empty() => {
                    let raw = known[rng.below(known.len())].as_str();
                    let (start, end) = masked_ends(raw);
                    match rng.below(7) {
                        0 | 1 => text.push_str(raw),
                        2 => text.push_str(&percent_encode(raw.as_bytes())),
                        3 => text.push_str(&json_escape_minimal(raw)),
                        4 => text.push_str(&base64_encode(raw.as_bytes())),
                        5 => text.push_str(&format!("{start}{}{end}", rng.pick(&MASKS))),
                        // All but the last character.
                        _ => text.extend(raw.chars().take(raw.chars().count() - 1)),
                    }
                }
                // Filler to move things along by a few bytes.
                (0 | 1, 1..=11) => (0..rng.below(12)).for_each(|_| text.push('a')),
                (0, 12..=16) => text.push(' '),
                // Any character at all.
                (2, 1..=11) => text.push(char::from(rng.below(128) as u8)),
                (3, 1..=3) => text.push(char::from_u32(rng.below(0x3100) as u32).unwrap()),
                _ => text.push_str(rng.pick(PIECES)),
            }
        }
        text
    }

    #[test]
    fn random_texts_match_the_reference() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        let mut token = |len: usize| -> String {
            (0..len)
                .map(|_| char::from(alphabet[rng.below(62)]))
                .collect()
        };
        let many = (0..83)
            .map(|i| match i % 3 {
                0 => format!("internal:{}", token(12)),
                1 => token(32),
                _ => format!("pass-word_{}\"/{}", token(2), token(3)),
            })
            .collect();
        // Some that turn up in the markers that replace others, repeat, or overlap each other.
        let odd = [
            "REDACTED",
            "known:",
            "aaaaaa",
            "aaaaaaaaaaaaa",
            "word word word",
            "sk_live_12345678",
            "snake_case_name",
            "TOKEN=true",
            "東京東京東京",
            "é🔑é🔑éé",
            "short",
            "\0\0\0\0\0\0",
            "...***",
        ]
        .map(String::from)
        .to_vec();
        let sets = [vec![], odd, many].map(|raw| (Pair::new(&raw), raw));
        let cases = if cfg!(debug_assertions) {
            30_000
        } else {
            400_000
        };
        let mut found = 0;
        for case in 0..cases {
            let (pair, raw) = &sets[case % 3];
            found += usize::from(pair.check(&random_text(&mut rng, raw)));
        }
        // Texts of both kinds, or this shows little.
        assert!(
            found * 5 > cases && found * 5 < cases * 4,
            "{found} of {cases}"
        );
    }

    #[test]
    fn a_changed_list_of_secrets_is_noticed() {
        let mut known: Vec<_> = (0..4)
            .map(|i| KnownSecret::new("k", format!("registered-{i}")))
            .collect();
        let has = |i: usize, known: &[KnownSecret]| {
            let text = format!("see registered-{i} here");
            let found = contains_secret_with_known(&text, known);
            assert_eq!(scrub_text_with_known(&text, known).had_secrets(), found);
            found
        };
        assert!((0..4).all(|i| has(i, &known)) && !has(4, &known));
        // The same first and last secret, but not the same in between.
        known[1] = KnownSecret::new("k", "registered-7");
        assert!(has(7, &known) && has(2, &known) && !has(1, &known));
        known.push(KnownSecret::new("k", "registered-8"));
        assert!(has(8, &known) && has(7, &known) && !has(1, &known));
        known.swap(0, 4);
        assert!([8, 7, 2, 3, 0].iter().all(|&i| has(i, &known)));
        assert!(has(0, &known[2..]) && !has(8, &known[2..]) && !has(0, &[]));
        let clone = known.clone();
        drop(known);
        assert!([8, 7, 2, 3, 0].iter().all(|&i| has(i, &clone)) && !has(1, &clone));
    }

    #[test]
    fn a_list_goes_with_any_of_its_secrets() {
        let secret = |i: usize| KnownSecret::new("k", format!("registered-{i:02}"));
        let has = |i: usize, known: &[KnownSecret]| {
            contains_secret_with_known(&format!("see registered-{i:02} here"), known)
        };
        // How many lists there are with a secret, and how many of those are kept.
        let lists = |known: &[KnownSecret], i: usize| known[i].body.entries();
        let mut known = Vec::new();
        for i in 0..20 {
            known.push(secret(i));
            assert!(has(i, &known) && has(0, &known) && !has(i + 1, &known));
            assert_eq!(lists(&known, 0).1, (i + 1).min(16), "with {} secrets", i + 1);
        }
        for at in [7, 18, 0] {
            // They are gone with the secret, not only with the next scan. All lists start with the
            // first secret, so those with one after `at` had that one too.
            known.remove(at);
            assert!((at..known.len()).all(|i| lists(&known, i) == (0, 0)), "without secret {at}");
            assert!(has(3, &known));
        }
        // Lists that share a secret are both kept.
        assert!(has(3, &known[1..]) && has(3, &known) && lists(&known, 5) == (2, 2));
        // A clone starts without one, and does not end that of the original.
        let clone = known.clone();
        assert!(lists(&clone, 0) == (0, 0) && has(3, &clone));
        drop(clone);
        assert!(lists(&known, 0).0 >= 1);
    }

    #[test]
    fn slices_can_be_scanned_from_many_threads() {
        let known: Vec<_> =
            (0..40).map(|i| KnownSecret::new("k", format!("registered-{i:02}"))).collect();
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let known = &known;
                scope.spawn(move || {
                    for i in 0..300 {
                        // Overlapping lists.
                        let known = &known[(thread + i) % 5..];
                        let has = |n| contains_secret_with_known(&format!("registered-{n}"), known);
                        assert!(has(17) && has(39) && !has(40));
                    }
                });
            }
        });
    }

    #[test]
    fn equal_forms_are_looked_up_once_and_redacted_in_order() {
        let raw = ["abcdefghijkl", "q\"uote/d-value", "abcdefghijkl", "abcd...ijkl", "short"];
        let known: Vec<_> = raw.iter().map(|raw| KnownSecret::new("k", *raw)).collect();
        let list = KnownList::new(&known);
        let mut texts: Vec<_> =
            known.iter().flat_map(|s| s.body.needles.iter().map(|n| n.0.as_str())).collect();
        assert_eq!(list.places.len(), texts.len());
        texts.sort_unstable();
        texts.dedup();
        // `abcd...ijkl` is there twice: as a masked form, and as a secret of its own.
        assert_eq!(list.starts.len() - 1, texts.len() + 1);
        for n in 0..list.starts.len() - 1 {
            let places = list.places(n);
            assert!(places.is_sorted());
            let text = |&(i, j): &Place| &known[i as usize].body.needles[j as usize].0;
            assert!(places.iter().all(|place| text(place) == text(&places[0])));
        }
        // Raw, percent-encoded and JSON-escaped, of both secrets.
        let at = (0..texts.len()).find(|&n| list.places(n)[0] == (0, 0)).unwrap();
        assert_eq!(list.places(at), [(0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (2, 2)]);
        let raw = raw.map(String::from);
        let pair = Pair::new(&raw);
        for text in &texts {
            assert!(pair.check(text) && pair.check(&format!("{text}{text} abcdefghijkl")));
        }
    }

    #[test]
    fn an_empty_registry_only_knows_the_built_in_rules() {
        for registry in [
            SecretRegistry::default(),
            SecretRegistry::new(vec![KnownSecret::new("k", "short")]),
        ] {
            assert!(registry.list.is_none());
            assert!(!registry.contains_secret("short") && registry.refuses("ghp_12345678"));
            assert!(matches!(registry.scrub("short", &PROCESS_KEY).0, Cow::Borrowed("short")));
        }
        let registry = SecretRegistry::new(vec![KnownSecret::new("name", "registered-1")]);
        assert_eq!(registry.secrets()[0].name(), "name");
        assert_eq!(format!("{registry:?}"), "SecretRegistry(1 secrets)");
        assert!(registry.scrub_text("a registered-1").text.starts_with("a [REDACTED:kbn:known:"));
    }

    const VALUE_PREFIXES: &[&str] = &[
        "sk_live_",
        "sk_test_",
        "rk_live_",
        "rk_test_",
        "pk_live_",
        "ghp_",
        "gho_",
        "ghs_",
        "ghu_",
        "github_pat_",
        "xoxb-",
        "xoxp-",
        "xoxa-",
        "re_",
        "AKIA",
        "ASIA",
        "AIza",
        "glpat-",
        "npm_",
        "pypi-",
        "hf_",
        "sbp_",
        "whsec_",
        "hyp_lease_",
        "kbn_lease_",
    ];

    #[test]
    fn provider_dispatch_preserves_lengths_and_token_boundaries() {
        for prefix in VALUE_PREFIXES {
            let token = format!("{prefix}12345678");
            let input = format!("π ('{token}?!') 東京");
            let result = scrub_text(&input);
            assert_eq!(result.findings.len(), 1, "{prefix}");
            assert_eq!(result.findings[0].signal, SecretSignal::ProviderPrefix);
            assert!(result.text.ends_with("?!') 東京"));
            assert!(contains_secret_with_known(&input, &[]));
            for benign in [format!("{prefix}1234567."), format!("x{token}")] {
                assert!(!contains_secret_with_known(&benign, &[]), "{benign}");
                assert_eq!(scrub_text(&benign).text, benign);
            }
        }
        assert!(contains_secret_with_known("sk-0123456789ab-_cd", &[]));
        assert!(!contains_secret_with_known("sk-0123456789ab-_c", &[]));
        assert!(!contains_secret_with_known("sk-0123456789ab+/cd", &[]));
    }

    #[test]
    fn detection_matches_rewrites_and_exemptions() {
        for (input, signal) in [
            ("://a@b", SecretSignal::UrlCredentials),
            (
                "x-----BEGIN EC PRIVATE KEY-----\nbody",
                SecretSignal::PemPrivateKey,
            ),
            (
                "  export   DB_TOKEN = 'quiet value'\r\n",
                SecretSignal::EnvKeyName,
            ),
            ("a1B2c3D4e5F6g7H8i9J0kLmN", SecretSignal::HighEntropy),
        ] {
            assert!(contains_secret_with_known(input, &[]), "{input}");
            assert_eq!(scrub_text(input).findings[0].signal, signal);
        }
        for input in [
            "postgres://user:@host/db",
            "https://host/abc@site",
            "-----BEGIN CERTIFICATE-----\nbody\n-----END CERTIFICATE-----",
            "TOKEN=YoUr_VALUE\nPASSWORD=ChangeMe\nAPI_KEY=$HOME\nSECRET=HYP_GHOST_demo",
            "TEAM_KEY_CLIENT_ID=example-client",
            "550e8400-e29b-41d4-a716-446655440000",
            "v1.2-a1B2c3D4e5F6g7H8i9J0kLmN",
            "a1B2c3D4e5F6g7H8i9J0kLm",
            "abcdefghijklmnopqrstuvwxyz",
            "HYP_GHOST_a1B2c3D4e5F6g7H8i9J0kLmN",
        ] {
            assert!(!contains_secret_with_known(input, &[]), "{input}");
            assert!(!scrub_text(input).had_secrets(), "{input}");
        }
    }

    #[test]
    fn every_known_form_uses_the_raw_fingerprint() {
        let raw = "(abc/x=\"a b\"\nxyz)";
        let known = [KnownSecret::new("demo", raw.as_bytes())];
        let fp = PROCESS_KEY.fingerprint(raw.as_bytes());
        for form in [
            raw.to_owned(),
            percent_encode(raw.as_bytes()),
            json_escape_minimal(raw),
            base64_encode(raw.as_bytes()),
            "(abc...xyz)".into(),
            "(abc****xyz)".into(),
            "(abc***xyz)".into(),
            "(abc••••xyz)".into(),
        ] {
            assert!(contains_secret_with_known(&form, &known));
            let out = scrub_text_with_known(&form, &known);
            assert_eq!(out.text, format!("[REDACTED:kbn:known:{fp}]"));
            assert_eq!(out.findings.len(), 1);
        }
        let unicode = "abc🗝private🔐xyz";
        let known = [KnownSecret::new("unicode", unicode.as_bytes())];
        assert!(contains_secret_with_known(unicode, &known));
        assert!(scrub_text_with_known(unicode, &known).had_secrets());
        let ignored = [
            KnownSecret::new("short", b"short"),
            KnownSecret::new("binary", [0xff; 12]),
        ];
        assert!(!contains_secret_with_known("short", &ignored));
    }

    #[test]
    fn earlier_replacements_preserve_finding_order_and_subsequent_token_boundaries() {
        let input = "TOKEN=private\n-----BEGIN PRIVATE KEY-----\nvalue\n-----END PRIVATE KEY-----\nregisteredAKIA12345678, hf_12345678.";
        let out = scrub_text_with_known(input, &[KnownSecret::new("demo", b"registered")]);
        let signals: Vec<_> = out.findings.iter().map(|f| f.signal).collect();
        assert_eq!(
            signals,
            [
                SecretSignal::KnownSecret,
                SecretSignal::PemPrivateKey,
                SecretSignal::EnvKeyName,
                SecretSignal::ProviderPrefix,
                SecretSignal::ProviderPrefix
            ]
        );
        assert!(out.text.ends_with("]."));
    }

    #[test]
    #[ignore = "manual latency check, run optimized with --ignored --nocapture"]
    fn scrub_latency() {
        use std::{hint::black_box, time::Instant};

        // Same registered-secret count and shape as kiban-chaos.
        let known: Vec<_> = (0..83)
            .map(|i| KnownSecret::new("demo", format!("internal:{i:012}")))
            .collect();
        let benign = "Remember to deploy using the staging database and locale sk-SK on port 5432.";
        let secret = "Diagnostic 42\ninternal:000000000042\n";
        for (label, text) in [("benign", benign), ("secret", secret)] {
            let start = Instant::now();
            for _ in 0..10_000 {
                black_box(scrub_text_with_known(black_box(text), black_box(&known)));
            }
            eprintln!(
                "{label} scrub: {:.3} us/op",
                start.elapsed().as_secs_f64() * 100.
            );
            let start = Instant::now();
            for _ in 0..10_000 {
                black_box(contains_secret_with_known(
                    black_box(text),
                    black_box(&known),
                ));
            }
            eprintln!(
                "{label} detect: {:.3} us/op",
                start.elapsed().as_secs_f64() * 100.
            );
        }
    }

    #[test]
    fn redacts_provider_keys_and_keeps_benign_prose() {
        let secret = concat!("sk_", "live_", "51NxYzAbCdEfGhIjKlMnOpQrStUvWxYz");
        let input = format!("Remember to deploy using {secret} and locale sk-SK on port 5432.");
        let res = scrub_text(&input);
        assert!(res.had_secrets());
        assert!(!res.text.contains(secret));
        assert!(res.text.contains("sk-SK"));
        assert!(res.text.contains("port 5432"));
        assert_eq!(res.findings[0].signal, SecretSignal::ProviderPrefix);
    }

    #[test]
    fn redacts_postgres_dsn_and_env_lines_but_preserves_client_id_and_uuid() {
        let input = concat!(
            "DATABASE_URL=postgres://admin:supersecret99@db.prod.internal:5432/app\n",
            "GOOGLE_CLIENT_ID=1234567890-abcdefg.apps.googleusercontent.com\n",
            "STRIPE_SECRET_KEY=my_custom_internal_value\n",
            "Request id 550e8400-e29b-41d4-a716-446655440000 on v1.27.3-gke.100+build.4f9c2e1\n",
        );
        let res = scrub_text(input);
        assert!(!res.text.contains("supersecret99"));
        assert!(!res.text.contains("my_custom_internal_value"));
        assert!(
            res.text
                .contains("1234567890-abcdefg.apps.googleusercontent.com")
        );
        assert!(res.text.contains("550e8400-e29b-41d4-a716-446655440000"));
        assert!(res.text.contains("v1.27.3-gke.100+build.4f9c2e1"));
    }

    #[test]
    fn redacts_pem_private_key_blocks() {
        let input = "key:\n-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END OPENSSH PRIVATE KEY-----\ndone";
        let res = scrub_text(input);
        assert!(res.had_secrets());
        assert!(!res.text.contains("b3BlbnNzaC1rZXktdjEAAAAA"));
        assert!(res.text.contains("done"));
        assert_eq!(res.findings[0].signal, SecretSignal::PemPrivateKey);
    }

    #[test]
    fn scrubs_known_secrets_across_raw_base64_percent_and_masked_forms() {
        let raw = "my-secret/token+42=xyz";
        let known = [KnownSecret::new("demo", raw.as_bytes())];
        let b64 = base64_encode(raw.as_bytes());
        let pct = percent_encode(raw.as_bytes());
        let masked = "my-s...=xyz";
        let input = format!("raw={raw} b64={b64} pct={pct} masked={masked}");
        let res = scrub_text_with_known(&input, &known);
        assert!(!res.text.contains(raw));
        assert!(!res.text.contains(&b64));
        assert!(!res.text.contains(&pct));
        assert!(!res.text.contains(masked));
        assert_eq!(res.findings.len(), 4);
    }

    #[test]
    fn catches_overlapping_pem_headers_subtoken_prefixes_and_tab_export() {
        // 1. Overlapping PEM header bypass: non-private header sharing closing dashes with private header.
        let pem = "-----BEGIN X-----BEGIN PRIVATE KEY-----\nQUJDREVGR0hJSktMTU5PUA==\n-----END PRIVATE KEY-----";
        assert!(contains_secret_with_known(pem, &[]));
        let pem_res = scrub_text(pem);
        assert!(pem_res.had_secrets());
        assert!(!pem_res.text.contains("QUJDREVGR0hJSktMTU5PUA=="));
        assert!(pem_res.text.contains("[REDACTED:kbn:pem:"));

        // 2. Non-secret env key prefixing a provider key (zero entropy class switches).
        let stripe = concat!("sk_", "live_", "aaaaaaaaaaaaaaaaaaaaaaaa");
        let assign = format!("STRIPE={stripe}");
        assert!(contains_secret_with_known(&assign, &[]));
        let assign_res = scrub_text(&assign);
        assert!(assign_res.had_secrets());
        assert!(!assign_res.text.contains(stripe));
        assert!(assign_res.text.starts_with("STRIPE=[REDACTED:kbn:prefix:"));

        // 3. Query string with multiple provider keys separated by `?`, `=`, `&`.
        let ghp = concat!("gh", "p_", "bbbbbbbbbbbbbbbbbbbbbbbb");
        let query = format!("https://api.example.com/v1?key={stripe}&backup={ghp}&ok=1");
        assert!(contains_secret_with_known(&query, &[]));
        let query_res = scrub_text(&query);
        assert!(query_res.had_secrets());
        assert!(!query_res.text.contains(stripe));
        assert!(!query_res.text.contains(ghp));
        assert!(query_res.text.ends_with("&ok=1"));

        // 4. Unpunctuated AWS key after `?`.
        let aws = concat!("AK", "IA", "IOSFODNN7EXAMPLE");
        let aws_query = format!("https://api.example.com/v1?{aws}");
        assert!(contains_secret_with_known(&aws_query, &[]));
        let aws_res = scrub_text(&aws_query);
        assert!(!aws_res.text.contains(aws));

        // 5. Tab-separated export env assignment.
        let tab_env = "export\tDB_PASSWORD=supersecretvalue";
        assert!(contains_secret_with_known(tab_env, &[]));
        let tab_res = scrub_text(tab_env);
        assert!(tab_res.had_secrets());
        assert!(!tab_res.text.contains("supersecretvalue"));
        assert!(
            tab_res
                .text
                .starts_with("export\tDB_PASSWORD=[REDACTED:kbn:env:")
        );

        // 6. Colon-delimited and URL-path provider keys.
        let colon_auth = format!("Authorization:{stripe}");
        assert!(contains_secret_with_known(&colon_auth, &[]));
        let colon_res = scrub_text(&colon_auth);
        assert!(!colon_res.text.contains(stripe));
        assert!(
            colon_res
                .text
                .starts_with("Authorization:[REDACTED:kbn:prefix:")
        );

        let url_path = format!("https://api.example.com/v1/tokens/{stripe}");
        assert!(contains_secret_with_known(&url_path, &[]));
        assert!(!scrub_text(&url_path).text.contains(stripe));
        assert!(!contains_secret_with_known(
            "https://docs.example.com/re_architecture_notes",
            &[]
        ));

        // 7. Arbitrary HYP_GHOST_ prefix cannot smuggle URL credentials or provider keys.
        let ghost_url = "HYP_GHOST_https://user:pass@db.internal/app";
        assert!(contains_secret_with_known(ghost_url, &[]));
        assert!(!scrub_text(ghost_url).text.contains("user:pass"));

        let ghost_key = format!("HYP_GHOST_x={stripe}");
        assert!(contains_secret_with_known(&ghost_key, &[]));
        assert!(!scrub_text(&ghost_key).text.contains(stripe));

        // Legitimate ghost placeholders remain exempted.
        assert!(!contains_secret_with_known(
            "HYP_GHOST_a1b2c3d4e5f6g7h8i9j0",
            &[]
        ));
    }

    fn random_token(rng: &mut Rng, alphabet: &[u8], len: usize) -> String {
        (0..len)
            .map(|_| char::from(alphabet[rng.below(alphabet.len())]))
            .collect()
    }

    fn known_raw(count: usize, seed: u64) -> Vec<String> {
        let mut rng = Rng(seed);
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        (0..count)
            .map(|i| match i % 5 {
                0 => format!("internal:{}", random_token(&mut rng, alphabet, 12)),
                1 => random_token(&mut rng, alphabet, 32),
                2 => format!(
                    "pass-word_{}\"/{}",
                    random_token(&mut rng, alphabet, 2),
                    random_token(&mut rng, alphabet, 3)
                ),
                3 => random_token(&mut rng, alphabet, 8),
                _ => format!("{}-{}-{i}", "demo", random_token(&mut rng, alphabet, 6)),
            })
            .collect()
    }

    fn mixed_text(rng: &mut Rng, known: &[String]) -> String {
        let mut text = String::new();
        match rng.below(8) {
            0 => text.push_str(
                "HYP_GHOST_a1b2c3d4e5f6g7h8i9j0 harmless_token sk-SK postgres://user:@host/x ",
            ),
            1 => {
                text.push_str("v1.27.3-gke.100+build.4f9c2e1 550e8400-e29b-41d4-a716-446655440000 ")
            }
            2 => {
                text.push_str(&random_text(rng, known));
                text.push(' ');
            }
            _ => {}
        }
        text.push_str(&random_text(rng, known));
        if rng.below(4) == 0 {
            text.push(' ');
            text.push_str(&random_text(rng, known));
        }
        text
    }

    fn yes_no_sets() -> Vec<(Pair, Vec<String>)> {
        [known_raw(0, 1), known_raw(83, 2), known_raw(500, 3)]
            .into_iter()
            .map(|raw| {
                let pair = Pair::new(&raw);
                (pair, raw)
            })
            .collect()
    }

    #[test]
    fn reject_yes_no_matches_full_scan_on_fixed_cases() {
        let sets = yes_no_sets();
        let harmless = [
            "",
            "short",
            "HYP_GHOST_a1b2c3d4e5f6g7h8i9j0",
            "v1.27.3-gke.100+build.4f9c2e1",
            "550e8400-e29b-41d4-a716-446655440000",
            "https://docs.example.com/re_architecture_notes",
            "postgres://user:@host/db",
            "TOKEN=changeme",
            "é東京🔑 harmless_token",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        ];
        for (pair, raw) in &sets {
            for text in harmless {
                assert!(!pair.check(text), "harmless {text:?}");
            }
            for secret in secrets() {
                pair.check(&secret);
                pair.check(&format!("harmless_token sk-SK 12345 {secret} tail"));
            }
            for len in 0..=80 {
                let short: String = "aB3_- .:/é".chars().cycle().take(len).collect();
                pair.check(&short);
            }
            for offset in 0..=130 {
                let filler = "a".repeat(offset);
                let builtin = format!("{filler}sk_live_12345678");
                pair.check(&builtin);
                if let Some(known) = raw.first() {
                    pair.check(&format!("{filler}{known}"));
                }
            }
        }
        let mut rng = Rng(0x5EED_0FDE);
        for case in 0..6_000 {
            let (pair, raw) = &sets[case % sets.len()];
            let text = mixed_text(&mut rng, raw);
            pair.check(&text);
        }
    }

    #[test]
    #[ignore = "manual one-million-case differential run"]
    fn reject_yes_no_matches_full_scan_million_cases() {
        let sets = yes_no_sets();
        let mut rng = Rng(0xC0DE_1234_5678_9ABC);
        for case in 0..1_000_000u32 {
            let (pair, raw) = &sets[case as usize % sets.len()];
            let text = mixed_text(&mut rng, raw);
            let old = reference::scrub_text_with_known(&text, &pair.old);
            let expected = !old.findings.is_empty();
            assert_eq!(
                reference::contains_secret_with_known(&text, &pair.old),
                expected,
                "reference differs on {text:?}"
            );
            assert_eq!(
                scrub_text_with_known(&text, &pair.new).had_secrets(),
                expected,
                "full scrub differs on {text:?}"
            );
            assert_eq!(
                contains_secret_with_known(&text, &pair.new),
                expected,
                "full detect differs on {text:?}"
            );
            assert_eq!(
                pair.registry.refuses(&text),
                expected,
                "reject differs on {text:?}"
            );
        }
    }

    /// A provider prefix whose token ends before the shortest real key does is not a secret, however
    /// long the text goes on after it.
    #[test]
    fn reject_ignores_provider_prefixes_cut_short_by_a_delimiter() {
        let pair = Pair::new(&[]);
        for prefix in [
            "sk-",
            "sk_live_",
            "sk_test_",
            "rk_live_",
            "pk_live_",
            "ghp_",
            "gho_",
            "ghs_",
            "ghu_",
            "github_pat_",
            "xoxb-",
            "xoxp-",
            "xoxa-",
            "re_",
            "hf_",
            "AKIA",
            "ASIA",
            "AIza",
            "glpat-",
            "npm_",
            "pypi-",
            "sbp_",
            "whsec_",
            "hyp_lease_",
            "kbn_lease_",
        ] {
            for tail in 0..24 {
                for delimiter in [" ", ",", "\n", "\"", ")", ".", "é"] {
                    let tail = "run".repeat(8)[..tail].to_owned();
                    pair.check(&format!(
                        "the {prefix}{tail}{delimiter}of all the tests today"
                    ));
                }
            }
        }
    }

    #[test]
    fn finds_credentials_in_the_middle_of_a_line() {
        for (text, left) in [
            ("Local setup uses DB_PASSWORD=supersecretvalue", "Local setup uses DB_PASSWORD="),
            ("Log in with DB_PASSWORD=Summer2026! please", "Log in with DB_PASSWORD= please"),
            ("(DB_PASSWORD=hunter22).", "(DB_PASSWORD=)."),
            ("set `API_KEY=abcdefgh`, then run", "set `API_KEY=`, then run"),
            ("docker run -e PGPASSWORD=swordfish db", "docker run -e PGPASSWORD= db"),
            ("- NPM_TOKEN=plainwords", "- NPM_TOKEN="),
            ("the DB_PASSWORD = hunter22 one", "the DB_PASSWORD =  one"),
            ("const A = 1;\nthe DB_PASSWORD = hunter22 one", "const A = 1;\nthe DB_PASSWORD =  one"),
            ("  const DB_PASSWORD = 'hunter22';", "  const DB_PASSWORD = '';"),
            ("use DB_PASSWORD='two words' here", "use DB_PASSWORD='' here"),
            ("use DB_PASSWORD=\"not closed", "use DB_PASSWORD=\""),
            (r#"{"cmd":"DB_PASSWORD=ab'cd12","port":1}"#, r#"{"cmd":"DB_PASSWORD=","port":1}"#),
            ("cmake -DDB_PASSWORD=hunter22", "cmake -DDB_PASSWORD="),
            ("FOO=bar DB_PASSWORD=one12345 AUTH_TOKEN=two12345", "FOO=bar DB_PASSWORD= AUTH_TOKEN="),
            ("API_KEY=$HOME DB_PASSWORD=hunter22", "API_KEY=$HOME DB_PASSWORD="),
            ("rails has SECRET_KEY_BASE=a1b2c3d4e5f6 in it", "rails has SECRET_KEY_BASE= in it"),
            ("post to SLACK_WEBHOOK=https://hooks.example.com/services/T0/B1", "post to SLACK_WEBHOOK="),
            ("東京DB_PASSWORD=秘密の言葉 end", "東京DB_PASSWORD= end"),
        ] {
            assert!(contains_secret_with_known(text, &[]), "{text}");
            assert!(SecretRegistry::default().refuses(text), "{text}");
            let out = scrub_text(text);
            let mut rest = out.text.clone();
            for finding in &out.findings {
                assert_eq!(finding.signal, SecretSignal::EnvKeyName, "{text}");
                rest = rest.replacen(&format!("[REDACTED:kbn:env:{}]", finding.fingerprint), "", 1);
            }
            assert_eq!(rest, left);
            assert!(!scrub_text(&out.text).had_secrets(), "{text} is not done after one pass");
        }
        // Longer than what is looked at to classify it, and still replaced as a whole.
        let long = format!("uses DB_PASSWORD={} here", "ä1".repeat(INLINE_WINDOW));
        let out = scrub_text(&long);
        assert!(out.text.ends_with("] here") && !out.text.contains('ä'));
    }

    #[test]
    fn leaves_prose_and_code_with_equals_signs_alone() {
        for text in [
            // Names that only sound like credentials.
            "Run it with MAX_TOKENS=4096 and N_TOKENS=128k.",
            "the table has SORT_KEY=created_at and PARTITION_KEY=tenant_id",
            "with CACHE_KEY=user:1234:profile it hits",
            "env TOKEN_TTL=3600 PASSWORD_MIN_LENGTH=12 SECRET_ROTATION_DAYS=30 ./run",
            "see PASSWORD_RESET_URL=https://example.com/reset",
            "call it with REQUIRE_AUTH=disabled or HTTP_AUTH=basic",
            "the first run sets FIRST_PASS=done",
            "the site has PUBLIC_KEY=pk-of-the-site",
            // Placeholders.
            "Export API_KEY=<your key> first, or API_KEY=your-key-here.",
            "set DB_PASSWORD=**** and API_TOKEN=xxxxxxxx, then DB_PASSWORD=...",
            "write PASSWORD=changeme, SECRET=value or TOKEN=token",
            "helm template with API_KEY={{ .Values.key }} or API_KEY=%API_KEY%",
            "it reads AUTH_TOKEN=$TOKEN and AUTH_TOKEN=\"$(pass show x)\"",
            "the GOOGLE_CLIENT_ID=1234567890-abc one is public",
            "keep [note: DB_PASSWORD=[REDACTED:kbn:env:01234567]]",
            // Code.
            "if TOKEN == expected { return SECRET => 1 }",
            "    let API_KEY = load_key();",
            "  const API_KEY = process.env.API_KEY;",
            "  const TOKEN = tokenFromHeader;",
            "connect(API_KEY=api_key, DB_PASSWORD=self.db_password, TOKEN=request.token)",
            "client = Client(API_KEY=os.environ[\"API_KEY\"], TOKEN=os.getenv('TOKEN'))",
            "enum Kind { WORD = 1, TOKEN = 1024, SECRET = 2048 }",
            "env.push(\"DB_PASSWORD=\" + password + \"\\n\")",
            "print(\"export TOKEN=\", token, \"done\")",
            "    pub const VK_PAD_A: XINPUT_VIRTUAL_KEY = 22528u16;",
            "const SSH_KEY = raw::GIT_CREDTYPE_SSH_KEY as u32;",
            "pub(crate) type LOG_TOKEN = *mut DWORDLONG;\nexport const API_KEY = config[0].key;",
            "in prose a PASSWORD = required field",
            "fooTOKEN=abcdefgh123",
            "x = y, a == b, KEY=value and FOO=bar12345",
            "TOKEN=\nabcdefgh",
            "ends in TOKEN=",
        ] {
            assert!(!contains_secret_with_known(text, &[]), "{text}");
            assert!(!SecretRegistry::default().refuses(text), "{text}");
            assert_eq!(scrub_text(text).text, text);
        }
    }

    /// Nothing but assignments in the middle of a line may have come under the rules.
    #[test]
    fn other_texts_are_treated_as_before_inline_assignments() {
        let mut rng = Rng(0x0123_4567_89AB_CDEF);
        let mut same = 0;
        for _ in 0..if cfg!(debug_assertions) { 20_000 } else { 200_000 } {
            let text = random_text(&mut rng, &[]);
            if text.match_indices('=').any(|(at, _)| inline_assignment(&text, at).is_some()) {
                continue;
            }
            same += 1;
            let mut any = Finder::new(&text, Want::Any);
            let found = secret_scan::scan(text.as_bytes(), &mut any);
            let lines = text.split('\n').any(|line| env_assignment(line).is_some());
            assert_eq!(found, lines || first_token(&text).is_some() || next_pem_block(&text).is_some(), "{text:?}");
        }
        assert!(same > 10_000);
    }

    #[test]
    fn many_equals_signs_take_linear_time() {
        // Quadratic time would be hours. This is about finishing at all.
        for piece in ["TOKEN=<", "TOKEN='", "TOKEN=\"\\\"", "TOKEN = ", "A_KEY=$", "TOKEN=x(", "const TOKEN = ", "="] {
            let text = piece.repeat(4_000_000 / piece.len());
            let found = contains_secret_with_known(&text, &[]);
            assert_eq!(scrub_text(&text).had_secrets(), found, "{piece}");
        }
    }

    #[test]
    fn marker_keys_differ_and_a_directory_keeps_its_own() {
        let dir = |name: &str| {
            let dir = std::env::temp_dir().join(format!("kiban-marker-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            dir
        };
        let (a, b) = (dir("a"), dir("b"));
        let weak = "DB_PASSWORD=Summer2026!";
        let scrub = |dir: &Path| scrub_text_with_key(weak, &[], &MarkerKey::new(Some(dir.into()))).text;
        assert!(!a.join(MarkerKey::FILE).exists());
        let first = scrub(&a);
        assert_ne!(first, scrub(&b));
        assert_eq!(first, scrub(&a), "the key is read back");
        assert!(!first.contains(&blake3::hash(b"Summer2026!").to_hex()[..8]));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(a.join(MarkerKey::FILE)).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // A file that is no key gets replaced, and one that cannot be written does without.
        fs::write(a.join(MarkerKey::FILE), b"short").unwrap();
        assert_ne!(scrub(&a), first);
        assert_eq!(scrub(&a), scrub(&a));
        let gone = MarkerKey::new(Some(a.join("missing")));
        let one = scrub_text_with_key(weak, &[], &gone).text;
        assert_eq!(one, scrub_text_with_key(weak, &[], &gone).text);
        assert_ne!(one, scrub_text_with_key(weak, &[], &MarkerKey::new(None)).text);
        for dir in [a, b] {
            fs::remove_dir_all(dir).unwrap();
        }
    }
}
