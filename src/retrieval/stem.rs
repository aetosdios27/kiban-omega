//! Porter's stemmer (M. F. Porter, "An algorithm for suffix stripping", 1980), so that
//! "benchmarks" and "benchmarking" find "benchmark".
//! With one rule from his later version: a final y stays after a vowel, for "deploy" to meet
//! "deployment".

/// Reduces a lowercase English word to its stem, which need not be a word itself. Anything but
/// ASCII letters is left alone.
pub fn stem(word: &mut String) {
    if word.len() <= 2 || !word.bytes().all(|b| b.is_ascii_lowercase()) {
        return;
    }
    // SAFETY: input is verified pure ASCII lowercase, and `stem_ascii_in_place` only writes
    // ASCII lowercase bytes and never grows the buffer.
    let bytes = unsafe { word.as_mut_vec() };
    let new_len = stem_ascii_in_place(bytes);
    bytes.truncate(new_len);
}

/// In-place Porter stemmer over a lowercase ASCII byte slice, returning the new length
/// (`<= buf.len()`). Leaves non-ASCII-lowercase inputs untouched. Zero heap allocations.
#[inline]
pub fn stem_ascii_in_place(buf: &mut [u8]) -> usize {
    let n = buf.len();
    if n <= 2 || !buf.iter().all(|b| b.is_ascii_lowercase()) {
        return n;
    }
    let mut s = StemSlice { buf, len: n };
    s.plurals_and_participles();
    s.step2();
    s.step3();
    s.step4();
    s.step5();
    s.len
}

struct StemSlice<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl StemSlice<'_> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline]
    fn ends_with(&self, suffix: &[u8]) -> Option<usize> {
        let slen = suffix.len();
        if self.len >= slen && &self.buf[self.len - slen..self.len] == suffix {
            Some(self.len - slen)
        } else {
            None
        }
    }

    #[inline]
    fn is_consonant(&self, mut i: usize) -> bool {
        // Iterative resolution for chains of 'y' without recursion.
        let mut flips = false;
        loop {
            match self.buf[i] {
                b'a' | b'e' | b'i' | b'o' | b'u' => return flips,
                b'y' => {
                    if i == 0 {
                        return !flips;
                    }
                    flips = !flips;
                    i -= 1;
                }
                _ => return !flips,
            }
        }
    }

    /// How many times a vowel is followed by a consonant in the first `len` letters.
    #[inline]
    fn measure(&self, len: usize) -> usize {
        if len < 2 {
            return 0;
        }
        let b = &self.buf[..len];
        let mut m = 0usize;
        let mut prev_vowel = matches!(b[0], b'a' | b'e' | b'i' | b'o' | b'u');
        for &c in &b[1..] {
            let is_vowel = match c {
                b'a' | b'e' | b'i' | b'o' | b'u' => true,
                b'y' => !prev_vowel,
                _ => false,
            };
            if prev_vowel && !is_vowel {
                m += 1;
            }
            prev_vowel = is_vowel;
        }
        m
    }

    #[inline]
    fn has_vowel(&self, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let b = &self.buf[..len];
        if matches!(b[0], b'a' | b'e' | b'i' | b'o' | b'u') {
            return true;
        }
        // If no earlier letter is a vowel, b[i-1] is a consonant, so 'y' at i>=1 is a vowel.
        b[1..]
            .iter()
            .any(|&c| matches!(c, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'))
    }

    #[inline]
    fn ends_double_consonant(&self) -> bool {
        let n = self.len;
        n >= 2 && self.buf[n - 1] == self.buf[n - 2] && self.is_consonant(n - 1)
    }

    /// Consonant, vowel, consonant at the end of the first `len` letters, as in "hop".
    #[inline]
    fn short_syllable(&self, len: usize) -> bool {
        len >= 3
            && !matches!(self.buf[len - 1], b'w' | b'x' | b'y')
            && self.is_consonant(len - 1)
            && !self.is_consonant(len - 2)
            && self.is_consonant(len - 3)
    }

    #[inline]
    fn replace_tail(&mut self, base: usize, replacement: &[u8]) {
        self.buf[base..base + replacement.len()].copy_from_slice(replacement);
        self.len = base + replacement.len();
    }

    /// Steps 1a to 1c.
    #[inline]
    fn plurals_and_participles(&mut self) {
        if self.buf[self.len - 1] == b's' {
            if self.ends_with(b"sses").is_some() || self.ends_with(b"ies").is_some() {
                self.len -= 2;
            } else if self.len >= 2 && self.buf[self.len - 2] != b's' {
                self.len -= 1;
            }
        }

        if let Some(len) = self.ends_with(b"eed") {
            if self.measure(len) > 0 {
                self.len -= 1;
            }
        } else if let Some(len) = self.ends_with(b"ed").or_else(|| self.ends_with(b"ing"))
            && self.has_vowel(len)
        {
            self.len = len;
            let tail = self.as_slice();
            if tail.ends_with(b"at") || tail.ends_with(b"bl") || tail.ends_with(b"iz") {
                self.buf[self.len] = b'e';
                self.len += 1;
            } else if self.ends_double_consonant()
                && !matches!(self.buf[len - 1], b'l' | b's' | b'z')
            {
                self.len -= 1;
            } else if self.measure(len) == 1 && self.short_syllable(len) {
                self.buf[self.len] = b'e';
                self.len += 1;
            }
        }

        if self.len >= 2
            && self.buf[self.len - 1] == b'y'
            && self.has_vowel(self.len - 1)
            && self.is_consonant(self.len - 2)
        {
            self.buf[self.len - 1] = b'i';
        }
    }

    /// Step 2: penultimate-byte dispatch (longest suffix matches first).
    #[inline]
    fn step2(&mut self) {
        if self.len < 3 {
            return;
        }
        let matched: Option<(usize, &[u8])> = match self.buf[self.len - 2] {
            b'a' => self
                .ends_with(b"ational")
                .map(|l| (l, &b"ate"[..]))
                .or_else(|| self.ends_with(b"tional").map(|l| (l, &b"tion"[..]))),
            b'c' => self
                .ends_with(b"enci")
                .map(|l| (l, &b"ence"[..]))
                .or_else(|| self.ends_with(b"anci").map(|l| (l, &b"ance"[..]))),
            b'e' => self.ends_with(b"izer").map(|l| (l, &b"ize"[..])),
            b'l' => self
                .ends_with(b"entli")
                .map(|l| (l, &b"ent"[..]))
                .or_else(|| self.ends_with(b"ousli").map(|l| (l, &b"ous"[..])))
                .or_else(|| self.ends_with(b"abli").map(|l| (l, &b"able"[..])))
                .or_else(|| self.ends_with(b"alli").map(|l| (l, &b"al"[..])))
                .or_else(|| self.ends_with(b"eli").map(|l| (l, &b"e"[..]))),
            b'o' => self
                .ends_with(b"ization")
                .map(|l| (l, &b"ize"[..]))
                .or_else(|| self.ends_with(b"ation").map(|l| (l, &b"ate"[..])))
                .or_else(|| self.ends_with(b"ator").map(|l| (l, &b"ate"[..]))),
            b's' => self
                .ends_with(b"iveness")
                .map(|l| (l, &b"ive"[..]))
                .or_else(|| self.ends_with(b"fulness").map(|l| (l, &b"ful"[..])))
                .or_else(|| self.ends_with(b"ousness").map(|l| (l, &b"ous"[..])))
                .or_else(|| self.ends_with(b"alism").map(|l| (l, &b"al"[..]))),
            b't' => self
                .ends_with(b"biliti")
                .map(|l| (l, &b"ble"[..]))
                .or_else(|| self.ends_with(b"aliti").map(|l| (l, &b"al"[..])))
                .or_else(|| self.ends_with(b"iviti").map(|l| (l, &b"ive"[..]))),
            _ => None,
        };
        if let Some((base, repl)) = matched
            && self.measure(base) > 0
        {
            self.replace_tail(base, repl);
        }
    }

    /// Step 3: penultimate-byte dispatch.
    #[inline]
    fn step3(&mut self) {
        if self.len < 3 {
            return;
        }
        let matched: Option<(usize, &[u8])> = match self.buf[self.len - 2] {
            b'a' => self.ends_with(b"ical").map(|l| (l, &b"ic"[..])),
            b's' => self.ends_with(b"ness").map(|l| (l, &b""[..])),
            b't' => self
                .ends_with(b"icate")
                .map(|l| (l, &b"ic"[..]))
                .or_else(|| self.ends_with(b"iciti").map(|l| (l, &b"ic"[..]))),
            b'u' => self.ends_with(b"ful").map(|l| (l, &b""[..])),
            b'v' => self.ends_with(b"ative").map(|l| (l, &b""[..])),
            b'z' => self.ends_with(b"alize").map(|l| (l, &b"al"[..])),
            _ => None,
        };
        if let Some((base, repl)) = matched
            && self.measure(base) > 0
        {
            self.replace_tail(base, repl);
        }
    }

    /// Step 4: penultimate-byte dispatch (longest suffix matches first).
    #[inline]
    fn step4(&mut self) {
        if self.len < 2 {
            return;
        }
        let mut is_ion = false;
        let matched: Option<usize> = match self.buf[self.len - 2] {
            b'a' => self.ends_with(b"al"),
            b'c' => self.ends_with(b"ance").or_else(|| self.ends_with(b"ence")),
            b'e' => self.ends_with(b"er"),
            b'i' => self.ends_with(b"ic"),
            b'l' => self.ends_with(b"able").or_else(|| self.ends_with(b"ible")),
            b'n' => self
                .ends_with(b"ement")
                .or_else(|| self.ends_with(b"ment"))
                .or_else(|| self.ends_with(b"ent"))
                .or_else(|| self.ends_with(b"ant")),
            b'o' => {
                if let Some(l) = self.ends_with(b"ion") {
                    is_ion = true;
                    Some(l)
                } else {
                    self.ends_with(b"ou")
                }
            }
            b's' => self.ends_with(b"ism"),
            b't' => self.ends_with(b"ate").or_else(|| self.ends_with(b"iti")),
            b'u' => self.ends_with(b"ous"),
            b'v' => self.ends_with(b"ive"),
            b'z' => self.ends_with(b"ize"),
            _ => None,
        };
        if let Some(base) = matched
            && self.measure(base) > 1
            && (!is_ion || matches!(self.buf[base - 1], b's' | b't'))
        {
            self.len = base;
        }
    }

    /// Step 5.
    #[inline]
    fn step5(&mut self) {
        if self.len > 0 && self.buf[self.len - 1] == b'e' {
            let base = self.len - 1;
            let m = self.measure(base);
            if m > 1 || (m == 1 && !self.short_syllable(base)) {
                self.len = base;
            }
        }
        let n = self.len;
        if n >= 2 && self.buf[n - 1] == b'l' && self.ends_double_consonant() && self.measure(n) > 1
        {
            self.len -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stemmed(w: &str) -> String {
        let mut s = w.to_string();
        stem(&mut s);
        s
    }

    /// The examples from the paper, taken through all steps.
    #[test]
    fn agrees_with_the_paper() {
        for (word, want) in [
            ("caresses", "caress"),
            ("ponies", "poni"),
            ("ties", "ti"),
            ("cats", "cat"),
            ("feed", "feed"),
            ("agreed", "agre"),
            ("plastered", "plaster"),
            ("bled", "bled"),
            ("motoring", "motor"),
            ("sing", "sing"),
            ("conflated", "conflat"),
            ("troubled", "troubl"),
            ("sized", "size"),
            ("hopping", "hop"),
            ("tanned", "tan"),
            ("falling", "fall"),
            ("hissing", "hiss"),
            ("fizzed", "fizz"),
            ("failing", "fail"),
            ("filing", "file"),
            ("happy", "happi"),
            ("sky", "sky"),
            ("relational", "relat"),
            ("conditional", "condit"),
            ("rational", "ration"),
            ("digitizer", "digit"),
            ("vietnamization", "vietnam"),
            ("operator", "oper"),
            ("feudalism", "feudal"),
            ("hopefulness", "hope"),
            ("sensibiliti", "sensibl"),
            ("triplicate", "triplic"),
            ("formative", "form"),
            ("electrical", "electr"),
            ("goodness", "good"),
            ("revival", "reviv"),
            ("allowance", "allow"),
            ("airliner", "airlin"),
            ("adjustable", "adjust"),
            ("replacement", "replac"),
            ("adjustment", "adjust"),
            ("dependent", "depend"),
            ("adoption", "adopt"),
            ("effective", "effect"),
            ("probate", "probat"),
            ("rate", "rate"),
            ("cease", "ceas"),
            ("controlling", "control"),
            ("rolling", "roll"),
        ] {
            assert_eq!(stemmed(word), want, "{word}");
        }
    }

    #[test]
    fn forms_of_a_word_meet_and_other_text_is_left_alone() {
        for forms in [
            &["benchmark", "benchmarks", "benchmarking", "benchmarked"][..],
            &["deploy", "deploys", "deployed", "deployment"],
            &["prefer", "prefers", "preferred"],
        ] {
            assert!(
                forms.iter().all(|f| stemmed(f) == stemmed(forms[0])),
                "{forms:?}"
            );
        }
        for w in ["as", "13c3dd8", "fact_key", "größen", "日本語"] {
            assert_eq!(stemmed(w), w);
        }
    }

    #[test]
    fn never_panics_on_short_or_odd_words() {
        let letters = b"aeiyslednb";
        for n in 0..100_000usize {
            let w: String = (0..5)
                .map(|p| letters[n / 10usize.pow(p) % 10] as char)
                .collect();
            for len in 1..=5 {
                assert!(!stemmed(&w[..len]).is_empty(), "{}", &w[..len]);
            }
        }
    }
}
