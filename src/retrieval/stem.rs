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
    let mut s = Stem(std::mem::take(word).into_bytes());
    s.plurals_and_participles();
    s.replace_first(&[
        ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
        ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"), ("eli", "e"),
        ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"), ("ator", "ate"),
        ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous"),
        ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
    ]);
    s.replace_first(&[
        ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"),
        ("ful", ""), ("ness", ""),
    ]);
    s.drop_suffix();
    s.tidy_end();
    *word = String::from_utf8(s.0).expect("ASCII in, ASCII out");
}

struct Stem(Vec<u8>);

impl Stem {
    fn consonant(&self, i: usize) -> bool {
        match self.0[i] {
            b'a' | b'e' | b'i' | b'o' | b'u' => false,
            b'y' => i == 0 || !self.consonant(i - 1),
            _ => true,
        }
    }

    /// How many times a vowel is followed by a consonant in the first `len` letters.
    fn measure(&self, len: usize) -> usize {
        (1..len).filter(|&i| self.consonant(i) && !self.consonant(i - 1)).count()
    }

    fn has_vowel(&self, len: usize) -> bool {
        (0..len).any(|i| !self.consonant(i))
    }

    /// Length without `suffix`, if the word ends with it.
    fn without(&self, suffix: &str) -> Option<usize> {
        self.0.ends_with(suffix.as_bytes()).then(|| self.0.len() - suffix.len())
    }

    fn ends_double_consonant(&self) -> bool {
        let n = self.0.len();
        n >= 2 && self.0[n - 1] == self.0[n - 2] && self.consonant(n - 1)
    }

    /// Consonant, vowel, consonant at the end of the first `len` letters, as in "hop".
    fn short_syllable(&self, len: usize) -> bool {
        len >= 3
            && self.consonant(len - 3)
            && !self.consonant(len - 2)
            && self.consonant(len - 1)
            && !matches!(self.0[len - 1], b'w' | b'x' | b'y')
    }

    /// Steps 1a to 1c.
    fn plurals_and_participles(&mut self) {
        let n = self.0.len();
        if self.without("sses").is_some() || self.without("ies").is_some() {
            self.0.truncate(n - 2);
        } else if self.without("ss").is_none() && self.without("s").is_some() {
            self.0.truncate(n - 1);
        }

        if let Some(len) = self.without("eed") {
            if self.measure(len) > 0 {
                self.0.pop();
            }
        } else if let Some(len) = self.without("ed").or_else(|| self.without("ing"))
            && self.has_vowel(len)
        {
            self.0.truncate(len);
            if ["at", "bl", "iz"].iter().any(|s| self.without(s).is_some()) {
                self.0.push(b'e');
            } else if self.ends_double_consonant() && !matches!(self.0[len - 1], b'l' | b's' | b'z') {
                self.0.pop();
            } else if self.measure(len) == 1 && self.short_syllable(len) {
                self.0.push(b'e');
            }
        }

        if let Some(len) = self.without("y")
            && self.has_vowel(len)
            && self.consonant(len - 1)
        {
            self.0[len] = b'i';
        }
    }

    /// Steps 2 and 3: the longest suffix that is there counts, whether or not enough of the
    /// word is left to replace it.
    fn replace_first(&mut self, rules: &[(&str, &str)]) {
        let longest = rules
            .iter()
            .filter_map(|(from, to)| Some((self.without(from)?, to)))
            .min_by_key(|(len, _)| *len);
        if let Some((len, to)) = longest
            && self.measure(len) > 0
        {
            self.0.truncate(len);
            self.0.extend_from_slice(to.as_bytes());
        }
    }

    /// Step 4.
    fn drop_suffix(&mut self) {
        const SUFFIXES: [&str; 19] = [
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent",
            "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
        ];
        let longest = SUFFIXES.iter().filter_map(|s| Some((self.without(s)?, *s))).min();
        if let Some((len, suffix)) = longest
            && self.measure(len) > 1
            && (suffix != "ion" || matches!(self.0[len - 1], b's' | b't'))
        {
            self.0.truncate(len);
        }
    }

    /// Step 5.
    fn tidy_end(&mut self) {
        if let Some(len) = self.without("e") {
            let m = self.measure(len);
            if m > 1 || (m == 1 && !self.short_syllable(len)) {
                self.0.truncate(len);
            }
        }
        let n = self.0.len();
        if self.0[n - 1] == b'l' && self.ends_double_consonant() && self.measure(n) > 1 {
            self.0.pop();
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
            ("caresses", "caress"), ("ponies", "poni"), ("ties", "ti"), ("cats", "cat"),
            ("feed", "feed"), ("agreed", "agre"), ("plastered", "plaster"), ("bled", "bled"),
            ("motoring", "motor"), ("sing", "sing"), ("conflated", "conflat"),
            ("troubled", "troubl"), ("sized", "size"), ("hopping", "hop"), ("tanned", "tan"),
            ("falling", "fall"), ("hissing", "hiss"), ("fizzed", "fizz"), ("failing", "fail"),
            ("filing", "file"), ("happy", "happi"), ("sky", "sky"), ("relational", "relat"),
            ("conditional", "condit"), ("rational", "ration"), ("digitizer", "digit"),
            ("vietnamization", "vietnam"), ("operator", "oper"), ("feudalism", "feudal"),
            ("hopefulness", "hope"), ("sensibiliti", "sensibl"), ("triplicate", "triplic"),
            ("formative", "form"), ("electrical", "electr"), ("goodness", "good"),
            ("revival", "reviv"), ("allowance", "allow"), ("airliner", "airlin"),
            ("adjustable", "adjust"), ("replacement", "replac"), ("adjustment", "adjust"),
            ("dependent", "depend"), ("adoption", "adopt"), ("effective", "effect"),
            ("probate", "probat"), ("rate", "rate"), ("cease", "ceas"),
            ("controlling", "control"), ("rolling", "roll"),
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
            assert!(forms.iter().all(|f| stemmed(f) == stemmed(forms[0])), "{forms:?}");
        }
        for w in ["as", "13c3dd8", "fact_key", "größen", "日本語"] {
            assert_eq!(stemmed(w), w);
        }
    }

    #[test]
    fn never_panics_on_short_or_odd_words() {
        let letters = b"aeiyslednb";
        for n in 0..100_000usize {
            let w: String = (0..5).map(|p| letters[n / 10usize.pow(p) % 10] as char).collect();
            for len in 1..=5 {
                assert!(!stemmed(&w[..len]).is_empty(), "{}", &w[..len]);
            }
        }
    }
}
