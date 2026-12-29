//! Sanitization for untrusted agent-controlled text shown on approval surfaces, `blame`
//! outputs, or cross-agent retrieval.
//!
//! Ported directly from Hyperion's `hyperion-core/src/untrusted.rs`: strips ANSI/terminal escape
//! sequences (CSI, OSC/DCS/SOS/PM/APC, nF, two-byte, C1), control characters, and Unicode
//! bidi/zero-width tricks.

/// Label accompanying untrusted agent-supplied free text on operator surfaces.
pub const UNTRUSTED_AGENT_CONTEXT_LABEL: &str = "untrusted agent context";

/// Default cap (in characters) for single-line untrusted context previews.
pub const MAX_AGENT_CONTEXT_CHARS: usize = 280;

const ESC: char = '\u{1b}';
const BEL: char = '\u{07}';
const C1_CSI: char = '\u{9b}';
const C1_ST: char = '\u{9c}';

fn is_c1_string_start(c: char) -> bool {
    matches!(c, '\u{90}' | '\u{98}' | '\u{9d}' | '\u{9e}' | '\u{9f}')
}

fn is_invisible_formatting(c: char) -> bool {
    matches!(
        c,
        '\u{061C}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

/// Removes terminal escape sequences (CSI, OSC/DCS/APC strings, two-byte escapes, C1 forms) and
/// invisible formatting characters, and replaces every other control character with a space.
/// Newlines are preserved for multi-line payload previews.
#[must_use]
pub fn strip_terminal_escapes(input: &str) -> String {
    strip_escapes(input, true)
}

fn in_range(c: char, lo: u32, hi: u32) -> bool {
    (lo..=hi).contains(&(c as u32))
}

fn strip_escapes(input: &str, keep_newlines: bool) -> String {
    let cps: Vec<char> = input.chars().collect();
    let mut cleaned = String::with_capacity(input.len());
    let mut i = 0;
    while let Some(&c) = cps.get(i) {
        i += 1;
        match c {
            ESC => match cps.get(i).copied() {
                Some('[') => i = skip_csi(&cps, i + 1),
                Some(']' | 'P' | 'X' | '^' | '_') => i = skip_string(&cps, i + 1),
                Some(n) if in_range(n, 0x20, 0x2f) => i = skip_nf(&cps, i),
                Some(n) if in_range(n, 0x30, 0x7e) => i += 1,
                _ => {}
            },
            C1_CSI => i = skip_csi(&cps, i),
            c if is_c1_string_start(c) => i = skip_string(&cps, i),
            '\n' if keep_newlines => cleaned.push('\n'),
            c if c.is_control() => cleaned.push(' '),
            c if is_invisible_formatting(c) => {}
            c => cleaned.push(c),
        }
    }
    cleaned
}

fn skip_csi(cps: &[char], mut i: usize) -> usize {
    while cps.get(i).is_some_and(|&c| in_range(c, 0x30, 0x3f)) {
        i += 1;
    }
    while cps.get(i).is_some_and(|&c| in_range(c, 0x20, 0x2f)) {
        i += 1;
    }
    if cps.get(i).is_some_and(|&c| in_range(c, 0x40, 0x7e)) {
        i += 1;
    }
    i
}

fn skip_nf(cps: &[char], mut i: usize) -> usize {
    while cps.get(i).is_some_and(|&c| in_range(c, 0x20, 0x2f)) {
        i += 1;
    }
    if cps.get(i).is_some_and(|&c| in_range(c, 0x30, 0x7e)) {
        i += 1;
    }
    i
}

fn skip_string(cps: &[char], mut i: usize) -> usize {
    while let Some(&c) = cps.get(i) {
        match c {
            BEL | C1_ST => return i + 1,
            ESC if cps.get(i + 1) == Some(&'\\') => return i + 2,
            ESC => return i,
            _ => i += 1,
        }
    }
    i
}

/// Renders `input` for a raw payload view: control and invisible/bidi characters become visible
/// escapes (`\x1b`, `\u{202e}`) so the operator sees exact wire bytes without terminal execution.
#[must_use]
pub fn escape_for_display(input: &str, keep_newlines: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for c in input.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' if keep_newlines => out.push('\n'),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x80 && c.is_control() => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c if c.is_control() || is_invisible_formatting(c) => {
                out.push_str(&format!("\\u{{{:04x}}}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Strips escape sequences and control/invisible characters, collapses whitespace runs to a single
/// space, trims, and caps at `max_chars` characters (appending `…` when truncated).
#[must_use]
pub fn sanitize_untrusted_line(input: &str, max_chars: usize) -> String {
    let cleaned: String = strip_escapes(input, false)
        .chars()
        .map(|c| if c.is_whitespace() { ' ' } else { c })
        .collect();

    let mut out = String::with_capacity(cleaned.len());
    let mut count = 0usize;
    let mut truncated = false;
    for word in cleaned.split(' ').filter(|w| !w.is_empty()) {
        let sep = usize::from(count > 0);
        let len = word.chars().count();
        if count + sep + len > max_chars {
            if sep == 1 && count + 1 < max_chars {
                out.push(' ');
                count += 1;
            }
            out.extend(word.chars().take(max_chars.saturating_sub(count)));
            truncated = true;
            break;
        }
        if sep == 1 {
            out.push(' ');
        }
        out.push_str(word);
        count += sep + len;
    }
    if truncated {
        if max_chars > 0 && out.chars().count() >= max_chars {
            out.pop();
        }
        let trimmed_len = out.trim_end().len();
        out.truncate(trimmed_len);
        if max_chars > 0 {
            out.push('…');
        }
    }
    out
}

/// Formats agent-supplied free text with the mandatory untrusted label, or `None` when empty.
#[must_use]
pub fn label_untrusted_agent_text(input: &str) -> Option<String> {
    let clean = sanitize_untrusted_line(input, MAX_AGENT_CONTEXT_CHARS);
    (!clean.is_empty()).then(|| format!("[{UNTRUSTED_AGENT_CONTEXT_LABEL}] {clean}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_ansi_csi_osc_and_control_characters() {
        let input = "ok\u{1b}[31mRED\u{1b}[0m \u{1b}]0;pwned title\u{07}x\u{1b}]8;;http://e\u{1b}\\link\u{1b}c\r\n\tend\u{0}\u{7f}";
        assert_eq!(sanitize_untrusted_line(input, 200), "okRED xlink end");
    }

    #[test]
    fn strips_c1_sequences_and_invisible_formatting() {
        let input = "a\u{9b}2Jb \u{9d}evil\u{9c}c \u{202E}gnp.exe\u{200B}\u{FEFF}";
        assert_eq!(sanitize_untrusted_line(input, 200), "ab c gnp.exe");
    }

    #[test]
    fn shared_vectors_match_hyperion_sanitizer() {
        const SHARED_VECTORS: &[(&str, &str)] = &[
            ("a\u{1b}[31mb", "ab"),
            ("a\u{1b}[", "a"),
            ("a\u{1b}[12;3", "a"),
            ("a\u{1b}]0;title\u{07}b", "ab"),
            ("a\u{1b}]0;title\u{1b}\\b", "ab"),
            ("a\u{1b}]0;never", "a"),
            ("a\u{9b}2Jb", "ab"),
            ("a\u{9d}osc\u{9c}b", "ab"),
            ("a\u{90}dcs\u{9c}b", "ab"),
            ("a\u{98}sos\u{07}b", "ab"),
            ("a\u{9e}pm\u{9c}b \u{9f}apc", "ab"),
            ("x\u{1b}Py", "x"),
            ("x\u{1b}cy", "xy"),
            ("a\u{1b}(Bb", "ab"),
            ("a\u{1b}#8b", "ab"),
            ("a\u{1b}$)Cb", "ab"),
            ("a\u{1b}(", "a"),
            ("a\u{1b}(éb", "aéb"),
            ("a\u{1b}(\u{1b}[31mb", "ab"),
            ("a\u{1b}( \u{9d}x\u{9c}b", "ab"),
            ("a\u{1b}[\u{1b}]0;hidden\u{07}b", "ab"),
            ("a\u{9b}\u{9d}hidden\u{9c}b", "ab"),
            ("a\u{1b}[1;2\u{e9}b", "a\u{e9}b"),
            ("a\u{1b}\u{1b}]0;hidden\u{07}b", "ab"),
            ("a\u{1b}]0;x\u{1b}]0;y\u{07}b", "ab"),
            ("a\u{1b}\u{1}b", "a b"),
        ];
        for (input, expected) in SHARED_VECTORS {
            assert_eq!(sanitize_untrusted_line(input, 280), *expected, "{input:?}");
        }
    }

    #[test]
    fn escape_for_display_keeps_bytes_visible() {
        assert_eq!(
            escape_for_display("hi\u{1b}[31m\u{202e}\nnext", true),
            "hi\\x1b[31m\\u{202e}\nnext"
        );
    }

    #[test]
    fn label_truncates_cleanly() {
        let long = "word ".repeat(100);
        let out = label_untrusted_agent_text(&long).unwrap();
        assert!(out.starts_with("[untrusted agent context] "));
        assert!(out.ends_with('…'));
    }
}
