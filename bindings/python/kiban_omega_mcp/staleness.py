"""Code-grounded staleness checks for shared repository memories.

A citation points at a symbol in a file and stores a digest of the symbol's normalized
tokens. Whitespace and comments are dropped before hashing, so running a formatter does
not make a citation stale. A change to an identifier, literal or operator does.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FRESH = "fresh"
CITED_CODE_CHANGED = "cited_code_changed"
SYMBOL_MISSING = "symbol_missing"
FILE_MISSING = "file_missing"

_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r"|`(?:\\.|[^`\\])*`"
    r"|[A-Za-z_$][A-Za-z0-9_$]*"
    r"|0[xX][0-9a-fA-F_]+"
    r"|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?"
    r"|::|->|=>|==|!=|<=|>=|&&|\|\||<<=|>>=|<<|>>|\.\.\.|\.\.|\+=|-=|\*=|/=|%=|&=|\|=|\^="
    r"|\S",
    re.S,
)


def language_for(path: Optional[str], text: Optional[str] = None) -> str:
    """Pick the lexical rules for a path, then for a text when no path is given."""
    suffix = Path(path).suffix.lower() if path else ""
    if suffix in (".rs",):
        return "rust"
    if suffix in (".py", ".pyi"):
        return "python"
    if suffix in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts"):
        return "javascript"
    if suffix in (".md", ".markdown", ".mdx"):
        return "markdown"
    if path:
        return "javascript"
    sample = text or ""
    if re.search(r"(?m)^\s*(?:#\s|def\s|class\s|async\s+def\s)", sample):
        return "python"
    if re.search(r"(?m)^\s*#{1,6}\s+\S", sample):
        return "markdown"
    if re.search(r"\b(?:fn|struct|enum|impl|trait)\b", sample):
        return "rust"
    return "javascript"


def _scan(text: str, lang: str) -> Tuple[str, str]:
    """Return (text without comments, same length code mask with strings/comments blanked)."""
    n = len(text)
    keep = list(text)
    mask = list(text)

    def blank(target: List[str], start: int, end: int) -> None:
        for k in range(start, min(end, n)):
            if target[k] != "\n":
                target[k] = " "

    i = 0
    while i < n:
        c = text[i]
        if lang == "markdown":
            if text.startswith("<!--", i):
                end = text.find("-->", i + 4)
                end = n if end < 0 else end + 3
                blank(keep, i, end)
                blank(mask, i, end)
                i = end
                continue
            i += 1
            continue

        if lang == "python":
            if c == "#":
                end = text.find("\n", i)
                end = n if end < 0 else end
                blank(keep, i, end)
                blank(mask, i, end)
                i = end
                continue
            if c in ("'", '"'):
                quote = c
                triple = text.startswith(quote * 3, i)
                delimiter = quote * 3 if triple else quote
                j = i + len(delimiter)
                while j < n:
                    if text[j] == "\\":
                        j += 2
                        continue
                    if text.startswith(delimiter, j):
                        j += len(delimiter)
                        break
                    if not triple and text[j] == "\n":
                        break
                    j += 1
                blank(mask, i, j)
                i = j
                continue
            i += 1
            continue

        # Rust and JavaScript share line comments and block comments.
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i)
            end = n if end < 0 else end
            blank(keep, i, end)
            blank(mask, i, end)
            i = end
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            nested = lang == "rust"
            depth = 1
            j = i + 2
            while j < n and depth:
                if nested and text.startswith("/*", j):
                    depth += 1
                    j += 2
                elif text.startswith("*/", j):
                    depth -= 1
                    j += 2
                else:
                    j += 1
            blank(keep, i, j)
            blank(mask, i, j)
            i = j
            continue

        if lang == "rust" and c == "r":
            j = i + 1
            while j < n and text[j] == "#":
                j += 1
            if j < n and text[j] == '"':
                hashes = j - i - 1
                close = '"' + "#" * hashes
                end = text.find(close, j + 1)
                end = n if end < 0 else end + len(close)
                blank(mask, i, end)
                i = end
                continue

        if c in ('"', "'", "`"):
            if lang == "rust" and c == "'":
                char_end = -1
                if i + 2 < n and text[i + 1] != "\\" and text[i + 2] == "'":
                    char_end = i + 3
                elif i + 2 < n and text[i + 1] == "\\":
                    close = text.find("'", i + 2)
                    if 0 < close <= i + 10:
                        char_end = close + 1
                if char_end > 0:
                    blank(mask, i, char_end)
                    i = char_end
                    continue
                # A lifetime like 'a is not a string.
                i += 1
                continue
            quote = c
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == quote:
                    j += 1
                    break
                if quote != "`" and text[j] == "\n":
                    break
                j += 1
            blank(mask, i, j)
            i = j
            continue

        i += 1

    return "".join(keep), "".join(mask)


def strip_comments(text: str, path: Optional[str] = None) -> str:
    """Remove comments while keeping string literals intact."""
    return _scan(text, language_for(path, text))[0]


def normalize_tokens(text: str, path: Optional[str] = None) -> str:
    """Token stream with comments and all whitespace removed."""
    code = strip_comments(text, path)
    return " ".join(_TOKEN_RE.findall(code))


def token_digest(text: str, path: Optional[str] = None) -> str:
    """SHA-256 of the normalized token stream."""
    return hashlib.sha256(normalize_tokens(text, path).encode("utf-8")).hexdigest()


def _match_brace(masked: str, open_at: int) -> int:
    depth = 0
    for i in range(open_at, len(masked)):
        c = masked[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(masked)


def _match_bracket(masked: str, open_at: int) -> int:
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = [pairs.get(masked[open_at], "")]
    for i in range(open_at + 1, len(masked)):
        c = masked[i]
        if c in pairs:
            stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                return i + 1
    return len(masked)


def _rust_symbol(text: str, masked: str, symbol: str) -> Optional[str]:
    prefix = (
        r"(?:pub(?:\([^)]*\))?[ \t]+|async[ \t]+|unsafe[ \t]+|default[ \t]+|auto[ \t]+"
        r"|extern(?:[ \t]+\"[^\"]*\")?[ \t]+|const[ \t]+(?=fn\b))*"
    )
    keyword = r"(?:fn|struct|enum|union|trait|type|const|static|mod|macro_rules!)"
    pattern = re.compile(
        r"(?m)^([ \t]*)" + prefix + keyword + r"[ \t]+" + re.escape(symbol) + r"\b"
    )
    m = pattern.search(masked)
    if not m:
        return None
    start = m.start()
    j = m.end()
    depth = 0
    while j < len(masked):
        c = masked[j]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth = max(0, depth - 1)
        elif depth == 0:
            if c == "{":
                return text[start : _match_brace(masked, j)]
            if c == ";":
                return text[start : j + 1]
        j += 1
    return None


def _line_indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _python_block_end(
    text: str, masked: str, start: int, after_match: int, base_indent: int
) -> int:
    depth = 0
    j = after_match
    header_end = len(text)
    while j < len(masked):
        c = masked[j]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif c == ":" and depth == 0:
            nl = text.find("\n", j)
            header_end = len(text) if nl < 0 else nl
            break
        j += 1
    end = header_end
    if header_end >= len(text):
        return end
    pos = header_end + 1
    while pos <= len(text):
        nl = text.find("\n", pos)
        next_line_end = len(text) if nl < 0 else nl
        masked_line = masked[pos:next_line_end]
        if masked_line.strip():
            if _line_indent(masked_line) <= base_indent:
                break
            end = next_line_end
        if nl < 0:
            break
        pos = nl + 1
    return end


def _python_symbol(text: str, masked: str, symbol: str) -> Optional[str]:
    def_re = re.compile(
        r"(?m)^([ \t]*)(?:async[ \t]+)?(?:def|class)[ \t]+"
        + re.escape(symbol)
        + r"\b"
    )
    m = def_re.search(masked)
    if m:
        base = len(m.group(1).expandtabs(8))
        end = _python_block_end(text, masked, m.start(), m.end(), base)
        return text[m.start() : end]

    assign_re = re.compile(
        r"(?m)^([ \t]*)" + re.escape(symbol) + r"[ \t]*(?::[^=\n]+)?="
    )
    m = assign_re.search(masked)
    if not m:
        return None
    start = m.start()
    j = m.end()
    depth = 0
    while j < len(masked):
        c = masked[j]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth = max(0, depth - 1)
        elif c == "\\" and j + 1 < len(masked) and masked[j + 1] == "\n":
            j += 2
            continue
        elif c == "\n" and depth == 0:
            return text[start:j]
        j += 1
    return text[start:]


def _javascript_symbol(text: str, masked: str, symbol: str) -> Optional[str]:
    pattern = re.compile(
        r"(?m)^([ \t]*)(?:export[ \t]+(?:default[ \t]+)?)?(?:declare[ \t]+)?"
        r"(?:default[ \t]+)?(?:async[ \t]+)?"
        r"(?:function\*?|class|interface|type|enum|const|let|var)[ \t]+"
        + re.escape(symbol)
        + r"\b"
    )
    m = pattern.search(masked)
    if not m:
        return None
    start = m.start()
    j = m.end()
    depth = 0
    while j < len(masked):
        c = masked[j]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth = max(0, depth - 1)
        elif depth == 0:
            if c == "{":
                return text[start : _match_brace(masked, j)]
            if c == ";":
                return text[start : j + 1]
            if c == "\n":
                k = j + 1
                while k < len(masked) and masked[k] in " \t":
                    k += 1
                if k < len(masked) and masked[k] in "({=":
                    j = k
                    continue
                return text[start:j]
        j += 1
    return text[start:]


def _markdown_symbol(text: str, symbol: str) -> Optional[str]:
    lines = text.splitlines(keepends=True)
    offsets: List[int] = []
    at = 0
    for line in lines:
        offsets.append(at)
        at += len(line)

    heading = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")

    def slug(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")

    wanted_slug = slug(symbol)
    start_index = None
    level = 0
    for idx, line in enumerate(lines):
        m = heading.match(line.rstrip("\r\n"))
        if not m:
            continue
        title = m.group(2).strip()
        if title == symbol or title.lower() == symbol.lower() or slug(title) == wanted_slug:
            start_index = idx
            level = len(m.group(1))
            break
    if start_index is None:
        return None
    end_index = len(lines)
    for idx in range(start_index + 1, len(lines)):
        m = heading.match(lines[idx].rstrip("\r\n"))
        if m and len(m.group(1)) <= level:
            end_index = idx
            break
    end = offsets[end_index] if end_index < len(offsets) else len(text)
    return text[offsets[start_index] : end]


def extract_symbol(text: str, symbol: str, path: Optional[str] = None) -> Optional[str]:
    """Return the source span for a function, struct, class, const or Markdown section."""
    if not symbol:
        return None
    lang = language_for(path, text)
    if lang == "markdown":
        return _markdown_symbol(text, symbol)
    _, masked = _scan(text, lang)
    if lang == "rust":
        return _rust_symbol(text, masked, symbol)
    if lang == "python":
        return _python_symbol(text, masked, symbol)
    return _javascript_symbol(text, masked, symbol)


def symbol_digest(text: str, symbol: str, path: Optional[str] = None) -> Optional[str]:
    """Normalized token digest for a symbol in source text, or None if it is absent."""
    span = extract_symbol(text, symbol, path)
    if span is None:
        return None
    return token_digest(span, path)


def compute_digest(repo_root: Any, rel_path: str, symbol: str) -> Optional[str]:
    """Digest of a cited symbol in a repository checkout, or None if file or symbol is missing."""
    path = Path(repo_root) / rel_path
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    return symbol_digest(text, symbol, rel_path)


def check_citation(cite: Dict[str, Any], repo_root: Any) -> Dict[str, Any]:
    """Check one citation against a checkout. Never returns a boolean: the status is explicit."""
    rel_path = cite.get("path", "")
    symbol = cite.get("symbol", "")
    expected = cite.get("digest")
    result: Dict[str, Any] = {
        "path": rel_path,
        "symbol": symbol,
        "expected": expected,
        "actual": None,
        "status": FILE_MISSING,
    }
    if not isinstance(rel_path, str) or not rel_path:
        return result
    file_path = Path(repo_root) / rel_path
    if not file_path.is_file():
        result["status"] = FILE_MISSING
        return result
    try:
        text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        result["status"] = FILE_MISSING
        return result
    span = extract_symbol(text, str(symbol), rel_path)
    if span is None:
        result["status"] = SYMBOL_MISSING
        return result
    actual = token_digest(span, rel_path)
    result["actual"] = actual
    if expected is not None and expected != actual:
        result["status"] = CITED_CODE_CHANGED
    else:
        result["status"] = FRESH
    return result


def staleness_status(cite: Dict[str, Any], repo_root: Any) -> str:
    """Return one of fresh, cited_code_changed, symbol_missing or file_missing."""
    return check_citation(cite, repo_root)["status"]
