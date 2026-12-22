"""Draws the README images. Text becomes outlines, because GitHub does not load fonts in SVGs.

usage: art.py <fonts dir> <out dir>     needs: fonttools numpy scipy, rsvg-convert, magick
fonts (all SIL OFL): archivo.ttf, geistmono.ttf from github.com/google/fonts, and Noto Sans CJK
"""
import math
import subprocess
import sys
import zlib

import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from scipy.ndimage import distance_transform_edt, gaussian_filter

FONTS, OUT = sys.argv[1:3]
RED, INK, PAPER = "#FF4719", "#0D0B0A", "#F4EFE6"
W = 1600


def load(name, **axes):
    f = TTFont(f"{FONTS}/{name}")
    return instantiateVariableFont(f, axes) if axes else f


BIG = load("archivo.ttf", wdth=100, wght=800)
MONO = load("geistmono.ttf", wght=500)
KANJI = TTFont("/usr/share/fonts/noto-cjk/NotoSansCJK-Black.ttc", fontNumber=0)


def text(s, x, y, size, font=BIG, track=0.0, anchor="start", fill=INK, extra=""):
    """`track` is in em. Returns (svg, width)."""
    cmap, glyphs = font.getBestCmap(), font.getGlyphSet()
    k = size / font["head"].unitsPerEm
    pen, cx = SVGPathPen(glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip(".")), 0.0
    names = [cmap[ord(c)] for c in s]
    kern = pairs(font)
    advance = []
    for i, n in enumerate(names):
        a = glyphs[n].width * k + track * size
        if i + 1 < len(names):
            a += kern(n, names[i + 1]) * k
        advance.append(a)
    width = sum(advance) - track * size
    x0 = x - {"start": 0, "middle": width / 2, "end": width}[anchor]
    for n, a in zip(names, advance):
        glyphs[n].draw(TransformPen(pen, (k, 0, 0, -k, x0 + cx, y)))
        cx += a
    return f'<path fill="{fill}" {extra} d="{pen.getCommands()}"/>', width


_kern = {}


def pairs(font):
    """Pair kerning from GPOS (formats 1 and 2)."""
    if id(font) not in _kern:
        subs = []
        if "GPOS" in font:
            for lk in font["GPOS"].table.LookupList.Lookup:
                for st in lk.SubTable:
                    st = getattr(st, "ExtSubTable", st)
                    if st.LookupType == 2:
                        subs.append(st)

        def get(a, b):
            for st in subs:
                if a not in st.Coverage.glyphs:
                    continue
                if st.Format == 1:
                    for r in st.PairSet[st.Coverage.glyphs.index(a)].PairValueRecord:
                        if r.SecondGlyph == b:
                            return getattr(r.Value1, "XAdvance", 0) or 0
                else:
                    c = st.Class1Record[st.ClassDef1.classDefs.get(a, 0)]
                    v = c.Class2Record[st.ClassDef2.classDefs.get(b, 0)].Value1
                    if v and getattr(v, "XAdvance", 0):
                        return v.XAdvance
            return 0

        _kern[id(font)] = get
    return _kern[id(font)]


def save(name, h, bg, body, title, style=""):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" role="img" aria-label="{title}">'
        f"<title>{title}</title>{f'<style>{style}</style>' if style else ''}"
        f'<rect width="{W}" height="{h}" fill="{bg}"/>{"".join(body)}</svg>\n'
    )
    open(f"{OUT}/{name}.svg", "w").write(svg)
    print(name, f"{len(svg) / 1024:.0f} KB, {len(zlib.compress(svg.encode())) / 1024:.0f} KB gzipped")


def omega(cx, cy, size, step):
    """An inflated omega as rows of halftone dots: [(y, [(x, r)])]."""
    n = 560
    glyph = KANJI.getGlyphSet()[KANJI.getBestCmap()[ord("Ω")]]
    box = BoundsPen(KANJI.getGlyphSet())
    glyph.draw(box)
    x0, y0, x1, y1 = box.bounds
    k = n * 0.96 / max(x1 - x0, y1 - y0)
    pen = SVGPathPen(None)
    glyph.draw(TransformPen(pen, (k, 0, 0, -k, n / 2 - k * (x0 + x1) / 2, n / 2 + k * (y0 + y1) / 2)))
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{n}" height="{n}"><rect width="100%" height="100%" fill="#fff"/><path d="{pen.getCommands()}"/></svg>'
    png = subprocess.run(["rsvg-convert"], input=svg.encode(), capture_output=True, check=True).stdout
    raw = subprocess.run(["magick", "png:-", "-depth", "8", "gray:-"], input=png, capture_output=True, check=True).stdout
    mask = np.frombuffer(raw, np.uint8).reshape(n, n) < 128
    dist = distance_transform_edt(mask) / n * 2
    lim = dist.max()
    t = np.clip(dist / lim, 0, 1)
    z = gaussian_filter(np.sqrt(1 - (1 - t) ** 2) * lim, 5)
    gy, gx = np.gradient(z, 2 / n)
    light = np.array([-0.55, -0.62, 0.56])
    nz = 1 / np.sqrt(gx**2 + gy**2 + 1)
    lam = np.clip((-gx * light[0] - gy * light[1] + light[2]) * nz, 0, 1)
    dark = np.clip(1.04 - lam**1.25 * 0.98, 0.10, 1)
    rows = []
    count = int(size / (step * 0.866))
    for r in range(count):
        v = (r + 0.5) / count * 2 - 1
        row, off = [], (r % 2) * step / 2
        for c in range(int(size / step) + 1):
            u = (c * step + off) / size * 2 - 1
            i, j = int((v + 1) / 2 * n), int((u + 1) / 2 * n)
            if 0 <= i < n and 0 <= j < n and mask[i, j]:
                row.append((cx + u * size / 2, step * 0.60 * math.sqrt(dark[i, j])))
        if row:
            rows.append((cy + v * size / 2, row))
    return rows


def dots(rows, cls=""):
    out = []
    for i, (y, row) in enumerate(rows):
        d = "".join(
            f"M{x - r:.1f} {y:.1f}a{r:.1f} {r:.1f} 0 1 0 {2 * r:.1f} 0a{r:.1f} {r:.1f} 0 1 0 {-2 * r:.1f} 0"
            for x, r in row
        )
        # Rows return bottom to top.
        delay = 0.57 * (len(rows) - 1 - i) / len(rows)
        out.append(f'<path class="{cls}" style="animation-delay:{delay:.3f}s" d="{d}"/>')
    return f'<g fill="{INK}">{"".join(out)}</g>'


def hero():
    h = 900
    b = []
    b.append(dots(omega(1192, 402, 740, 14.6), "k"))
    b.append(text("kiban-omega", 64, 92, 40, BIG, -0.02)[0])
    for i, line in enumerate(("Go", "ahead.", "Kill it.")):
        b.append(text(line, 54, 322 + 198 * i, 232, BIG, -0.055)[0])
    b.append(f'<rect y="{h - 118}" width="{W}" height="118" fill="{INK}"/>')
    b.append(text("$ pkill -9 your-app", 64, h - 46, 38, MONO, -0.01, fill=RED)[0])
    b.append(text("5,000,000 keys back in 0.57 s", W - 64, h - 46, 38, MONO, -0.01, "end", PAPER, 'class="b"')[0])
    style = (
        ".k{animation:k 9s infinite}.b{animation:b 9s infinite}"
        "@keyframes k{0%,55%{opacity:1}55.1%,70%{opacity:0}70.1%,to{opacity:1}}"
        "@keyframes b{0%,55%{opacity:1}55.1%,76.6%{opacity:0}76.7%,to{opacity:1}}"
        "@media(prefers-reduced-motion:reduce){.k,.b{animation:none}}"
    )
    save("hero", h, RED, b, "kiban-omega. Go ahead. Kill it. Five million keys back in 0.57 seconds.", style)


def race():
    h, b = 1000, []
    b.append(text("Faster than FASTER.", 60, 168, 146, BIG, -0.05)[0])
    b.append(text("Microsoft Research built FASTER. Both of us saving to disk:", 66, 236, 36, MONO, -0.03)[0])
    rows = [
        ("Mostly reads", 208.3, 63.1),
        ("Half writes", 108.7, 36.0),
        ("Half writes, random keys", 83.4, 16.0),
    ]
    scale, y = 1130 / 208.3, 334
    for name, us, them in rows:
        b.append(text(name, 64, y, 34, BIG, -0.02)[0])
        b.append(f'<rect x="64" y="{y + 18}" width="{us * scale:.0f}" height="76" fill="{RED}"/>')
        b.append(text(f"{us:.0f}M", 84, y + 73, 46, BIG, -0.03)[0])
        b.append(f'<rect x="64" y="{y + 100}" width="{them * scale:.0f}" height="34" fill="{INK}"/>')
        b.append(text(f"{them:.0f}M", 64 + them * scale + 14, y + 128, 30, BIG, -0.02)[0])
        b.append(text(f"{us / them:.1f}×", W - 60, y + 112, 124, BIG, -0.055, "end")[0])
        y += 206
    b.append(f'<rect x="64" y="{h - 78}" width="26" height="26" fill="{RED}"/>')
    _, w = t = text("kiban-omega", 102, h - 55, 34, MONO, -0.03)
    b.append(t[0])
    b.append(f'<rect x="{102 + w + 36:.0f}" y="{h - 78}" width="26" height="26" fill="{INK}"/>')
    b.append(text("FASTER", 102 + w + 74, h - 55, 34, MONO, -0.03)[0])
    b.append(text("ops per second, 8-byte values", W - 64, h - 55, 34, MONO, -0.03, "end")[0])
    save("race", h, PAPER, b, "Operations per second while saving to disk. Mostly reads: kiban-omega 208M, FASTER 63M. Half writes: 109M, 36M. Half writes on random keys: 83M, 16M.")


def saves():
    h, b = 700, []
    b.append(text("A crash costs you", 60, 146, 116, BIG, -0.05, fill=PAPER)[0])
    b.append(text("whatever isn’t saved.", 60, 262, 116, BIG, -0.05, fill=PAPER)[0])
    full = W - 128
    b.append(text("FASTER, saving every second", 64, 372, 38, MONO, -0.03, fill=PAPER)[0])
    b.append(f'<rect x="64" y="394" width="{full}" height="78" fill="{PAPER}"/>')
    b.append(text("kiban-omega, saving every 5 ms", 64, 546, 38, MONO, -0.03, fill=RED)[0])
    b.append(f'<rect x="64" y="568" width="{full * 0.005:.1f}" height="78" fill="{RED}"/>')
    b.append(text("to scale", W - 64, 632, 38, MONO, -0.03, "end", fill=PAPER)[0])
    save("saves", h, INK, b, "Time between saves, to scale. FASTER: one second. kiban-omega: five milliseconds.")


def once():
    h, b = 760, []
    b.append(text("Write it 500 times.", 60, 146, 124, BIG, -0.05)[0])
    b.append(text("Log it once.", 60, 270, 124, BIG, -0.05)[0])
    cols, step = 50, (W - 128 - 20) / 49
    ring, solid = [], ""
    for i in range(500):
        x, y = 74 + i % cols * step, 366 + i // cols * step * 1.12
        if i == 0:
            solid = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="13" fill="{INK}"/>'
        else:
            ring.append(f"M{x - 9:.1f} {y:.1f}a9 9 0 1 0 18 0a9 9 0 1 0-18 0")
    b.append(f'<path d="{"".join(ring)}" fill="none" stroke="{INK}" stroke-width="2.2"/>{solid}')
    save("once", h, RED, b, "Write a key 500 times within one 5 ms window and it is logged once.")


hero(), race(), saves(), once()
