"""Draws the README images. Text becomes outlines, because GitHub does not load fonts in SVGs.

usage: art.py <fonts dir> <out dir>     needs: fonttools numpy scipy, rsvg-convert, magick
fonts (SIL OFL): archivo.ttf from github.com/google/fonts, and Noto Sans CJK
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
ORANGE = "#FF4719"


def load(name, **axes):
    f = TTFont(f"{FONTS}/{name}")
    return instantiateVariableFont(f, axes) if axes else f


REGULAR = load("archivo.ttf", wdth=100, wght=450)
BOLD = load("archivo.ttf", wdth=100, wght=700)
KANJI = TTFont("/usr/share/fonts/noto-cjk/NotoSansCJK-Black.ttc", fontNumber=0)


def text(s, x, y, size, font=REGULAR, track=0.0, anchor="start", fill="#000"):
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
    return f'<path fill="{fill}" d="{pen.getCommands()}"/>', width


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


def save(name, w, h, body, title):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">'
        f'<title>{title}</title>{"".join(body)}</svg>\n'
    )
    open(f"{OUT}/{name}.svg", "w").write(svg)
    print(name, f"{len(svg) / 1024:.0f} KB")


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


def logo():
    d = "".join(
        f"M{x - r:.1f} {y:.1f}a{r:.1f} {r:.1f} 0 1 0 {2 * r:.1f} 0a{r:.1f} {r:.1f} 0 1 0 {-2 * r:.1f} 0"
        for y, row in omega(128, 128, 250, 7.4)
        for x, r in row
    )
    save("logo", 256, 256, [f'<path fill="{ORANGE}" d="{d}"/>'], "kiban-omega")


def chart(theme, ink, quiet):
    rows = [
        ("kiban-omega, sync every 5 ms", 259.1, ORANGE, BOLD),
        ("FASTER, memory only", 128.3, quiet, REGULAR),
        ("FASTER, checkpoint every 1 s", 75.3, quiet, REGULAR),
        ("Tsavorite, memory only", 56.7, quiet, REGULAR),
        ("Tsavorite, checkpoint every 1 s", 53.7, quiet, REGULAR),
    ]
    b, left, scale = [], 262, 420 / 259.1
    for i, (name, mops, color, font) in enumerate(rows):
        y = 12 + i * 38
        b.append(text(name, left - 14, y + 18, 15.5, font, 0, "end", ink)[0])
        b.append(f'<rect x="{left}" y="{y}" width="{mops * scale:.1f}" height="25" fill="{color}"/>')
        b.append(text(f"{mops:.0f}M", left + mops * scale + 9, y + 18, 15.5, font, 0, "start", ink)[0])
    save(f"bench-{theme}", 760, 202, b, "Operations per second with 5% writes. kiban-omega syncing every 5 ms: 259 million. FASTER in memory only: 128 million. FASTER with a checkpoint every second: 75 million. Tsavorite in memory only: 57 million. Tsavorite with a checkpoint every second: 54 million.")


logo()
chart("light", "#1F2328", "#AFB8C1")
chart("dark", "#E6EDF3", "#4B535D")
