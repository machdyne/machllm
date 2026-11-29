#!/usr/bin/env python3
# machllm
# Copyright (c) 2026 Lone Dynamics Corporation. All rights reserved.
#
# glyphs: GNU Unifont (tools/font/unifont: 8x16 and 16x16 bitmaps,
# dual-licensed OFL 1.1 / GPL-2+ with the font embedding exception) for
# the screen's glyph cache, and the set of characters machllm shows.
#
#   glyphs.py tbhdr OUT.h CHARS   tiles for sim/ui's testbench
#   glyphs.py attach IMAGE.mlm    the current glyph table into an image (replaced
#                                 in place, or appended to one without)
#
# A glyph is a list of 8x16 tiles of 16 bytes each (one byte a row, the
# leftmost pixel the MSB): one tile narrow, two (left, right) wide.

import lzma, os, sys, unicodedata

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'font', 'unifont')
FILES = ('unifont-16.0.02.hex.xz', 'unifont_upper-16.0.02.hex.xz')

_font = None

def font():
    """codepoint -> list of tiles"""
    global _font
    if _font is None:
        _font = {}
        for f in FILES:
            with lzma.open(os.path.join(HERE, f), 'rt') as fh:
                for line in fh:
                    cp, hx = line.strip().split(':')
                    b = bytes.fromhex(hx)
                    if len(b) == 16:
                        _font[int(cp, 16)] = [b]
                    elif len(b) == 32:
                        _font[int(cp, 16)] = [b[0::2], b[1::2]]
    return _font

# Characters drawn with no width: joiners, variation selectors, emoji
# skin-tone modifiers (the emoji shows without its tone), tags (flag
# sequences) and the combining marks of the scripts shown (the base
# letter shows without its mark; text is mostly precomposed).
def zero_width(cp):
    if cp in (0x200b, 0x200c, 0x200d, 0x2060, 0xfeff): return True
    if 0xfe00 <= cp <= 0xfe0f or 0x1f3fb <= cp <= 0x1f3ff or 0xe0020 <= cp <= 0xe007f: return True
    if 0x300 <= cp <= 0x36f or 0x1ab0 <= cp <= 0x1aff or 0x1dc0 <= cp <= 0x1dff: return True
    if 0x20d0 <= cp <= 0x20ff or 0x3099 <= cp <= 0x309a or 0xfe20 <= cp <= 0xfe2f: return True
    return False

# The scripts and symbols machllm shows: Latin, Greek, Cyrillic, Chinese,
# Japanese, Korean, punctuation, mathematics, arrows, box drawing,
# symbols and emoji. Left out: the scripts that need shaping, combining
# or right-to-left order (Arabic, Hebrew, Indic, Thai, ...).
RANGES = (
    (0x0020, 0x024f),   # Latin, Latin-1, Latin Extended-A/B
    (0x0250, 0x02ff),   # IPA, spacing modifiers
    (0x0370, 0x03ff),   # Greek and Coptic
    (0x0400, 0x052f),   # Cyrillic (+ supplement)
    (0x1e00, 0x1fff),   # Latin Extended Additional, Greek Extended
    (0x2000, 0x2bff),   # punctuation, super/subscripts, currency, letterlike,
                        # number forms, arrows, mathematics, technical, box,
                        # blocks, shapes, symbols, dingbats, more arrows
    (0x2e80, 0x2fdf),   # CJK radicals, Kangxi radicals
    (0x3000, 0x31ff),   # CJK symbols, kana, bopomofo, Hangul jamo, ...
    (0x3200, 0x33ff),   # enclosed CJK, CJK compatibility
    (0x3400, 0x4dbf),   # CJK Extension A
    (0x4dc0, 0x4dff),   # hexagrams
    (0x4e00, 0x9fff),   # CJK ideographs
    (0xac00, 0xd7af),   # Hangul syllables
    (0xf900, 0xfaff),   # CJK compatibility ideographs
    (0xfe10, 0xfe1f),   # vertical forms
    (0xfe30, 0xfe6f),   # CJK compatibility forms, small forms
    (0xff00, 0xffef),   # halfwidth and fullwidth forms
    (0xfffd, 0xfffd),   # replacement character
    (0x1d400, 0x1d7ff), # mathematical alphanumerics
    (0x1f000, 0x1faff), # mahjong, cards, enclosed, emoji, symbols, pictographs
)

def in_ranges(cp):
    for a, b in RANGES:
        if a <= cp <= b: return True
    return False

def shown(cp):
    """drawn by machllm: ASCII, or a glyph in the ranges, or of no width"""
    if 0x20 <= cp < 0x7f or cp in (0x09, 0x0a): return True
    if zero_width(cp): return True
    if unicodedata.category(chr(cp)) in ('Cc', 'Cs', 'Co', 'Cn'): return False
    return in_ranges(cp) and cp in font()

def table(cps):
    """the image's glyph block for the characters cps (ASCII and those
    of no width left out): u32 n, then n entries of {u32 cp | wide << 31,
    u32 offset of its tiles from the block's start}, by codepoint, then
    the tiles (16 bytes each)"""
    import struct
    F = font()
    cps = sorted(c for c in set(cps) if c >= 0x7f and not zero_width(c) and c in F and in_ranges(c))
    hdr = 4 + 8 * len(cps)
    ents, tiles, off = [], [], hdr
    for c in cps:
        t = F[c]
        ents.append(struct.pack('<II', c | ((len(t) == 2) << 31), off))
        for x in t: tiles.append(x); off += 16
    return struct.pack('<I', len(cps)) + b''.join(ents) + b''.join(tiles), len(cps)

def attach(path):
    """the current glyph table into an image: in place of the one it has
    (when of the same size: an image converted with an earlier table),
    else appended (an image without one, for tests)"""
    import struct
    d = bytearray(open(path, 'rb').read())
    blk, n = table([c for c in font() if in_ranges(c)])
    off0, n0 = struct.unpack_from('<II', d, 192)
    if off0 and n0 == n and off0 + len(blk) <= len(d):
        d[off0:off0 + len(blk)] = blk
        open(path, 'wb').write(d)
        return n
    while len(d) % 16: d.append(0)
    off = len(d)
    d += blk
    while len(d) % 16: d.append(0)
    struct.pack_into('<I', d, 88, len(d))           # file_size
    struct.pack_into('<II', d, 192, off, n)         # glyph_off, glyph_n
    open(path, 'wb').write(d)
    return n

if __name__ == '__main__':
    if sys.argv[1] == 'attach':
        print('%d glyphs attached to %s' % (attach(sys.argv[2]), sys.argv[2]))
    elif sys.argv[1] == 'tbhdr':
        out, chars = sys.argv[2], sys.argv[3]
        F = font()
        with open(out, 'w') as f:
            f.write('// generated by tools/glyphs.py tbhdr: Unifont tiles for the test\n')
            f.write('static const struct { unsigned cp; int n; unsigned char t[2][16]; } tb_glyphs[] = {\n')
            for ch in chars:
                t = F[ord(ch)]
                f.write('  {0x%x, %d, {%s}},\n' % (ord(ch), len(t), ', '.join('{' + ','.join('0x%02x' % b for b in x) + '}' for x in t)))
            f.write('};\n')
