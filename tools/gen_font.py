#!/usr/bin/env python3
# rtl/mlm_font8x16.hex: the screen's built-in ASCII font, GNU Unifont's
# 8x16 glyphs for ' '..'~' (tools/font/unifont), so that ASCII and the
# glyph cache's characters are the one font; glyph 127 (index 95) is a
# solid block, the screen's cursor. 16 rows a glyph, MSB the leftmost
# pixel.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glyphs
F = glyphs.font()
out = []
for c in range(32, 128):
    t = F[c][0] if c < 127 else bytes(0xff if 1 <= r <= 14 else 0 for r in range(16))
    out += ['%02x' % b for b in t]
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'rtl', 'mlm_font8x16.hex'), 'w').write('\n'.join(out) + '\n')
