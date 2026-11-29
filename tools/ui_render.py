#!/usr/bin/env python3
# machllm: the screen from sim/soc's ui_ram.bin (cells, glyph cache,
# ROWBG) drawn as rtl/mlm_ui.v draws it: ui_render.py ui_ram.bin out.png
import struct, sys
from PIL import Image
d = open(sys.argv[1], 'rb').read()
cells = struct.unpack_from('<2048I', d, 0)
gram = struct.unpack_from('<2048I', d, 8192)
rowbg, = struct.unpack_from('<I', d, 16384)
font = [int(l, 16) for l in open('rtl/mlm_font8x16.hex') if l.strip()]
pal = [(0xe8, 0xe6, 0xdf), (0x7f, 0xc8, 0xf8), (0xf2, 0xb8, 0x4b), (0x8a, 0x8f, 0x98)]
im = Image.new('RGB', (640, 400))
px = im.load()
for r in range(25):
    for c in range(80):
        v = cells[r * 80 + c]; g = v & 1023; col = (v >> 10) & 3
        for y in range(16):
            if g >= 128: bits = (gram[(g - 128) * 4 + y // 4] >> (8 * (y & 3))) & 255
            elif g >= 32: bits = font[(g - 32) * 16 + y]
            else: bits = 0
            for x in range(8):
                bg = (0x1c, 0x22, 0x2b) if (rowbg >> r) & 1 else (0x0e, 0x11, 0x16)
                px[c * 8 + x, r * 16 + y] = pal[col] if (bits >> (7 - x)) & 1 else bg
im.save(sys.argv[2])
