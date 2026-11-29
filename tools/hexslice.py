#!/usr/bin/env python3
# machllm: a 32-bit-word hex file (the firmware, or the RAM's random
# contents) as the 16 two-bit slices rtl/mlm_soc.v's RAM loads:
# FILE.a = bits 1:0 of every word, FILE.b = bits 3:2, ... FILE.p = 31:30
import sys
src = sys.argv[1]
words = [int(l, 16) for l in open(src) if l.strip()]
for s in range(16):
    with open('%s.%s' % (src, chr(97 + s)), 'w') as f:
        f.write('\n'.join('%x' % ((w >> (2 * s)) & 3) for w in words) + '\n')
