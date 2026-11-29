#!/usr/bin/env python3
# A chat turn: the answer the firmware printed (after its "(reading N
# tokens) ...." line) must be mlm_run -chat's (after the template's
# assistant turn and an empty reasoning block). Compared as bytes, with
# control characters dropped and white space evened out, as the
# firmware's console does.
import sys, re
got = open(sys.argv[1], 'rb').read()
want = open(sys.argv[2], 'rb').read()
i = got.rfind(b'(reading ')
g = got[i:] if i >= 0 else b''
g = g[g.find(b'\n') + 1:].split(b'\n[')[0]
a = b'<|im_start|>assistant\n'
w = want[want.rfind(a) + len(a):]
w = w.replace(b'<think>\n\n</think>\n\n', b'', 1).split(b'<|im_end|>')[0]
def norm(s):
    s = bytes(c for c in s if (c >= 32 and c != 127) or c in b'\n')
    return re.sub(rb'\s+', b' ', s).strip()
g, w = norm(g), norm(w)
if g == w and w:
    print('PASS: the chat answer on the SOC is mlm_run\'s (%d bytes)' % len(w))
    sys.exit(0)
print('FAIL\n got: %r\nwant: %r' % (g[:200], w[:200]))
sys.exit(1)
