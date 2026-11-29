#!/usr/bin/env python3
# A long system prompt for sim/soc's test-long: 125 words (one-layer
# Bonsai's small vocabulary makes ~750 tokens of them), or argv[1] words
import random, sys
random.seed(1)
words = ("the board reads a model from the card and answers questions about dogs cats "
         "birds trees rivers mountains music history science and small computers built from logic").split()
print(' '.join(random.choice(words) for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 125)))
