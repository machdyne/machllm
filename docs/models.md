# Models

The system is built for **1-bit weights**: Bonsai 1.7B by PrismML
(Apache-2.0), a Qwen3-1.7B-layout model trained for 1-bit weights and
published as GGUF `Q1_0`. 4- and 8-bit weight models were dropped on
2026-11-26 for it (the engine's 8-bit mode remains, for the KV cache).

## Bonsai 1.7B

```
python3 tools/mlm_convert.py gguf Bonsai-1.7B-Q1_0.gguf build/models/bonsai.mlm   # 244 MB, a few minutes
./ref/mlm_run build/models/bonsai.mlm -i "The capital of France is" -n 16 -t 0
python3 tools/gguf_ref.py Bonsai-1.7B-Q1_0.gguf "ids"      # float forward pass of the GGUF
tools/mkcard.sh /media/you/CARD build/models/bonsai.mlm
```

The GGUF is the ~248 MB file Ollama downloads for
`hf.co/prism-ml/Bonsai-1.7B-gguf:Q1_0` (in `~/.ollama/models/blobs`).
The import is exact: GGUF `Q1_0` keeps one FP16 scale per 128 weights
and a sign bit per weight, and the `.mlm` format stores the same signs
with the scale as a 16-bit multiplier and one exponent per tensor
([format.md](format.md)). YaRN RoPE (factor 4 over 8,192 positions) is
folded into the RoPE table as llama.cpp does.

`mlm_run` produces **exactly** what the board computes (same code, same
engine specification), at a few tokens a second on a PC. If a model is
wrong there, it will be wrong on the board; if it is right there and
wrong on the board, it is a hardware problem.

| | |
|---|---|
| layout | dim 2048, FFN 6144, 28 layers, 16 query / 8 KV heads of 128, QK-norm, tied head, vocabulary 151,669 |
| vocabulary in the image | 139,719 of 151,669 tokens (below) |
| image | 244 MB (weights ~240 MB read per token, the glyph table 1.9 MB) + caches for 2,048 positions (120 MB) |
| check | same top-5 next tokens as the float pass of the GGUF, logits within ~1% |
| sampling (firmware default) | temperature 0.5, top-k 20, top-p 0.85, as PrismML recommends; `:temp 0` for greedy |

## What the screen shows, and the vocabulary

The screen draws ASCII from its own font and every other character
from a **glyph cache** (`rtl/mlm_ui.v`, `fw/ui.c`): the image carries a
table of GNU Unifont glyphs (8x16, and 16x16 for wide characters; 49,012
glyphs, 1.9 MB), and a character's tiles go into one of 512 on-chip
slots when it is first shown. Shown: Latin with accents, Greek,
Cyrillic, Chinese, Japanese, Korean, punctuation, mathematics (π, ∑,
≤ ...), arrows, box drawing, symbols and emoji (monochrome; a skin tone
or a joined sequence shows as its parts). Not shown ("?"): the scripts
that need shaping, combining or right-to-left order (Arabic, Hebrew,
Indic, Thai, ...). ASCII is Unifont too (the screen's built-in font,
`tools/gen_font.py`), so all text is one font. If a screenful of different ideographs needs more than 512 tiles,
the conversation's oldest rows go blank early.

By default the converter keeps only the tokens of characters shown:
every special token, the 256 single bytes, every token whose text is
all shown characters, and every token a BPE merge needs on the way to
one of those (so such text encodes exactly as with the whole
vocabulary). For Bonsai that is 139,719 of 151,669 tokens (image 244 MB
with the glyph table).

The kept tokens come in two parts: first the **core** (100,665 for
Bonsai: English, accented Latin, punctuation, symbols, emoji), then
Chinese, Japanese, Korean, Cyrillic and Greek. The output head reads
every row for every token, so the firmware scans only the core rows
until a conversation needs more: a question with such a character, or
one naming such a language ("in Chinese", "Russian", "hiragana", ...),
switches the conversation to the whole head (~11 MB more read a token,
~0.017 s). English answers are therefore as fast as before the glyph
cache, and greedy answers with the core head are word for word those of
the earlier image that kept only the core (`ref/mlm_run -core`).
`:vocab all` always scans everything, `:vocab auto` is the default. The model cannot pick a token it could not show;
it can still spell a character byte by byte, and the glyph table holds
every glyph of the shown ranges for that. `--vocab all` keeps every
token; `--no-glyphs` leaves the glyph table out (the screen then shows
ASCII and "?").

In a 16-question test (`tools/qa_set.txt`) Bonsai answered in Chinese,
Japanese and Korean usefully but not reliably, and in Russian and Greek
fluently but wrongly: the model's knowledge outside English is thin at
this size.

## Other models

`tools/mlm_convert.py` also reads llama2.c checkpoints (`llama2c`) and
Hugging Face directories (`hf`, model_type llama, mistral without
sliding windows, or qwen3) and makes their weights 1-bit (sign x mean
|w| per group of 128). That keeps every path testable with small
models (the simulations use it), but a model **not trained** for 1-bit
weights loses most of its quality that way. Useful models for this
system are ones published with 1-bit (`Q1_0`) GGUF weights in a
supported layout.

The firmware checks the model's sizes when loading (dim <= 2048,
heads <= 32, head_dim <= 256, the FFN in at most two pieces of 3,072,
context <= 2048); it does not yet refuse a 4- or 8-bit image, which then
loads and produces nonsense (the old `QWEN06ML.MLM`, for one).

Larger 1-bit Bonsai models exist (4B, 8B), but the 4B one does not
leave room in 512 MB for the image plus its caches at a useful context,
and per token it would read about twice the data: ~0.5 tokens/s at
best on this board.

## Quality checks done so far

- Bonsai 1.7B, PC reference against `tools/gguf_ref.py` (float, the
  GGUF's own weights): same top-5 in order, logits within ~1%; greedy
  "The capital of France is" -> "Paris, and the capital of Spain is
  Madrid. ..."
- The whole Bonsai model on the simulated SOC (`sim/soc`, the image
  loaded directly): "Hi" in the chat template -> "Hello! I ...".
- Earlier (4/8-bit, synthetic weights): stories15M shape against
  llama2.c `run.c`, Qwen3 shape against transformers' semantics; see
  [arithmetic.md](arithmetic.md).
