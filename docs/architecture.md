# Architecture

![machllm architecture](img/architecture.svg)

```
 CLK_48 -> PLL: DDR3 edge clock 180 MHz, memory side 90 MHz, CPU 54 MHz

 CPU side (54 MHz)                         memory side (90 MHz)
 zeitlos32ps --+-- RAM 96 KB ====== second port ======+-- ENGINE: copy-out, packer
 (RV32IM)      |   (vector unit)                      +-- DMA unit: stream reads,
               +-- SYSCTL                             |   block writes, byte stores
               +-- UART (1M 8N1, 2 KB receive FIFO)   |
               +-- vector unit                        +-- ENGINE + GLU unit -- sq/sd: stream ----+
               +-- screen + keyboard                  +-- SD host (4-bit) --- wq: block writes --+--> mlm_ddr3
               |   (25.2 / 126 / 12 MHz)              +-- DDR3 registers (training)              |   (controller
               +-- read line (16 B) <== handshake ==> +-- MAIN 512 MB (CPU word path) -----------+    + PHY)
```

The memory side (DDR3 controller and PHY, engine, GLU unit, SD host)
runs on the DDR3 system clock; the CPU, its RAM, the vector unit, UART
and SYSCTL on a second PLL output. Register and main-memory accesses
cross one at a time through a handshake in `rtl/mlm_soc.v`; the bulk
data crosses through the CPU RAM's second port, which runs on the
memory clock: the engine's copy-out writes results straight into the
RAM, its packer reads the int32 vector it MX-packs into the engine's
input from the RAM, and the DMA unit (`rtl/mlm_dma.v`) streams main
memory into the RAM (cache scales, norm weights, RoPE rows, layer
descriptors) and writes the KV cache from it. The CPU only starts them
and waits. Builds: `make MEM_MHZ=90` (DDR3 at 180, CPU 54: the fast
build), `make MEM_MHZ=75` (DDR3 at 150, CPU 50), plain `make` (one
domain, 48 MHz). See [usage.md](usage.md).

## Memory map (`rtl/mlm_soc.v`)

| Address | | |
|---|---|---|
| 0x0000_0000 | RAM | 96 KB block RAM, initialised with the firmware |
| 0x4000_0000 | MAIN | 512 MB DDR3; the model image at offset 0 |
| 0x7000_0000 | SYSCTL | +0 LED, +4 ID "MLLM", +8 build, +12 bit 0: the CPU's read line on (`:k`) |
| 0x7000_0700 | DDR3 | STATUS, TUNE, CTRL (Zeitlos's; CTRL[5:4] = stream gap) |
| 0x7100_0000 | UART | +0 data, +4 status, +8 divisor |
| 0x7200_0000 | SD | see [sd.md](sd.md) |
| 0x7300_0000 | VU | vector unit, see [vu.md](vu.md) |
| 0x7600_0000 | UI | the screen's 2,000 cells, ID "UI02", ROWBG, the keyboard, the glyph cache's GADR/GDAT (`rtl/mlm_ui.v`; `UI=1`) |
| 0x8000_0000 | ENGINE | see [engine.md](engine.md) |
| 0x8100_0000 | DMA | main memory <-> RAM, see [memory.md](memory.md) |

The CPU's port takes a request every cycle for the RAM (answer the
next cycle), and for main-memory reads that
fall in the last line read (16 bytes, kept on the CPU side when
SYSCTL+12 is set); it holds the port for every other target until it
answers (~20 CPU cycles across the crossing).

## Who does what

| Work | Where |
|---|---|
| matrix x vector: every weight (1-bit), attention scores and attention x V (8-bit cache) | engine |
| SwiGLU (SiLU x up, packed into the engine's next input) | engine's GLU unit |
| packing vectors into the engine's input (MX format), results into the RAM | engine (packer, copy-out) |
| RMSNorm, QK-norm, RoPE, residual adds, KV-cache quantisation, softmax | vector unit ([vu.md](vu.md)) |
| main memory <-> RAM: scales, norm weights, KV-cache writes | DMA unit |
| card writes (the system prompt): the data lines by hand | CPU through the SD host's MANUAL register |
| sequencing, scalar maths (reciprocals, square roots), top-k and sampling | CPU (`fw/common/mlm_model.c`) |
| tokenizer, chat template, console | CPU |
| loading the model | SD host, straight into DDR3 |

## Attention and the context

A conversation holds up to 2,048 positions (the image's RoPE table and
the firmware's limit; `:ctx`). The KV cache is 8-bit in main memory
(Bonsai: ~59 KB a position, 120 MB for 2,048). Each query head's scores
come from one engine run over all positions into an output bank (up to
4,096 rows), then the vector unit turns them into softmax weights with
the V scales folded in, and a second run multiplies V^T by them.

The CPU's RAM holds the scores and the K and V scales for 640 positions
(in the scratch area after q: k and v are in the cache by then, and the
norm weights are not needed). Up to 640 positions are attended in one
piece, heads overlapped with the engine; beyond that in pieces of 512
(`attend_long` in `fw/common/mlm_model.c`; a multiple of 256, so that
each piece of a V row starts on a 16-byte boundary as the engine
streams it): head by head, the largest score over all pieces first,
then per piece the weights and a V run, the pieces' results added with
their exponents aligned. On the PC the pieces give the same tokens and
logits as one piece over 1,100 positions (`ref/mlm_run -ach`, and a
build with one piece of 2,048; the PC reference stops on an engine run
that is not 16-byte aligned); the whole-SOC simulation matches the PC at
631 (one piece) and 812 (pieces).

Time grows with the position: the engine reads each position's K and V
rows once per query head (two per KV head for Bonsai), and the vector
unit and the CPU touch each score a few times. Measured on the SOC
simulation (one Bonsai layer, the boards' clocks; 54 MHz CPU cycles a
position and layer): 380 in one piece, 680 in pieces (no overlap with
the engine, the scores scaled twice, the scales read per query head).
For the whole model:

| position | a token | tokens/s |
|---|---|---|
| near the start | 0.47 s | 2.2 |
| 512 | 0.57 s | 1.8 |
| 1,024 | 0.83 s | 1.2 |
| 2,048 | 1.19 s | 0.8 |

## Resources (Sergei ML2, LFE5U-45F)

`make MEM_MHZ=90` with the screen and keyboard (the default, `UI=1`):

| | Used | Of | |
|---|---|---|---|
| LUT4 (TRELLIS_COMB) | 34,952 | 43,848 | 79% |
| flip-flops (TRELLIS_FF) | 17,221 | 43,848 | 39% |
| block RAM (DP16KD) | 106 | 108 | 98% |
| multipliers (MULT18X18D) | 40 | 72 | 55% |

Timing (Sergei ML2 seed 2, Mozart ML2 seed 3):

| | memory side (90.0 needed) | CPU (54.0) | pixel clock (25.2) |
|---|---|---|---|
| Sergei ML2 | 94.1 MHz | 55.3 | 58.1 |
| Mozart ML2 | 93.7 MHz | 56.2 | 71.1 |

The CPU's two slowest paths are structural: a load from the main RAM
into the CPU's late result, and the vector unit's writes into it, both
across the whole chip (the RAM's 48 block RAMs fill nearly every block
RAM site). The fix would be a cycle more on loads and on the vector
unit's RAM accesses; 54 MHz with ~3-4% margin was chosen instead (60
reaches ~57).

For timing, at the same latency and bit-exact in every simulation:

- the main RAM is 16 slices of 2 bits (each 24,576 x 2 is three block
  RAMs in their 8192 x 2 mode), so a read chooses among 3 blocks, not 24
  (`rtl/mlm_soc.v`; each slice loads FW.hex.a .. .p, `tools/hexslice.py`;
  ecpbram matches the slices as before); the engine's output RAM is 32
  slices of 8192 x 2, one block each, with no read multiplexer;
- the multipliers take their operands straight from the registers that
  hold them and register their products twice (`mlm_mul18s`/`mlm_mul16r`
  PI 0, PO 2): the DSP blocks sit far from the logic, and each long
  route gets a cycle of its own; the GLU's table product is t1 gf - t0 gf
  from two DSPs with their own operand registers;
- the vector unit's 34 x 34 product and the CPU's fast multiply
  (`rtl/fork/zeitlos32_muldiv_lean.v`, a fork of Zeitlos's; `sim/muldiv`
  checks it against the original) register four 17 x 17 partial products
  as they leave the DSPs and add them in the next step;
- the DMA unit's end-of-row and end-of-loop comparisons, the vector
  unit's `split` and the packer's block bit length are registered.

Block RAM: firmware RAM 48 (both of its ports used: the CPU's and the
memory side's), the engine's output memory, input memory (16 narrow
banks), the sigmoid table, the controller and SD buffers. Block RAM is the scarce resource
now. The screen and keyboard (`UI=1`) take six: the 80 x 25 cells (12
bits each: a 10-bit glyph and a 2-bit colour) two, the glyph cache
(512 tiles of 8x16, written by the CPU) four; the ASCII font and the
USB core's ROM are in logic. They add
~2,000 LUTs and two clocks (a second PLL for 25.2 / 126 MHz; 12 MHz for
USB from the first), and nothing to the memory side.

The multipliers (`rtl/mlm_mul18s.v`, `rtl/mlm_mul16r.v`) are plain
Verilog that Yosys maps to DSP blocks without their own registers;
operands and products are registered in the fabric. Instantiating
MULT18X18D with the block's registers gave all-zero products on the
board (bonsai-v1 to v4) while every simulation passed.

## Files

| | |
|---|---|
| `rtl/mlm_soc.v` | the system |
| `rtl/mlm_engine.v` | matrix-vector engine and GLU unit |
| `rtl/mlm_vu.v` | vector unit |
| `rtl/mlm_ui.v`, `rtl/mlm_font8x16.hex`, `rtl/mlm_hid_rom.v`, `rtl/mem/mlm_vpll.v` | screen (text mode, TMDS; ASCII in GNU Unifont, `tools/gen_font.py`) and keyboard (nand2mario's usb_hid_host from Zeitlos's `rtl/ext`) |
| `rtl/mlm_mul18s.v`, `rtl/mlm_mul16r.v` | DSP multipliers (signed 18x18, unsigned 16x16) |
| `rtl/mem/mlm_ddr3.v`, `mlm_ddr3_ctrl.v` | DDR3 (forked from Zeitlos) |
| `rtl/mem/mlm_ddr3_clk.v`, `mlm_pll.v` | DDR3 clocking (Zeitlos's, with the clock as a parameter) |
| `rtl/sd/mlm_sd.v` | SD host |
| `rtl/mlm_uart.v` | serial port |
| `boards/sergei_ml2/` | top level and pin file |
| `ext/zeitlos` | Zeitlos (pinned): CPU, DDR3 PHY and clocking |
| `fw/` | firmware; `fw/common/` is shared with `ref/` and the simulations |
| `ref/` | PC reference engine and comparison tools |
| `tools/` | converter (GGUF, llama2.c, HF), GGUF reader and float reference, synthetic models, card helper, timing and ecpbram helpers |
| `sim/` | simulations, see [testing.md](testing.md) |
