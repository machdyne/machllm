# SD card

`rtl/sd/mlm_sd.v` drives the card in **native mode** with a 4-bit data
bus and writes what it reads straight into DDR3. `fw/common/sd.c` has
the protocol, a FAT16/FAT32 reader, and the writes the system prompt
needs (`:sp`: a block at a time, one file rewritten). Zeitlos, Mach86 and machboot use
the card in SPI mode (kboot loads at about 0.5 MB/s); a 300 MB model
would take ten minutes that way.

## Pins (Sergei ML2)

| Signal | Ball | SPI name in Zeitlos |
|---|---|---|
| CLK | L1 | SD_SCK |
| CMD | L4 | SD_MOSI |
| DAT0 | L3 | SD_MISO |
| DAT1 | T2 | SD_D1 |
| DAT2 | T3 | SD_D2 |
| DAT3 | L2 | SD_SS |

All pulled up in the pin file. The data lines are driven only while a
block is written (DAT3 too then: it is never driven at CMD0, where low
would select SPI mode). Mozart ML2's DAT1/DAT2 balls are not in
Zeitlos's pin file yet.

## The host

Two engines, driven by the CPU:

- **CMD**: sends a command with its CRC7; receives a 48-bit (CRC7
  checked) or 136-bit response; optionally waits for busy on DAT0.
- **DAT**: armed before CMD17/CMD18; receives N blocks on DAT0 or
  DAT0-3, checks each line's CRC16, assembles 16-byte blocks and queues
  them for the DDR3 controller's block-write port. The clock stops while
  the queue is full (the card waits).
- **MANUAL** (register 12) for writes: the CPU drives SCK and DAT3-0 by
  hand and reads them back. `sd_write()` sends CMD24 through the CMD
  engine, then the block a clock at a time (start bit, 1,024 nibbles or
  4,096 bits, each line's CRC16, end bit), clocks in the card's CRC
  status token and waits out its busy. About 1 ms a block: the system
  prompt is a few blocks. A default-speed card takes any clock rate, so
  the hand-made clock needs no timing.

SCK = the CPU's clock / (2 (DIV + 1)): 400 kHz for identification, and
for data the fastest at most 25 MHz (default speed). DIV bit 7 makes the
high half one cycle shorter, for odd periods: 2 DIV + 1 cycles (with the
CPU at 54 MHz, three cycles: 18 MHz; 24 MHz at 48). The low half stays
the long one: the card's output (at most 14 ns after the falling edge)
settles in it, and the host changes CMD after a falling edge and samples
at rising edges (default-speed mode).

Registers (0x7200_0000, word offsets): 0 DIV, 1 ARG, 2 CMD (start:
index, response type, busy, no-CRC), 3 STATUS, 4-7 RESP, 8 DADDR,
9 DBLOCKS (arm: count, 4-bit), 10 DDONE, 11 IDLE (N clocks with CMD
high).

## The driver

`sd_init()`: 80 idle clocks, CMD0, CMD8, ACMD41 until ready (SDHC when
CCS), CMD2, CMD3, CMD7, ACMD6 (4-bit), CMD16 for SDSC, then the data clock.
`sd_read()`: CMD17 or CMD18 + CMD12 per run of up to 65535 blocks.
`fat_mount()` finds the first FAT partition (or a superfloppy),
`fat_list()` walks the root directory (8.3 names), `fat_dir()` finds a
subdirectory by its path (`sys/machllm`) and `fat_list_dir()` lists it, `fat_load()` follows
the cluster chain and reads **contiguous runs** with one multi-block
read each. `sd_write()` writes one block; `fat_write()` makes a file in
a directory hold new contents: its own clusters reused, more allocated
(first free ones) or the rest freed, every FAT copy updated, the entry
created if there is none, then FAT32's free count and next-free hint.

## Measured (simulation)

C++ card model (`sim/sd/sdcard_model.h`: SDHC, native mode, CRCs both
ways, R1b busy after the response) with a FAT32 image made by
`mkfs.fat` and `mcopy`:

| | |
|---|---|
| 2.2 MB file through the SD host and the DDR3 block-write port (sim/sd) | 11.67 MB/s, file intact |
| the same with the three-cycle period (`TB_SD_DIV=0x81`) | 13.6M cycles: 8.8 MB/s at 54 MHz |
| 2.5 MB model loaded by the firmware in the whole-SOC simulation | 10.75 MB/s |
| `fat_write()` (sim/sd `test-write`): a file created in `sys/machllm`, grown to 8 clusters, shrunk, emptied, grown; FAT16 with 4 KB clusters, a PC's file rewritten; a 1-bit bus | each image clean in `fsck.fat -n`, the file as written, its neighbour intact; ~5k cycles a block |
| `:sp TEXT` on the whole SOC (sim/soc `test-spw`) | the card clean in `fsck.fat -n`, `sp.txt` as typed |

On the board (90 MHz build, 24 MHz SD clock): Bonsai's 246 MB load in
about 21 s, 11.9 MB/s. If reads fail, the firmware retries the piece
and drops the SD clock (a three-cycle period goes to four, then
longer); one 75 MHz build did so. With the CPU at 54 MHz the SD clock is
18 MHz: Bonsai's 230 MB image loads in 26.4 s (8.7 MB/s, measured).

## Not done yet

- **High Speed** (CMD6 switch, 50 MHz class): needs SCK at the system
  clock (an ODDR clock output) and sampling with less than a cycle of
  margin; about 2x. 
- Long file names (use 8.3 names; `tools/mkcard.sh` makes them). A
  file the board creates gets a short entry only (shown in lower case).
- Writes beyond one file: `fat_write()` rewrites a file in an existing
  directory (no new directories, no growing a full directory).
