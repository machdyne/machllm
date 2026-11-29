/*
 * machllm
 * Copyright (c) 2025 Lone Dynamics Corporation. All rights reserved.
 *
 * The memory map of rtl/mlm_soc.v.
 */
#ifndef HW_H
#define HW_H
#include <stdint.h>
#define REG(a) (*(volatile uint32_t *)(a))

#define MAIN_BASE   0x40000000u
#define MAIN_SIZE   (512u << 20)
/* main memory's top 4 MB are the firmware's: from FW_SCRATCH the glyph
 * cache's bookkeeping (200 KB) and the prompt's token buffers (FW_TOKS),
 * from 0x1ff00000 the SD card's buffers; models and their caches end
 * below FW_SCRATCH */
#define FW_SCRATCH  0x1fc00000u
#define FW_TOKS     (FW_SCRATCH + 0x40000u)
#define FW_LINE     (FW_TOKS + 0x30000u)    /* the line editor's line (512 B) */

#define LED         REG(0x70000000)
#define SYS_ID      REG(0x70000004)
#define SYS_BUILD   REG(0x70000008)
#define SYS_LINE    REG(0x7000000c)  /* bit 0: keep main memory's last read line (rtl/mlm_soc.v) */
#define SYS_RECONFIG REG(0x70000010) /* write the key: PROGRAMN low, the FPGA reloads (machboot) */
#define RECONFIG_KEY 0x5a524254u     /* "ZRBT", as Zeitlos */

#define DDR3_STATUS REG(0x70000700)
#define DDR3_TUNE   REG(0x70000704)
#define DDR3_CTRL   REG(0x70000708)

#define UART_DATA   REG(0x71000000)
#define UART_STATUS REG(0x71000004)
#define UART_DIV    REG(0x71000008)

/* system clock, MHz (the Makefile's SYS_MHZ); the DDR3 clock is twice this */
#ifndef SYS_MHZ
#define SYS_MHZ 48
#endif
/* the memory side's clock (DDR3 / 2; the SD host runs on it): the same
 * as SYS_MHZ unless the SOC has two clock domains */
#ifndef MEM_MHZ
#define MEM_MHZ SYS_MHZ
#endif
/* the SD host runs on the CPU's clock (in every build); its data clock
 * = SYS_MHZ / SD_PERIOD(div), at most 25 MHz (default speed): div + 1
 * cycles low and as many high, one fewer high with bit 7 (odd periods:
 * 60 MHz / 3 = 20 MHz) */
#define SD_PERIOD(d) (((d) & 0x80) ? 2u * ((d) & 0x7f) + 1u : 2u * ((d) + 1u))
#define SD_FAST_CYC ((SYS_MHZ + 24) / 25)
#define SD_FAST_DIV ((SD_FAST_CYC & 1) && SD_FAST_CYC > 1 ? 0x80 | (SD_FAST_CYC >> 1) : (SD_FAST_CYC + 1) / 2 - 1)

#define SD_BASE     0x72000000u

#define ENG_BASE    0x80000000u
#define ENG_ADDR    REG(0x80004000)
#define ENG_STRIDE  REG(0x80004004)
#define ENG_ROWS    REG(0x80004008)
#define ENG_GROUPS  REG(0x8000400c)
#define ENG_QBITS   REG(0x80004010)
#define ENG_CTRL    REG(0x80004014)
#define ENG_CYCLES  REG(0x80004018)
#define ENG_WAITS   REG(0x8000401c)
#define ENG_MAXLO   REG(0x80004020)
#define ENG_MAXHI   REG(0x80004024)
#define ENG_SHIFT   REG(0x80004028)
#define ENG_OBANK   REG(0x8000402c)
#define ENG_MAX1LO  REG(0x80004030)
#define ENG_MAX1HI  REG(0x80004034)
#define ENG_GLU_N   REG(0x80004038)
#define ENG_GLU_P   REG(0x8000403c)
#define ENG_GLU_GO  REG(0x80004040)
#define ENG_GLU_RES REG(0x80004044)
#define ENG_CO_GO   REG(0x80004048)   /* copy-out: n rows into the RAM from word CO_DST */
#define ENG_CO_ROW  REG(0x8000404c)   /* bank << 12 | first row */
#define ENG_PK_GO   REG(0x80004050)   /* the packer: n | blocks << 16 from the RAM at word PK_SRC */
#define ENG_CO_DST  REG(0x80004054)
#define ENG_PK_SRC  REG(0x80004058)
#define ENG_PK_S    REG(0x80004060)   /* the packing's s */

/* DMA unit (rtl/mlm_dma.v): main memory <-> RAM on the memory clock */
#define DMA_SRC     REG(0x81000000)
#define DMA_DST     REG(0x81000004)
#define DMA_N       REG(0x81000008)
#define DMA_STRIDE  REG(0x8100000c)
#define DMA_OUTER   REG(0x81000010)
#define DMA_OSTRIDE REG(0x81000014)
#define DMA_GO      REG(0x81000018)   /* write: 1 RD, 2 WBLK, 3 COL; read: busy */

/* vector unit (rtl/mlm_vu.v) */
#define VU_A        REG(0x73000000)
#define VU_B        REG(0x73000004)
#define VU_D        REG(0x73000008)
#define VU_N        REG(0x7300000c)
#define VU_P0       REG(0x73000010)
#define VU_P1       REG(0x73000014)
#define VU_OP       REG(0x73000018)   /* write: run (returns when done) */
#define VU_R0       REG(0x7300001c)
#define VU_SUMLO    REG(0x73000020)
#define VU_SUMHI    REG(0x73000024)
#define VU_ID       REG(0x73000028)   /* "VU01" */
#endif
