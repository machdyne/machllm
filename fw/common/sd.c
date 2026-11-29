/*
 * machllm
 * Copyright (c) 2025 Lone Dynamics Corporation. All rights reserved.
 *
 * SD card, native mode, through rtl/sd/mlm_sd.v; and a FAT reader that
 * loads a whole file into main memory in contiguous runs, and rewrites
 * one (a few KB: the system prompt). Shared by the firmware and the
 * testbench (sim/sd), like the model code.
 */

#include "sd.h"
#pragma GCC optimize ("Os")      /* not a hot path (the host moves the data); the RAM is nearly full */

#define R_DIV 0
#ifndef SYS_MHZ
#define SYS_MHZ 48
#endif
#ifndef MEM_MHZ
#define MEM_MHZ SYS_MHZ
#endif
/* identification clock: SYS_MHZ / (2 (div + 1)) <= 400 kHz (59 at 48
 * MHz); the SD host runs on the CPU's clock */
#define SD_INIT_DIV ((SYS_MHZ * 1000 + 799) / 800 - 1)
#define R_ARG 1
#define R_CMD 2
#define R_STATUS 3
#define R_RESP0 4
#define R_DADDR 8
#define R_DBLOCKS 9
#define R_DDONE 10
#define R_IDLE 11
#define R_MAN 12
#define MAN_ON 1u
#define MAN_SCK 2u
#define MAN_OE 4u

#define ST_CMD_BUSY  (1u << 0)
#define ST_CMD_TMO   (1u << 1)
#define ST_CMD_CRC   (1u << 2)
#define ST_DAT_BUSY  (1u << 3)
#define ST_DAT_CRC   (1u << 4)
#define ST_DAT_TMO   (1u << 5)
#define ST_Q_BUSY    (1u << 7)

#define RSP_NONE 0
#define RSP_48   (1u << 8)
#define RSP_136  (2u << 8)
#define RSP_BUSY (1u << 10)
#define RSP_NOCRC (1u << 11)

static int cmd(uint32_t idx, uint32_t arg, uint32_t flags, uint32_t *resp)
{
	plat_sd_wr(R_ARG, arg);
	plat_sd_wr(R_CMD, idx | flags);
	uint32_t st, n = 0;
	while ((st = plat_sd_rd(R_STATUS)) & ST_CMD_BUSY)
		if (++n > 20000000u) return -100;
	if (st & ST_CMD_TMO) return -1;
	if ((st & ST_CMD_CRC) && !(flags & RSP_NOCRC)) return -2;
	if (resp) *resp = plat_sd_rd(R_RESP0);
	return 0;
}

static void idle_clocks(uint32_t n)
{
	plat_sd_wr(R_IDLE, n);
	/* the clocks take a few microseconds; a status read is enough of a wait */
	for (uint32_t i = 0; i < n / 2 + 4; i++) (void)plat_sd_rd(R_STATUS);
}

int sd_init(sd_t *s, uint32_t fast_div)
{
	uint32_t r;
	s->ok = 0;
	plat_sd_wr(R_DIV, SD_INIT_DIV);         /* <= 400 kHz */
	idle_clocks(80);
	cmd(0, 0, RSP_NONE, 0);
	int v2 = (cmd(8, 0x1aa, RSP_48, &r) == 0) && ((r & 0xfff) == 0x1aa);
	uint32_t ocr = 0;
	for (int i = 0; i < 2000; i++) {
		if (cmd(55, 0, RSP_48, 0)) return -10;
		if (cmd(41, v2 ? 0x40ff8000u : 0x00ff8000u, RSP_48 | RSP_NOCRC, &ocr)) return -11;
		if (ocr & 0x80000000u) break;
	}
	if (!(ocr & 0x80000000u)) return -12;
	s->ccs = (ocr >> 30) & 1;
	if (cmd(2, 0, RSP_136 | RSP_NOCRC, 0)) return -13;
	if (cmd(3, 0, RSP_48, &r)) return -14;
	s->rca = r >> 16;
	if (cmd(7, s->rca << 16, RSP_48 | RSP_BUSY, 0)) return -15;
#ifndef SD_1BIT
	if (cmd(55, s->rca << 16, RSP_48, 0)) return -16;
	if (cmd(6, 2, RSP_48, 0)) return -17;    /* 4-bit bus */
	s->wide = 1;
#else
	s->wide = 0;                             /* only DAT0 is wired (Mozart ML2) */
#endif
	if (!s->ccs && cmd(16, 512, RSP_48, 0)) return -18;
	plat_sd_wr(R_DIV, fast_div);
	s->div = fast_div;
	s->ok = 1;
	return 0;
}

int sd_last_err;          /* the last failed read: code, and the host's status bits */
uint32_t sd_last_status;

uint32_t sd_last_r1 = ~0u;     /* the card's status (CMD13) when a read last failed */

/* until the card is back in the transfer state (after CMD12, or an
 * error): CMD13 until its CURRENT_STATE is tran (4) */
static int wait_tran(sd_t *s)
{
	uint32_t r = 0;
	for (int i = 0; i < 2000; i++) {
		if (cmd(13, s->rca << 16, RSP_48, &r) == 0 && ((r >> 9) & 15) == 4) return 0;
		idle_clocks(8);
	}
	sd_last_r1 = r;
	return -50;
}

static int sd_read1(sd_t *s, uint32_t lba, uint32_t n, uint32_t mem_addr);
int sd_read(sd_t *s, uint32_t lba, uint32_t n, uint32_t mem_addr)
{
	int rc = sd_read1(s, lba, n, mem_addr);
	idle_clocks(16);        /* the card's 8 clocks after the transfer (and after an error) */
	if (rc) {
		sd_last_err = rc; sd_last_status = plat_sd_rd(R_STATUS);
		uint32_t r = ~0u;
		if (cmd(13, s->rca << 16, RSP_48, &r)) r = ~0u;
		sd_last_r1 = r;
	}
	return rc;
}

static int sd_read1(sd_t *s, uint32_t lba, uint32_t n, uint32_t mem_addr)
{
	while (n) {
		uint32_t k = n > 65535 ? 65535 : n;
		plat_sd_wr(R_DADDR, mem_addr);
		plat_sd_wr(R_DBLOCKS, k | (s->wide ? (1u << 16) : 0));
		int rc = cmd(k == 1 ? 17 : 18, s->ccs ? lba : lba * 512, RSP_48, 0);
		if (rc) return rc - 20;
		uint32_t st, w = 0;
		while ((st = plat_sd_rd(R_STATUS)) & ST_DAT_BUSY)
			if (++w > 400000000u) break;
		if (k > 1) {
			cmd(12, 0, RSP_48 | RSP_BUSY, 0);
			idle_clocks(16);
			int w = wait_tran(s);
			if (w) return w;
		}
		while (plat_sd_rd(R_STATUS) & ST_Q_BUSY) ;
		if (st & ST_DAT_TMO) return -30;
		if (st & ST_DAT_CRC) return -31;
		if (st & ST_DAT_BUSY) return -32;
		lba += k; n -= k; mem_addr += k * 512;
	}
	return 0;
}

/* ---------------------------------------------------------------- */
/* writing a block: the CPU drives the data lines (MANUAL), a clock at
 * a time: lines set while SCK is low, the card samples them as it
 * rises (a default-speed card takes any clock down to 0 Hz) */

static uint16_t crc16_bit(uint16_t c, uint32_t b)
{
	uint32_t f = ((c >> 15) ^ b) & 1;
	c = (uint16_t)(c << 1);
	return f ? (uint16_t)(c ^ 0x1021) : c;
}
static void man_out(uint32_t v)         /* one clock with DAT3-0 = v */
{
	plat_sd_wr(R_MAN, MAN_ON | MAN_OE | (v << 4));
	plat_sd_wr(R_MAN, MAN_ON | MAN_OE | MAN_SCK | (v << 4));
}
static uint32_t man_in(void)            /* one clock with the lines released: DAT3-0 after it rises */
{
	plat_sd_wr(R_MAN, MAN_ON);
	plat_sd_wr(R_MAN, MAN_ON | MAN_SCK);
	return plat_sd_rd(R_MAN) & 15;
}

int sd_write(sd_t *s, uint32_t lba, uint32_t mem_addr)
{
	int rc = cmd(24, s->ccs ? lba : lba * 512, RSP_48, 0);
	if (rc) return rc - 40;
	const uint8_t *p = plat_mem() + mem_addr;
	uint16_t c[4] = { 0, 0, 0, 0 };
	man_out(15); man_out(15);               /* Nwr */
	man_out(0);                             /* start bit(s) */
	if (s->wide) {
		for (int i = 0; i < 512; i++)
			for (int h = 4; h >= 0; h -= 4) {
				uint32_t nb = (p[i] >> h) & 15;
				man_out(nb);
				for (int l = 0; l < 4; l++) c[l] = crc16_bit(c[l], nb >> l);
			}
		for (int k = 15; k >= 0; k--) {
			uint32_t nb = 0;
			for (int l = 0; l < 4; l++) nb |= (uint32_t)((c[l] >> k) & 1) << l;
			man_out(nb);
		}
	} else {
		for (int i = 0; i < 512; i++)
			for (int k = 7; k >= 0; k--) {
				uint32_t b = (p[i] >> k) & 1;
				man_out(14 | b);
				c[0] = crc16_bit(c[0], b);
			}
		for (int k = 15; k >= 0; k--) man_out(14 | ((c[0] >> k) & 1));
	}
	man_out(15);                            /* end bit(s) */
	/* the CRC status token on DAT0 (0 010 1: accepted), then busy */
	rc = -45;
	for (int i = 0; i < 16; i++)
		if (!(man_in() & 1)) {
			uint32_t t = 0;
			for (int k = 0; k < 3; k++) t = (t << 1) | (man_in() & 1);
			(void)man_in();                 /* its end bit */
			rc = t == 2 ? 0 : -44;
			break;
		}
	if (!rc) {
		uint32_t n = 0;
		while (!(man_in() & 1)) if (++n > 4000000u) { rc = -46; break; }
	}
	plat_sd_wr(R_MAN, 0);
	idle_clocks(16);
	if (rc) { sd_last_err = rc; sd_last_status = plat_sd_rd(R_STATUS); }
	return rc;
}

/* ---------------------------------------------------------------- */
/* FAT16/FAT32                                                      */

static uint32_t le16(const uint8_t *p) { return p[0] | (p[1] << 8); }
static uint32_t le32(const uint8_t *p) { return le16(p) | (le16(p + 2) << 16); }

static int rd_sec(fat_t *f, uint32_t lba)
{
	if (f->cached == lba) return 0;
	f->cached = ~0u;
	int rc = sd_read(f->sd, lba, 1, f->scratch);
	if (!rc) f->cached = lba;
	return rc;
}

static const uint8_t *sec(fat_t *f) { return plat_mem() + f->scratch; }

int fat_mount(fat_t *f, sd_t *s, uint32_t scratch, int part)
{
	f->sd = s;
	f->scratch = scratch;
	f->cached = ~0u;
	if (rd_sec(f, 0)) return -1;
	const uint8_t *b = sec(f);
	uint32_t base = 0;
	if (part > 0 && (b[0] == 0xeb || b[0] == 0xe9) && le16(b + 11) == 512) return -2;
	if (!(b[0] == 0xeb || b[0] == 0xe9) || le16(b + 11) != 512) {
		/* MBR: the part-th FAT partition */
		for (int i = 0, k = 0; i < 4; i++) {
			const uint8_t *e = b + 446 + 16 * i;
			uint8_t t = e[4];
			if (t == 0x0b || t == 0x0c || t == 0x0e || t == 0x06 || t == 0x04) {
				if (k++ == part) { base = le32(e + 8); break; }
			}
		}
		if (!base) return -2;
		if (rd_sec(f, base)) return -3;
		b = sec(f);
	}
	if (le16(b + 11) != 512) return -4;
	f->spc = b[13];
	uint32_t rsvd = le16(b + 14), nfats = b[16], rootents = le16(b + 17);
	uint32_t fatsz = le16(b + 22) ? le16(b + 22) : le32(b + 36);
	uint32_t tot = le16(b + 19) ? le16(b + 19) : le32(b + 32);
	f->fat_lba = base + rsvd;
	uint32_t rootsecs = (rootents * 32 + 511) / 512;
	f->data_lba = f->fat_lba + nfats * fatsz + rootsecs;
	uint32_t clusters = (tot - (f->data_lba - base)) / f->spc;
	f->fat32 = clusters >= 65525;
	f->nfats = nfats; f->fatsz = fatsz; f->clusters = clusters;
	f->fsinfo = f->fat32 && le16(b + 48) ? base + le16(b + 48) : 0;
	if (f->fat32) {
		f->root_clus = le32(b + 44);
		f->root_lba = 0;
		f->root_secs = 0;
	} else {
		f->root_clus = 0;
		f->root_lba = f->fat_lba + nfats * fatsz;
		f->root_secs = rootsecs;
	}
	return 0;
}

static uint32_t fat_next(fat_t *f, uint32_t c)
{
	uint32_t per = f->fat32 ? 128 : 256;
	if (rd_sec(f, f->fat_lba + c / per)) return 0x0fffffff;
	const uint8_t *b = sec(f);
	if (f->fat32) return le32(b + (c % per) * 4) & 0x0fffffff;
	uint32_t v = le16(b + (c % per) * 2);
	return v >= 0xfff8 ? 0x0fffffff : v;
}

static int is_end(fat_t *f, uint32_t c) { return c < 2 || c >= (f->fat32 ? 0x0ffffff8u : 0xfff8u); }

/* walk the root directory; cb returns non-zero to stop */
/* the entries of a directory: files (dirs 0) or subdirectories (1) */
static int dir_walk(fat_t *f, uint32_t dclus, int dirs,
                    int (*cb)(void *ctx, const char *name83, uint32_t clus, uint32_t size), void *ctx)
{
	int chain = dclus || f->fat32;
	uint32_t clus = dclus ? dclus : f->root_clus, lba = f->root_lba, left = f->root_secs;
	for (;;) {
		uint32_t nsec = chain ? f->spc : left;
		uint32_t l0 = chain ? f->data_lba + (clus - 2) * f->spc : lba;
		for (uint32_t s = 0; s < nsec; s++) {
			if (rd_sec(f, l0 + s)) return -1;
			for (int e = 0; e < 16; e++) {
				const uint8_t *d = sec(f) + 32 * e;
				if (d[0] == 0) return 0;
				if (d[0] == 0xe5 || d[0] == '.' || (d[11] & 0x0f) == 0x0f || (d[11] & 0x08)) continue;
				if (!(d[11] & 0x10) != !dirs) continue;
				char nm[13];
				int n = 0;
				for (int i = 0; i < 8 && d[i] != ' '; i++) nm[n++] = (char)d[i];
				if (d[8] != ' ') {
					nm[n++] = '.';
					for (int i = 8; i < 11 && d[i] != ' '; i++) nm[n++] = (char)d[i];
				}
				nm[n] = 0;
				uint32_t c = le16(d + 26) | (f->fat32 ? (le16(d + 20) << 16) : 0);
				if (cb(ctx, nm, c, le32(d + 28))) return 1;
				/* the callback may have used the sector buffer */
				if (rd_sec(f, l0 + s)) return -1;
			}
		}
		if (!chain) return 0;
		clus = fat_next(f, clus);
		if (is_end(f, clus)) return 0;
	}
}
int fat_list_dir(fat_t *f, uint32_t dclus,
                 int (*cb)(void *ctx, const char *name83, uint32_t clus, uint32_t size), void *ctx)
{
	return dir_walk(f, dclus, 0, cb, ctx);
}
int fat_list(fat_t *f, int (*cb)(void *ctx, const char *name83, uint32_t clus, uint32_t size),
             void *ctx)
{
	return dir_walk(f, 0, 0, cb, ctx);
}

/* fat_dir: one path element at a time */
static const char *dir_want;
static uint32_t dir_found;
static int dir_cb(void *ctx, const char *nm, uint32_t clus, uint32_t size)
{
	(void)ctx; (void)size;
	const char *w = dir_want;
	while (*nm && *w && *w != '/' && (*nm == *w || (*w >= 'a' && *w <= 'z' && *nm == *w - 32))) nm++, w++;
	if (*nm || (*w && *w != '/')) return 0;
	dir_found = clus ? clus : ~0u;
	return 1;
}
uint32_t fat_dir(fat_t *f, const char *path)
{
	uint32_t c = 0;
	while (*path) {
		while (*path == '/') path++;
		if (!*path) break;
		dir_want = path;
		dir_found = 0;
		if (dir_walk(f, c, 1, dir_cb, 0) != 1 || dir_found == ~0u) return 0;
		c = dir_found;
		while (*path && *path != '/') path++;
	}
	return c;
}

/* ---------------------------------------------------------------- */
/* rewriting a file */

static uint8_t *secw(fat_t *f) { return plat_mem() + f->scratch; }
static int wr_sec(fat_t *f, uint32_t lba)
{
	int rc = sd_write(f->sd, lba, f->scratch);
	f->cached = rc ? ~0u : lba;
	return rc;
}
static void put16(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t *p, uint32_t v) { put16(p, v); put16(p + 2, v >> 16); }
/* the FAT entry of cluster c := v, in every copy of the FAT */
static int fat_set(fat_t *f, uint32_t c, uint32_t v)
{
	uint32_t per = f->fat32 ? 128 : 256, s0 = c / per;
	int rc = rd_sec(f, f->fat_lba + s0);
	if (rc) return rc;
	uint8_t *b = secw(f);
	if (f->fat32) put32(b + (c % per) * 4, (le32(b + (c % per) * 4) & 0xf0000000u) | (v & 0x0fffffffu));
	else put16(b + (c % per) * 2, v >= 0x0ffffff8u ? 0xffffu : v);
	for (uint32_t i = 0; i < f->nfats; i++)
		if ((rc = wr_sec(f, f->fat_lba + i * f->fatsz + s0))) return rc;
	f->cached = f->fat_lba + s0;           /* (the buffer holds the first copy's sector) */
	return 0;
}
/* a free cluster from c on, 0 if none */
static uint32_t fat_free(fat_t *f, uint32_t c)
{
	for (; c < f->clusters + 2; c++) {
		uint32_t v = fat_next(f, c);
		if (v == 0) return c;
		if (v == 0x0fffffff && f->cached == ~0u) return 0;   /* (a read error) */
	}
	return 0;
}
#define FAT_EOC 0x0fffffffu
/* the board has no clock: files it writes are dated 2026-11-29 */
#define FAT_DATE ((46u << 9) | (11u << 5) | 29u)

int fat_write(fat_t *f, uint32_t dclus, const char *name83, uint32_t mem_addr, uint32_t size)
{
	/* the name as a directory entry has it: 8 + 3, upper case, padded */
	uint8_t n11[11];
	for (int i = 0; i < 11; i++) n11[i] = ' ';
	for (int i = 0, k = 0; name83[i] && k < 11; i++) {
		char ch = name83[i];
		if (ch == '.') { k = 8; continue; }
		n11[k++] = (uint8_t)(ch >= 'a' && ch <= 'z' ? ch - 32 : ch);
	}
	/* its entry (or the first free one) */
	int chain = dclus || f->fat32;
	uint32_t clus = dclus ? dclus : f->root_clus, e_lba = 0, free_lba = 0;
	int e_idx = -1, free_idx = -1, rc;
	for (int done = 0; !done; ) {
		uint32_t nsec = chain ? f->spc : f->root_secs;
		uint32_t l0 = chain ? f->data_lba + (clus - 2) * f->spc : f->root_lba;
		for (uint32_t s = 0; s < nsec && !done; s++) {
			if ((rc = rd_sec(f, l0 + s))) return rc;
			for (int e = 0; e < 16; e++) {
				const uint8_t *d = sec(f) + 32 * e;
				if (d[0] == 0 || d[0] == 0xe5) {
					if (free_idx < 0) { free_lba = l0 + s; free_idx = e; }
					if (d[0] == 0) { done = 1; break; }
					continue;
				}
				if ((d[11] & 0x0f) == 0x0f || (d[11] & 0x18)) continue;
				int same = 1;
				for (int i = 0; i < 11; i++) same &= d[i] == n11[i];
				if (same) { e_lba = l0 + s; e_idx = e; done = 1; break; }
			}
		}
		if (done || !chain) break;
		clus = fat_next(f, clus);
		if (is_end(f, clus)) break;
	}
	if (e_idx < 0 && free_idx < 0) return -60;
	uint32_t first = 0, cur = 0, prev = 0, csz = f->spc * 512, hint = 2;
	if (e_idx >= 0) {
		if ((rc = rd_sec(f, e_lba))) return rc;
		const uint8_t *d = sec(f) + 32 * e_idx;
		cur = le16(d + 26) | (f->fat32 ? (le16(d + 20) << 16) : 0);
		if (is_end(f, cur)) cur = 0;
	}
	uint32_t nalloc = 0, nfreed = 0;
	/* the data, a cluster at a time: the file's own clusters first */
	for (uint32_t off = 0; off < size; off += csz) {
		if (!cur) {
			cur = fat_free(f, hint);
			if (!cur) return -61;
			if ((rc = fat_set(f, cur, FAT_EOC))) return rc;
			if (prev && (rc = fat_set(f, prev, cur))) return rc;
			nalloc++;
		}
		if (!first) first = cur;
		hint = cur + 1;
		for (uint32_t s = 0; s < f->spc && off + s * 512 < size; s++) {
			uint32_t o = off + s * 512, src = mem_addr + o;
			if (size - o < 512) {
				/* the last piece: padded with zeros */
				uint8_t *b = secw(f);
				const uint8_t *m = plat_mem() + mem_addr + o;
				for (uint32_t i = 0; i < 512; i++) b[i] = i < size - o ? m[i] : 0;
				f->cached = ~0u;
				src = f->scratch;
			}
			if ((rc = sd_write(f->sd, f->data_lba + (cur - 2) * f->spc + s, src))) return rc;
		}
		prev = cur;
		uint32_t nx = fat_next(f, cur);
		cur = is_end(f, nx) ? 0 : nx;
	}
	/* the old chain's rest: ended after the last cluster, the rest freed */
	if (prev && cur && (rc = fat_set(f, prev, FAT_EOC))) return rc;
	while (cur) {
		uint32_t nx = fat_next(f, cur);
		if ((rc = fat_set(f, cur, 0))) return rc;
		nfreed++;
		cur = is_end(f, nx) ? 0 : nx;
	}
	/* the entry */
	uint32_t lba = e_idx >= 0 ? e_lba : free_lba;
	int idx = e_idx >= 0 ? e_idx : free_idx;
	if ((rc = rd_sec(f, lba))) return rc;
	uint8_t *d = secw(f) + 32 * idx;
	if (e_idx < 0) {
		for (int i = 0; i < 32; i++) d[i] = 0;
		for (int i = 0; i < 11; i++) d[i] = n11[i];
		d[11] = 0x20;                       /* archive */
		d[12] = 0x18;                       /* the name and extension shown in lower case */
		put16(d + 16, FAT_DATE);            /* created, accessed */
		put16(d + 18, FAT_DATE);
	}
	put16(d + 24, FAT_DATE);                /* written */
	put16(d + 20, f->fat32 ? first >> 16 : 0);
	put16(d + 26, first);
	put32(d + 28, size);
	if ((rc = wr_sec(f, lba))) return rc;
	/* FAT32's free-cluster count (if it is kept) and next-free hint */
	if ((nalloc || nfreed) && f->fsinfo) {
		if ((rc = rd_sec(f, f->fsinfo))) return rc;
		uint8_t *b = secw(f);
		if (le32(b) == 0x41615252u) {
			uint32_t fc = le32(b + 488);
			if (fc != 0xffffffffu) put32(b + 488, fc - nalloc + nfreed);
			if (nalloc) put32(b + 492, hint);
			if ((rc = wr_sec(f, f->fsinfo))) return rc;
		}
	}
	return 0;
}

/* load a file (first cluster, size) to mem_addr, in runs of
 * contiguous clusters; returns bytes or < 0 */
/* a failed transfer: stop whatever the card is doing (CMD12 may fail:
 * it is not in a transfer then) and give it clocks */
static void sd_recover(sd_t *s)
{
	(void)s;
	cmd(12, 0, RSP_48 | RSP_BUSY | RSP_NOCRC, 0);
	idle_clocks(64);
	(void)wait_tran(s);
}

uint32_t fat_retries;           /* chunks read again by the last fat_load */
uint32_t fat_reinits;           /* times the card had to be initialised again */
uint32_t fat_fail_lba;          /* where the last fat_load gave up */

/* the file in pieces of at most FAT_CHUNK sectors: a failed piece is
 * read again (up to 3 times); prog(done, size) after each piece */
#define FAT_CHUNK 4096u         /* 2 MB */
int32_t fat_load(fat_t *f, uint32_t clus, uint32_t size, uint32_t mem_addr,
                 void (*prog)(uint32_t done, uint32_t size))
{
	uint32_t csz = f->spc * 512, done = 0;
	fat_retries = fat_reinits = 0;
	while (done < size && !is_end(f, clus)) {
		uint32_t first = clus, n = 1;
		for (;;) {
			uint32_t nx = fat_next(f, clus);
			if (nx != clus + 1 || (done + n * csz) >= size) { clus = nx; break; }
			clus = nx;
			n++;
		}
		uint32_t secs = n * f->spc;
		uint32_t need = (size - done + 511) / 512;
		if (secs > need) secs = need;
		f->cached = ~0u;
		uint32_t lba = f->data_lba + (first - 2) * f->spc, got = 0;
		while (got < secs) {
			uint32_t k = secs - got > FAT_CHUNK ? FAT_CHUNK : secs - got;
			int rc, tries = 0;
			while ((rc = sd_read(f->sd, lba + got, k, mem_addr + done + got * 512)) != 0) {
				/* twice: stop the transfer and try again; then start
				 * the card from scratch (a card that has reset, for
				 * example on a supply dip, answers nothing else) */
				if (++tries > 6) { fat_fail_lba = lba + got; return rc; }
				fat_retries++;
				if (tries <= 2) sd_recover(f->sd);
				else {
					/* and each time one step slower (24 -> 12 -> 8 -> 6 MHz
					 * at 48): commands the card rejects with a CRC error
					 * at speed mean the line can't carry it */
					fat_reinits++;
					if (f->sd->div & 0x80) f->sd->div &= 0x7f;   /* 3 cycles -> 4 */
					else if (f->sd->div < 3) f->sd->div++;
					idle_clocks(80);
					if (sd_init(f->sd, f->sd->div)) { idle_clocks(800); (void)sd_init(f->sd, f->sd->div); }
				}
			}
			got += k;
			if (prog) prog(done + got * 512 < size ? done + got * 512 : size, size);
		}
		done += n * csz;
	}
	return done >= size ? (int32_t)size : -40;
}
