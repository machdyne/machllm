/* fw/ui.c on the PC: a conversation drawn into an array, printed as
 * text (cc -DUI_HOST -DSYS_MHZ=54 -Ifw tools/ui_host.c fw/ui.c).
 * With a model image (its glyph table): a second test of characters
 * from the glyph cache, the screen drawn as rtl/mlm_ui.v does into
 * ui_host.ppm (ui_host IMAGE.mlm) */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "ui.h"
#include <stdlib.h>
#include "common/mlm.h"
uint32_t host_cells[2048], host_id = 0x55493032u, host_rowbg, host_keys, host_kstat, host_gadr, host_gdat, host_gram[2048];
/* the screen as the hardware draws it: the font for 32..127, the cache's
 * tiles for 128..639 */
static void ppm(const char *path)
{
	static unsigned char font[96][16];
	FILE *ff = fopen("rtl/mlm_font8x16.hex", "r");
	for (int i = 0; ff && i < 96 * 16; i++) { unsigned v; if (fscanf(ff, "%x", &v) == 1) font[i / 16][i % 16] = v; }
	if (ff) fclose(ff);
	static unsigned char img[400][640][3];
	static const unsigned char pal[4][3] = { {0xe8,0xe6,0xdf}, {0x7f,0xc8,0xf8}, {0xf2,0xb8,0x4b}, {0x8a,0x8f,0x98} };
	for (int r = 0; r < 25; r++) for (int c = 0; c < 80; c++) {
		uint32_t v = host_cells[r * 80 + c], g = v & 1023, col = (v >> 10) & 3;
		for (int y = 0; y < 16; y++) {
			unsigned bits = 0;
			if (g >= 128) bits = (host_gram[(g - 128) * 4 + y / 4] >> (8 * (y & 3))) & 255;
			else if (g >= 32) bits = font[g - 32][y];
			for (int x = 0; x < 8; x++) {
				int on = (bits >> (7 - x)) & 1;
				unsigned char *p = img[r * 16 + y][c * 8 + x];
				if (on) { p[0] = pal[col][0]; p[1] = pal[col][1]; p[2] = pal[col][2]; }
				else { int bar = (host_rowbg >> r) & 1; p[0] = bar ? 0x1c : 0x0e; p[1] = bar ? 0x22 : 0x11; p[2] = bar ? 0x2b : 0x16; }
			}
		}
	}
	FILE *f = fopen(path, "wb"); fprintf(f, "P6 640 400 255\n"); fwrite(img, 1, sizeof img, f); fclose(f);
}
static void show(const char *what)
{
	printf("---- %s (ROWBG %07x)\n", what, host_rowbg);
	for (int r = 0; r < 25; r++) {
		putchar(host_rowbg >> r & 1 ? '|' : ' ');
		for (int c = 0; c < 80; c++) { uint32_t v = host_cells[r * 80 + c] & 1023; putchar(v >= 128 ? '#' : v == 127 ? '@' : v < 32 ? ' ' : (int)v); }
		putchar('\n');
	}
}
static void answer(const char *s) { ui_answer_begin(); while (*s) ui_out((uint8_t)*s++); ui_answer_end(); ui_ready(); }
int main(int argc, char **argv)
{
	ui_init(); show("start");
	char b[600] = "";
	const char *q = "How do I bake a pumpkin pie? Please explain every step carefully, with the oven temperature, the time, and what to look for when it is done, because I have never baked anything before.";
	int n = 0;
	for (; q[n]; n++) { b[n] = q[n]; b[n + 1] = 0; ui_input(b, n + 1, 1); }
	show("typing a long question");
	ui_input(b, 0, 0);
	ui_user(b);
	ui_progress(7, 20);
	show("reading");
	answer("Here is a simple way to bake a pumpkin pie " "\xe2\x80\x94" " you" "\xe2\x80\x99" "ll need a crust.\n\n1. Heat the oven to 220" "\xc2\xb0" "C.\n2. Mix the pumpkin, eggs, sugar, cream and cinnamon.\n3. Bake for 15 minutes, then 45 minutes at 175" "\xc2\xb0" "C, until the middle is set. Averyveryveryveryveryveryveryveryveryveryveryveryveryveryveryveryveryverylongword ends here.");
	show("the first answer");
	for (int i = 0; i < 4; i++) { ui_user("And another question?"); answer("Another answer, which is long enough to take a couple of lines on the screen so that the conversation scrolls up and the oldest lines go away at the top of the screen."); }
	ui_input("", 0, 1);
	show("after five turns");
	ui_clear();
	ui_user("Write a Python function that reverses a string. Only code.");
	answer(" ```python\ndef reverse(s):\n    if not s:\n        return s\n    return s[::-1]\n```\n\nint f(int n) {\n\tif (n < 2)\n\t\treturn 1;\n\treturn n * f(n - 1);\n}");
	show("code keeps its indentation");
	if (argc > 1) {
		/* the image's glyph table: the header and the table read from the file */
		FILE *f = fopen(argv[1], "rb");
		mlm_header_t h;
		if (!f || fread(&h, sizeof h, 1, f) != 1 || !h.glyph_n) { printf("no glyph table in %s\n", argv[1]); return 1; }
		fseek(f, 0, SEEK_END); long sz = ftell(f);
		long len = sz - h.glyph_off;
		uint8_t *blk = malloc(len);
		fseek(f, h.glyph_off, SEEK_SET);
		if (fread(blk, 1, len, f) != (size_t)len) return 1;
		fclose(f);
		ui_glyphs(blk, h.glyph_n, malloc(4 * (512 + h.glyph_n)));
		ui_clear();
		ui_user("Show me some characters.");
		answer("Pi is \xcf\x80 \xe2\x89\x88 3.14159, and \xe2\x88\x91 k\xc2\xb2 for k \xe2\x89\xa4 n. "
		       "Caf\xc3\xa9, na\xc3\xafve, \xc3\x9c" "bung, \xc5\x93uvre, 100\xe2\x82\xac. "
		       "\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82, \xce\x95\xce\xbb\xce\xbb\xce\xac\xce\xb4\xce\xb1. "
		       "\xe4\xb8\xad\xe5\x9b\xbd\xe6\x9c\x80\xe9\x95\xbf\xe7\x9a\x84\xe6\xb2\xb3\xe6\xb5\x81\xe6\x98\xaf\xe9\x95\xbf\xe6\xb1\x9f\xe3\x80\x82"
		       "\xe6\x97\xa5\xe6\x9c\xac\xe3\x81\xae\xe9\xa6\x96\xe9\x83\xbd\xe3\x81\xaf\xe6\x9d\xb1\xe4\xba\xac\xe3\x81\xa7\xe3\x81\x99\xe3\x80\x82"
		       "\xed\x95\x9c\xea\xb5\xad\xec\x9d\x98 \xec\x88\x98\xeb\x8f\x84\xeb\x8a\x94 \xec\x84\x9c\xec\x9a\xb8\xec\x9e\x85\xeb\x8b\x88\xeb\x8b\xa4. "
		       "Emoji: \xf0\x9f\x98\x80 \xf0\x9f\x9a\x80 \xf0\x9f\x8e\x89 \xe2\x9c\x85 \xf0\x9f\x91\x8d\xf0\x9f\x8f\xbd \xe2\x9d\xa4\xef\xb8\x8f \xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9\xe2\x80\x8d\xf0\x9f\x91\xa7. "
		       "Arrows \xe2\x86\x92 \xe2\x87\x92 and boxes \xe2\x94\x8c\xe2\x94\x80\xe2\x94\x90" ". Not shown: \xd7\xa9\xd7\x9c\xd7\x95\xd7\x9d" ".");
		show("the glyph cache (#: a slot)");
		ppm("ui_host.ppm");
		/* a screenful of different ideographs: the cache fills, frees what
		 * scrolled away, and goes on */
		for (int t = 0; t < 6; t++) {
			char buf[1200]; int k = 0;
			for (int i = 0; i < 300; i++) {
				uint32_t cp = 0x4e00 + t * 300 + i;
				buf[k++] = 0xe0 | (cp >> 12); buf[k++] = 0x80 | ((cp >> 6) & 63); buf[k++] = 0x80 | (cp & 63);
			}
			buf[k] = 0;
			ui_user("More?");
			answer(buf);
		}
		show("after 1,800 different ideographs");
		ppm("ui_host2.ppm");
	}
	return 0;
}
