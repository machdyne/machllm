// machllm: sim/muldiv: the forked multiply/divide unit against the original
#include "Vtop.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
static Vtop *t; static long bad = 0, n = 0;
static void tick() { t->clk = 0; t->eval(); t->clk = 1; t->eval(); }
static uint32_t rnd() { uint32_t v = (uint32_t)rand() ^ ((uint32_t)rand() << 16);
	switch (rand() % 8) { case 0: return 0; case 1: return 0xffffffffu; case 2: return 0x80000000u; case 3: return 0x7fffffffu; case 4: return 1; case 5: return v & 0x1ffff; default: return v; } }
int main() {
	t = new Vtop; t->rst = 1; tick(); tick(); t->rst = 0; t->start = 0; tick();
	for (int it = 0; it < 400000; it++) {
		t->op = rand() % 8; t->a = rnd(); t->b = rnd(); t->start = 1; tick(); t->start = 0;
		for (int c = 0; c < 40; c++) {
			t->eval();
			if (t->r0 != t->r1 || (t->r0 && t->q0 != t->q1)) { if (bad++ < 5) printf("op %d a %08x b %08x: ready %d/%d result %08x/%08x\n", t->op, t->a, t->b, t->r0, t->r1, t->q0, t->q1); }
			int done = t->r0;
			tick();
			if (done) break;
		}
		n++;
	}
	printf("%ld operations, %ld mismatches\n", n, bad);
	return bad != 0;
}
