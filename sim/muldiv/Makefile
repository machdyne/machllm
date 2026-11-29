# machllm: rtl/fork/zeitlos32_muldiv_lean.v (the fast multiply in two
# steps) against Zeitlos's original, cycle by cycle: 400,000 random and
# edge-case operations of all eight RV32M funct3 codes
R = ../..
Z = $(R)/ext/zeitlos/rtl
test: obj/vt
	obj/vt
obj/orig.v: $(Z)/cpu/zeitlos32/zeitlos32_muldiv_lean.v
	mkdir -p obj
	sed 's/module zeitlos32_muldiv_lean/module md_orig/' $< > $@
obj/new.v: $(R)/rtl/fork/zeitlos32_muldiv_lean.v
	mkdir -p obj
	sed 's/module zeitlos32_muldiv_lean/module md_new/' $< > $@
obj/vt: top.v obj/orig.v obj/new.v tb_muldiv.cpp
	verilator -Wno-fatal -Wno-WIDTH --cc --exe --build -O2 -Mdir obj top.v obj/orig.v obj/new.v tb_muldiv.cpp -o vt
clean:
	rm -rf obj
.PHONY: test clean
