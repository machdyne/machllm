SHELL = /bin/bash
# machllm: the whole SOC running its firmware (Verilator)
#   make test   boot, load TINY.MLM from a FAT32 card image, type a prompt;
#               the generated text must equal mlm_run's
ROOT = ../..
Z = $(ROOT)/ext/zeitlos/rtl
RTL = $(ROOT)/rtl/mlm_soc.v $(ROOT)/rtl/mlm_dma.v $(ROOT)/rtl/mlm_ui.v $(ROOT)/rtl/mlm_vu.v $(ROOT)/rtl/mlm_engine.v $(ROOT)/rtl/mlm_mul16r.v $(ROOT)/rtl/mlm_mul18s.v $(ROOT)/rtl/mlm_uart.v $(ROOT)/rtl/sd/mlm_sd.v \
      $(ROOT)/rtl/mem/mlm_ddr3_ctrl.v $(ROOT)/sim/mem/mlm_dram_model.v \
      $(Z)/cpu/zeitlos32ps/zeitlos32ps.v $(Z)/cpu/zeitlos32ps/zeitlos32ps_alu.v \
      $(Z)/cpu/zeitlos32/zeitlos32_decode.v $(Z)/cpu/zeitlos32/zeitlos32_lsu.v \
      $(ROOT)/rtl/fork/zeitlos32_muldiv_lean.v
FW = $(ROOT)/build/sim/fw.hex
# the RAM's two-bit slices of a firmware (rtl/mlm_soc.v)
%.hex.p: %.hex $(ROOT)/tools/hexslice.py
	python3 $(ROOT)/tools/hexslice.py $<
VFLAGS = -O2 --cc --exe --build -Wno-fatal -Wno-WIDTH -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-WIDTHCONCAT \
         -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE -Wno-PINMISSING --top-module mlm_soc \
         -GSIM_DDR3=1 -GINIT_FILE='"$(abspath $(FW))"' -CFLAGS -O2 -j 2
IMG = $(ROOT)/build/soc_card.img
MODEL = $(ROOT)/build/models/tiny.mlm

obj_dir/Vmlm_soc: $(RTL) tb_soc.cpp ../sd/sdcard_model.h $(FW) $(FW).p
	verilator -I$(ROOT)/rtl $(VFLAGS) $(RTL) tb_soc.cpp

# two clock domains: CPU at 50 MHz, memory side at 75
FW2 = $(ROOT)/build/sim2c/fw.hex
obj_2c/Vmlm_soc: $(RTL) tb_soc.cpp ../sd/sdcard_model.h $(FW2) $(FW2).p
	verilator -I$(ROOT)/rtl $(subst $(abspath $(FW)),$(abspath $(FW2)),$(VFLAGS)) -GTWO_CLK=1 -GSYS_MHZ=50 -GMEM_MHZ=75 \
		-CFLAGS "-DTB_TWO_CLK -DTB_CPU_MHZ=50 -DTB_MEM_MHZ=75 -DTB_UART_DIV=50" -Mdir obj_2c $(RTL) tb_soc.cpp

# the boards' clocks and firmware (no profiler): CPU at 54 MHz, memory side at 90 (make test-board)
FWB = $(ROOT)/build/simb/fw.hex
obj_b/Vmlm_soc: $(RTL) tb_soc.cpp ../sd/sdcard_model.h $(FWB) $(FWB).p
	verilator -I$(ROOT)/rtl $(subst $(abspath $(FW)),$(abspath $(FWB)),$(VFLAGS)) -GTWO_CLK=1 -GSYS_MHZ=54 -GMEM_MHZ=90 \
		-CFLAGS "-DTB_TWO_CLK -DTB_CPU_MHZ=54 -DTB_MEM_MHZ=90 -DTB_UART_DIV=54" -Mdir obj_b $(RTL) tb_soc.cpp
$(FWB): $(ROOT)/fw/*.c $(ROOT)/fw/*.h $(ROOT)/fw/common/*.c $(ROOT)/fw/common/*.h
	$(MAKE) -C $(ROOT)/fw OUT=../build/simb SYS_MHZ=54 MEM_MHZ=90 PROFILE=0 CFLAGS_EXTRA="-DSIM -DSIM_UART_DIV=54" all
test-board: obj_b/Vmlm_soc $(IMG)
	obj_b/Vmlm_soc $(IMG) "$(PROMPT)" | tee /tmp/soc_outb.txt
	$(ROOT)/ref/mlm_run $(MODEL) -i "$(PROMPT)" -n 24 > /tmp/soc_want.txt 2>/dev/null
	python3 compare.py /tmp/soc_outb.txt /tmp/soc_want.txt "$(PROMPT)"

# the system prompt (/sys/machllm/sp.txt) with a one-layer Bonsai on the
# card, the boards' firmware: the answer must equal mlm_run -sys's
SP_MODEL = $(ROOT)/build/models/b1l.mlm
SP_IMG = $(ROOT)/build/soc_card_sp.img
SP_TEXT = You are machllm, a helpful assistant on a small FPGA board.  Answer briefly.
SP_PROMPT = Tell me about dogs and cats please.
$(SP_IMG): $(SP_MODEL)
	rm -f $@; truncate -s 48M $@
	mkfs.fat -F 32 -n MACHLLM $@ > /dev/null
	mmd -i $@ ::sys ::sys/machllm
	mcopy -i $@ $(SP_MODEL) ::sys/machllm/b1l.mlm
	printf '%s\r\n' "$(SP_TEXT)" > $(ROOT)/build/sp_test.txt
	mcopy -i $@ $(ROOT)/build/sp_test.txt ::sys/machllm/sp.txt
test-sp: obj_b/Vmlm_soc $(SP_IMG)
	TB_CMD=":temp 0" obj_b/Vmlm_soc $(SP_IMG) "$(SP_PROMPT)" 3000000000 12 | tee /tmp/soc_outsp.txt
	$(ROOT)/ref/mlm_run $(SP_MODEL) -sys "$(SP_TEXT)" -i "$(SP_PROMPT)" -t 0 -n 12 > /tmp/soc_wantsp.txt 2>/dev/null
	python3 compare_chat.py /tmp/soc_outsp.txt /tmp/soc_wantsp.txt

# the system prompt set on the console (:sp) and saved to the card: the
# answer must equal mlm_run -sys's, the card must pass fsck.fat and hold it
SPW_IMG = $(ROOT)/build/soc_card_spw.img
$(SPW_IMG): $(SP_MODEL)
	rm -f $@; truncate -s 48M $@
	mkfs.fat -F 32 -n MACHLLM $@ > /dev/null
	mmd -i $@ ::sys ::sys/machllm
	mcopy -i $@ $(SP_MODEL) ::sys/machllm/b1l.mlm
test-spw: obj_b/Vmlm_soc $(SPW_IMG)
	TB_CMD2=':sp You are a test board.\nAnswer in one word.' TB_CMD=":temp 0" TB_CARD_OUT=$(ROOT)/build/soc_card_spw_out.img \
		obj_b/Vmlm_soc $(SPW_IMG) "$(SP_PROMPT)" 3000000000 12 | tee /tmp/soc_outspw.txt
	$(ROOT)/ref/mlm_run $(SP_MODEL) -sys "$$(printf 'You are a test board.\nAnswer in one word.')" -i "$(SP_PROMPT)" -t 0 -n 12 > /tmp/soc_wantspw.txt 2>/dev/null
	python3 compare_chat.py /tmp/soc_outspw.txt /tmp/soc_wantspw.txt
	../sd/fsck_clean.sh $(ROOT)/build/soc_card_spw_out.img
	printf 'You are a test board.\nAnswer in one word.\n' | cmp - <(mtype -i $(ROOT)/build/soc_card_spw_out.img ::sys/machllm/sp.txt) && echo "PASS: sp.txt saved"

# one piece past 512 positions (a 95-word system prompt: the question
# at 577-631)
MID_IMG = $(ROOT)/build/soc_card_mid.img
$(MID_IMG): $(SP_MODEL) $(ROOT)/tools/sp_long.py
	rm -f $@; truncate -s 48M $@
	mkfs.fat -F 32 -n MACHLLM $@ > /dev/null
	mmd -i $@ ::sys ::sys/machllm
	mcopy -i $@ $(SP_MODEL) ::sys/machllm/b1l.mlm
	python3 $(ROOT)/tools/sp_long.py 95 > $(ROOT)/build/sp_mid.txt
	mcopy -i $@ $(ROOT)/build/sp_mid.txt ::sys/machllm/sp.txt
test-mid: obj_b/Vmlm_soc $(MID_IMG)
	TB_CMD=":temp 0" obj_b/Vmlm_soc $(MID_IMG) "$(SP_PROMPT)" 8000000000 12 | tee /tmp/soc_outmid.txt
	$(ROOT)/ref/mlm_run $(SP_MODEL) -sys "$$(cat $(ROOT)/build/sp_mid.txt)" -i "$(SP_PROMPT)" -t 0 -n 12 > /tmp/soc_wantmid.txt 2>/dev/null
	python3 compare_chat.py /tmp/soc_outmid.txt /tmp/soc_wantmid.txt

# past 640 positions (attention in pieces): a system prompt of ~750
# tokens
LONG_IMG = $(ROOT)/build/soc_card_long.img
$(LONG_IMG): $(SP_MODEL) $(ROOT)/tools/sp_long.py
	rm -f $@; truncate -s 48M $@
	mkfs.fat -F 32 -n MACHLLM $@ > /dev/null
	mmd -i $@ ::sys ::sys/machllm
	mcopy -i $@ $(SP_MODEL) ::sys/machllm/b1l.mlm
	python3 $(ROOT)/tools/sp_long.py > $(ROOT)/build/sp_long.txt
	mcopy -i $@ $(ROOT)/build/sp_long.txt ::sys/machllm/sp.txt
test-long: obj_b/Vmlm_soc $(LONG_IMG)
	TB_CMD=":temp 0" obj_b/Vmlm_soc $(LONG_IMG) "$(SP_PROMPT)" 12000000000 12 | tee /tmp/soc_outlong.txt
	$(ROOT)/ref/mlm_run $(SP_MODEL) -sys "$$(cat $(ROOT)/build/sp_long.txt)" -i "$(SP_PROMPT)" -t 0 -n 12 > /tmp/soc_wantlong.txt 2>/dev/null
	python3 compare_chat.py /tmp/soc_outlong.txt /tmp/soc_wantlong.txt

# the same with the screen and keyboard (UI = 1); at the end the screen's
# cells go to ui_screen.txt
obj_ui/Vmlm_soc: $(RTL) tb_soc.cpp ../sd/sdcard_model.h $(FW2) $(FW2).p $(ROOT)/rtl/mlm_hid_rom.v
	verilator -I$(ROOT)/rtl $(subst $(abspath $(FW)),$(abspath $(FW2)),$(VFLAGS)) -GTWO_CLK=1 -GSYS_MHZ=50 -GMEM_MHZ=75 -GUI=1 \
		--public-flat-rw +define+MLM_FONT_FILE='"$(abspath $(ROOT))/rtl/mlm_font8x16.hex"' \
		+define+MLM_HID_ROM='"$(abspath $(Z))/ext/usb_hid_host/src/usb_hid_host_rom.hex"' \
		-CFLAGS "-DTB_TWO_CLK -DTB_CPU_MHZ=50 -DTB_MEM_MHZ=75 -DTB_UART_DIV=50 -DTB_UI" -Mdir obj_ui \
		$(RTL) $(ROOT)/rtl/mlm_hid_rom.v $(Z)/ext/usb_hid_host/src/usb_hid_host.v tb_soc.cpp

$(FW2): $(ROOT)/fw/*.c $(ROOT)/fw/*.h $(ROOT)/fw/common/*.c $(ROOT)/fw/common/*.h
	$(MAKE) -C $(ROOT)/fw sim2c

test-2c: obj_2c/Vmlm_soc $(IMG)
	obj_2c/Vmlm_soc $(IMG) "$(PROMPT)" | tee /tmp/soc_out2.txt
	$(ROOT)/ref/mlm_run $(MODEL) -i "$(PROMPT)" -n 24 > /tmp/soc_want.txt 2>/dev/null
	python3 compare.py /tmp/soc_out2.txt /tmp/soc_want.txt "$(PROMPT)"

$(FW): $(ROOT)/fw/*.c $(ROOT)/fw/*.h $(ROOT)/fw/common/*.c $(ROOT)/fw/common/*.h
	$(MAKE) -C $(ROOT)/fw sim

$(MODEL):
	python3 $(ROOT)/tools/mlm_synth.py llama2c tiny $(ROOT)/build/models/tiny.bin
	python3 $(ROOT)/tools/mlm_convert.py llama2c $(ROOT)/build/models/tiny.bin \
		$(ROOT)/../src/llama2.c/tokenizer.bin $@

$(IMG): $(MODEL)
	rm -f $@; truncate -s 40M $@
	mkfs.fat -F 32 -n MACHLLM $@ > /dev/null
	mmd -i $@ ::SYS ::SYS/MACHLLM
	mcopy -i $@ $(MODEL) ::SYS/MACHLLM/TINY.MLM

PROMPT = Once upon a time
test: obj_dir/Vmlm_soc $(IMG)
	obj_dir/Vmlm_soc $(IMG) "$(PROMPT)" | tee /tmp/soc_out.txt
	$(ROOT)/ref/mlm_run $(MODEL) -i "$(PROMPT)" -n 24 > /tmp/soc_want.txt 2>/dev/null
	python3 compare.py /tmp/soc_out.txt /tmp/soc_want.txt "$(PROMPT)"
