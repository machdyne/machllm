# machllm: SD card (C++ model, FAT32 image) -> SD host -> DDR3 -> memory
ROOT = ../..
VFLAGS = -O2 --cc --exe --build -Wno-WIDTHEXPAND -Wno-WIDTHTRUNC -Wno-WIDTHCONCAT -Wno-fatal \
         -CFLAGS "-O2 -I$(ROOT)/fw/common" -j 2 --top-module tb_sd_top
RTL = tb_sd_top.v $(ROOT)/rtl/sd/mlm_sd.v $(ROOT)/rtl/mem/mlm_ddr3_ctrl.v $(ROOT)/sim/mem/mlm_dram_model.v
IMG = $(ROOT)/build/card.img
MODEL = $(ROOT)/build/models/qtinyq4.mlm

obj_dir/Vtb_sd_top: $(RTL) tb_sd.cpp sdcard_model.h $(ROOT)/fw/common/sd.c $(ROOT)/fw/common/sd.h
	verilator $(VFLAGS) $(RTL) tb_sd.cpp $(ROOT)/fw/common/sd.c

$(IMG): $(MODEL)
	rm -f $@; truncate -s 64M $@
	mkfs.fat -F 32 -n MACHLLM $@ > /dev/null
	echo "machllm" > /tmp/readme.txt; mcopy -i $@ /tmp/readme.txt ::README.TXT
	mcopy -i $@ $(MODEL) ::QTINY.MLM

test: obj_dir/Vtb_sd_top $(IMG) test-write test-write-1bit
	obj_dir/Vtb_sd_top $(IMG) QTINY.MLM $(MODEL)

# a 1-bit bus (Mozart ML2's firmware): a write
obj_1b/Vtb_sd_top: $(RTL) tb_sd.cpp sdcard_model.h $(ROOT)/fw/common/sd.c $(ROOT)/fw/common/sd.h
	verilator $(subst -O2 -I,-O2 -DSD_1BIT -I,$(VFLAGS)) -Mdir obj_1b $(RTL) tb_sd.cpp $(ROOT)/fw/common/sd.c
test-write-1bit: obj_1b/Vtb_sd_top test-write
	obj_1b/Vtb_sd_top $(W)/5.img -w sys/machllm SP.TXT $(W)/a.txt $(W)/n1.img
	./fsck_clean.sh $(W)/n1.img && mtype -i $(W)/n1.img ::sys/machllm/sp.txt | cmp - $(W)/a.txt
	@echo "PASS: fat_write on a 1-bit bus"

# fat_write through the host's hand-driven data lines: a file created in
# a subdirectory, grown over several clusters, shrunk, emptied, made
# again; after each the image must pass fsck.fat and hold the file
W = $(ROOT)/build/sdw
test-write: obj_dir/Vtb_sd_top
	mkdir -p $(W)
	rm -f $(W)/0.img; truncate -s 64M $(W)/0.img
	mkfs.fat -F 32 -s 1 -n MACHLLM $(W)/0.img > /dev/null
	mmd -i $(W)/0.img ::sys ::sys/machllm
	echo "a model's neighbour" > $(W)/n.txt; mcopy -i $(W)/0.img $(W)/n.txt ::sys/machllm/other.txt
	printf 'You are machllm.\nBe brief.\n' > $(W)/a.txt
	head -c 3000 /dev/urandom | base64 > $(W)/b.txt
	printf 'Short.\n' > $(W)/c.txt
	: > $(W)/e.txt
	obj_dir/Vtb_sd_top $(W)/0.img -w sys/machllm SP.TXT $(W)/a.txt $(W)/1.img
	./fsck_clean.sh $(W)/1.img && mtype -i $(W)/1.img ::sys/machllm/sp.txt | cmp - $(W)/a.txt
	obj_dir/Vtb_sd_top $(W)/1.img -w sys/machllm SP.TXT $(W)/b.txt $(W)/2.img
	./fsck_clean.sh $(W)/2.img && mtype -i $(W)/2.img ::sys/machllm/sp.txt | cmp - $(W)/b.txt
	obj_dir/Vtb_sd_top $(W)/2.img -w sys/machllm SP.TXT $(W)/c.txt $(W)/3.img
	./fsck_clean.sh $(W)/3.img && mtype -i $(W)/3.img ::sys/machllm/sp.txt | cmp - $(W)/c.txt
	obj_dir/Vtb_sd_top $(W)/3.img -w sys/machllm SP.TXT $(W)/e.txt $(W)/4.img
	./fsck_clean.sh $(W)/4.img && mtype -i $(W)/4.img ::sys/machllm/sp.txt | cmp - $(W)/e.txt
	obj_dir/Vtb_sd_top $(W)/4.img -w sys/machllm SP.TXT $(W)/b.txt $(W)/5.img
	./fsck_clean.sh $(W)/5.img && mtype -i $(W)/5.img ::sys/machllm/sp.txt | cmp - $(W)/b.txt
	mtype -i $(W)/5.img ::sys/machllm/other.txt | cmp - $(W)/n.txt
	rm -f $(W)/f0.img; truncate -s 64M $(W)/f0.img
	mkfs.fat -F 16 -s 8 -n MACHLLM $(W)/f0.img > /dev/null
	mmd -i $(W)/f0.img ::sys ::sys/machllm
	mcopy -i $(W)/f0.img $(W)/c.txt ::sys/machllm/sp.txt
	obj_dir/Vtb_sd_top $(W)/f0.img -w sys/machllm SP.TXT $(W)/b.txt $(W)/f1.img
	./fsck_clean.sh $(W)/f1.img && mtype -i $(W)/f1.img ::sys/machllm/sp.txt | cmp - $(W)/b.txt
	obj_dir/Vtb_sd_top $(W)/f1.img -w sys/machllm SP.TXT $(W)/a.txt $(W)/f2.img
	./fsck_clean.sh $(W)/f2.img && mtype -i $(W)/f2.img ::sys/machllm/sp.txt | cmp - $(W)/a.txt
	@echo "PASS: fat_write (FAT32: create, grow, shrink, empty, grow; FAT16, 4 KB clusters: a PC's file grown, shrunk; fsck.fat clean each time)"
