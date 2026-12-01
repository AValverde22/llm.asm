BASE := ../07-gpu-sass
SHARED := ../shared
BUILD := build
ASM := nasm $(ASMFLAGS) -Werror -f elf64 -I./ -I$(BASE)/ -I$(SHARED)/
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o syscalls.o tokenizer.o)
.PHONY: all verify clean
all: $(BUILD)/qwen35
clean:
	rm -rf $(BUILD)
$(BUILD):
	mkdir -p $@
$(BUILD)/main.o: main.asm $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/kernels.o: kernels.asm kernels_decode.asm kernels_prefill.asm sass_qwen35_ext.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BASE)/nvrm_consts.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/sm86.bin
	$(DISASM) -b SM86 $(BUILD)/sm86.bin >$(BUILD)/sm86.dis
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/sm86.bin $(BUILD)/qwen35
