# Phase 07: Pure x86-64 NASM + Hand-Assembled Ampere SM86 SASS GPU Engine
# Zero libcuda.so. Zero libc. Zero nvcc. Zero ptxas. Built ONLY with nasm + ld.

NASM      := nasm
LD        := ld
SHARED    := ../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I$(SHARED)
LDFLAGS   := -static -nostdlib --gc-sections -s

OBJS := \
	$(BUILD)/nvrm.o \
	$(BUILD)/kernels_sm86.o \
	$(BUILD)/gpu_model.o \
	$(BUILD)/main.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/math.o

.PHONY: all clean test-hello

all: $(BUILD)/asm-llm-gpu

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: nvrm.asm nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/kernels_sm86.o: kernels_sm86.asm kernels_prefill_sm86.asm sass_sm86.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gpu_model.o: gpu_model.asm nvrm_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/main.o: main.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-gpu: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

test-hello: $(BUILD)/nvrm.o | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $(BUILD)/test_hello.o test_hello.asm
	$(LD) $(LDFLAGS) -o $(BUILD)/test_hello $(BUILD)/nvrm.o $(BUILD)/test_hello.o
	$(BUILD)/test_hello

clean:
	rm -rf $(BUILD)
