SHELL := /bin/bash
export TMPDIR := $(CURDIR)/build
GPU := r610_rpc radix3 vbios_fwsec gmmu_v2
OBJECTS := $(addprefix build/,$(addsuffix .o,$(GPU)))
FIRMWARE ?= /lib/firmware/nvidia/610.43.02/gsp_ga10x.bin
MODEL ?= /mnt/ssd/models/qwen3-0.6b/asm-q8_0/qwen3-0.6b-q8_0-fp16s.asmbin
NVIDIA ?= build/open-gpu-kernel-modules-610.43.02
.PHONY: all media boot verify
all: build/BOOTX64.EFI build/libgpu.so
build:
	mkdir -p $@
build/manifest.inc: tests/fixtures.py $(MODEL) $(FIRMWARE) | build
	python3 $< "$(MODEL)" "$(FIRMWARE)"
build/ga102_blobs.inc: tests/extract_ga102_blobs.py | build
	python3 $< "$(NVIDIA)" $@
build/BOOTX64.EFI: loader.asm $(wildcard *.inc gpu/* tests/*.inc) build/manifest.inc build/ga102_blobs.inc
	nasm -Wall -Werror $(NASMFLAGS) -f bin $< -o $@
build/%.o: gpu/%.asm gpu/r610_structs.inc | build
	nasm -Wall -Werror -f elf64 $< -o $@
build/libgpu.so: $(OBJECTS)
	ld -shared -z noexecstack -o $@ $^
media: build/BOOTX64.EFI
	bash tests/media.sh
boot: media
	python3 tests/boot.py iso
	python3 tests/boot.py img
	python3 tests/boot.py img reboot
	python3 tests/boot.py img corrupt
build/native: tests/native.asm tests/shared.inc $(OBJECTS)
	nasm -Wall -Werror -f elf64 $< -o build/native.o
	ld -z noexecstack -o $@ build/native.o $(OBJECTS)
verify: build/libgpu.so build/native
	build/native "$(FIRMWARE)"
	PYTHONDONTWRITEBYTECODE=1 python3 tests/verify.py "$(FIRMWARE)" "$(NVIDIA)"
