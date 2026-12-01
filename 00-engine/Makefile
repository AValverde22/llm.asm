# 00-engine — Pure x86-64 NASM + Hand-Assembled SM86 SASS LLM Inference Engine
# Zero libc. Zero libcuda.so. Zero nvcc/ptxas. Built ONLY with nasm + ld.

BIN := bin

CORE_BINS := \
	$(BIN)/asm-llm-gpu \
	$(BIN)/qwen35 \
	$(BIN)/multi-arch \
	$(BIN)/asm-llm-server \
	$(BIN)/llm-asm \
	$(BIN)/asm-llm-gpu-os \
	$(BIN)/BOOTX64.EFI

.PHONY: all engine extra verify-static test-cpu clean help FORCE

all: engine

engine: $(CORE_BINS)
	@ls -lh $(CORE_BINS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/asm-llm-gpu: FORCE | $(BIN)
	$(MAKE) -C dense
	cp -f dense/build/asm-llm-gpu $@

$(BIN)/qwen35: FORCE | $(BIN)
	$(MAKE) -C qwen35-moe
	cp -f qwen35-moe/build/qwen35 $@

$(BIN)/multi-arch: FORCE | $(BIN)
	$(MAKE) -C multi-arch
	cp -f multi-arch/build/multi-arch $@

$(BIN)/asm-llm-server: FORCE | $(BIN)
	$(MAKE) -C http-server
	cp -f http-server/build/asm-llm-server $@

$(BIN)/llm-asm: FORCE | $(BIN)
	$(MAKE) -C cli
	cp -f cli/build/llm-asm $@

$(BIN)/asm-llm-gpu-os: FORCE | $(BIN)
	$(MAKE) -C boot-iso
	cp -f boot-iso/build/asm-llm-gpu-os $@

$(BIN)/BOOTX64.EFI: FORCE | $(BIN)
	$(MAKE) -C uefi-baremetal
	cp -f uefi-baremetal/build/BOOTX64.EFI $@

extra: engine
	$(MAKE) -C dense/q4k
	$(MAKE) -C scheduler
	$(MAKE) -C quant-lab
	$(MAKE) -C boot-studio

verify-static: engine
	@for b in $(BIN)/asm-llm-gpu $(BIN)/qwen35 $(BIN)/multi-arch $(BIN)/asm-llm-server $(BIN)/llm-asm $(BIN)/asm-llm-gpu-os; do \
		echo "=== $$b ==="; \
		file "$$b"; \
		! readelf -lW "$$b" | grep -q INTERP; \
		readelf -lW "$$b" | grep GNU_STACK; \
		! readelf -lW "$$b" | grep GNU_STACK | grep -q RWE; \
	done
	@file $(BIN)/BOOTX64.EFI

test-cpu: engine
	$(MAKE) -C http-server test
	$(MAKE) -C cli test
	$(MAKE) -C scheduler test

clean:
	rm -rf $(BIN)
	for d in dense dense/q4k qwen35-moe multi-arch http-server cli boot-iso uefi-baremetal scheduler quant-lab boot-studio; do \
		$(MAKE) -C $$d clean 2>/dev/null || rm -rf $$d/build; \
	done

help:
	@echo "00-engine targets:"
	@echo "  make              - Build all core pure-NASM binaries into 00-engine/bin/"
	@echo "  make extra        - Also build dense/q4k, scheduler, quant-lab, boot-studio"
	@echo "  make verify-static- Verify zero libc / zero dynamic loader / RW GNU_STACK"
	@echo "  make test-cpu     - Run CPU test suites (http-server, cli, scheduler)"
	@echo "  make clean        - Remove bin/ and all build/ artifacts"
