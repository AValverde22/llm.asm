# Target profile: NVIDIA Ada Lovelace AD10x (SM89) — CONTRIBUTOR SCAFFOLD
# Target SKUs: RTX 4090 (2684), 4080 Super (2702), 4080 (2704), 4070 Ti (2782), L40S (26B9)
# Status: HELP WANTED (PR #1 candidate — shares R610 GSP flow + BooterLoad with GA10x!)
# See 00-engine/PORTING_GPU.md for exact delta from nvidia-ga10x.

TARGET_NAME       := nvidia-ad10x
GPU_VENDOR        := nvidia
GPU_ISA           := sm89
GPU_DRIVER        := nvidia_ad10x
GSP_FIRMWARE      ?= /lib/firmware/nvidia/610.43.02/gsp_ga10x.bin
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_AD10X
