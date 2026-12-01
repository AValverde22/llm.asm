; Kernel parameter slots are eight bytes, with the low word used for scalars.
%define ARG(n) (0x160 + 8*(n))
%define ALU CTRL_ALU(6)
%define READY CTRL_WAIT(1,6)
%define WRITE0 CTRL_WR(0,2)
%define STORE CTRL_RD(0,2)
%macro ARG32 2
    S_MOV_C0 %1,ARG(%2),ALU
%endmacro
%macro PTR 2
    S_MOV_C0 %1,ARG(%2),ALU
    S_MOV_C0 (%1+1),ARG(%2)+4,ALU
%endmacro
%macro SPECIAL 2
    S_S2R %1,%2,WRITE0
    S_NOP READY
%endmacro
%macro LOAD 3-4 S_LDG_E
    %4 %1,%2,%3,WRITE0
    S_NOP READY
%endmacro
%macro PUT 3
    S_STG_E %1,%2,%3,STORE
    S_NOP READY
%endmacro
%macro XU 3
    S_MUFU %1,%2,%3,WRITE0
    S_NOP READY
%endmacro
%macro TOFLOAT 2
    S_I2F_S32 %1,%2,WRITE0
    S_NOP READY
%endmacro
%macro HALF 2
    S_F16_TO_F32_H0 %1,%2,ALU
%endmacro
%macro ADDR 4
    S_IMAD_WIDE_U32_I %1,%3,%4,%2,ALU
%endmacro
%macro REDUCE 3
    %assign qwen_distance 16
    %rep 5
        S_SHFL_BFLY %2,%1,qwen_distance,WRITE0
        %3 %1,%1,%2,READY
        %assign qwen_distance qwen_distance/2
    %endrep
%endmacro
%macro SIGMOID 2
    S_FMUL_I %2,%1,0xbfb8aa3b,ALU
    XU MUFU_EX2,%2,%2
    S_FADD_I %2,%2,0x3f800000,ALU
    XU MUFU_RCP,%2,%2
%endmacro
%macro KERNEL 1
    %if ($-$$) % 256
        %rep (256-(($-$$) % 256))/16
            S_NOP CTRL_YLD(0)
        %endrep
    %endif
    global %1
    %1:
%endmacro
%macro FINISH 0
    S_EXIT PRED_PT,CTRL_ALU(5)
    S_END_KERNEL
%endmacro
