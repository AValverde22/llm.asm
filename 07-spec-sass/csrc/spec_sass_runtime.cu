// ============================================================================
// spec_sass_runtime.cu — SPEC-SASS Core CUDA Driver API Runtime
//
// Combines all four GPU-resident subsystems into libspec_sass.so:
//   1. GPU Jail: isolated Sandbox CUcontext (separate GMMU) + 78-SM Primary
//      Compute Green Context + Hot-Swap CUfunction Dispatch Table (<1 us swap)
//   2. Calibrated ABBA/BAAB + %clock64 Benchmarking Engine (zero bias)
//   3. 4/82-SM Hardware-Partitioned Green Context Reference Judge
//      (cuDevSmResourceSplitByCount + cuGreenCtxCreate + live %smid proof)
//   4. Mind-Git Pinned-Host KV-Cache Checkpoint / Rollback Engine
//   5. Complete Batched Qwen3-0.6B Native GGML Q4_K Decode Loop (28 layers)
//   6. Batched GPU Parallel Tempering MCMC Driver (1,024+ replicas)
// ============================================================================

#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <algorithm>
#include <vector>
#include <set>

#define CHECK_CU(call) do { \
    CUresult _r = (call); \
    if (_r != CUDA_SUCCESS) { \
        const char* _s = nullptr; \
        cuGetErrorString(_r, &_s); \
        fprintf(stderr, "[SPEC-SASS CUDA ERR] %s:%d: %s -> %d (%s)\n", \
                __FILE__, __LINE__, #call, (int)_r, _s ? _s : "?"); \
        return (int)_r; \
    } \
} while(0)

static inline double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static constexpr int MAX_SLOTS = 256;
static constexpr int MAX_COMMITS = 64;
static constexpr int MAX_LAYERS = 32;
static constexpr int POTTS_MAX_N = 512;
static constexpr int POTTS_MAX_REGS = 128;
static constexpr int POTTS_NUM_FEATS = 24;

struct MutantSlot {
    bool valid;
    bool banned;
    CUmodule mod_primary;
    CUfunction fn_primary;
    CUmodule mod_judge;
    CUfunction fn_judge;
    char func_name[64];
    int batch_cap; // 8 or 16
    double load_ms;
};

struct Qwen3LayerDev {
    CUdeviceptr q_proj;    // BlockQ4K [2048, 1024/256]
    CUdeviceptr k_proj;    // BlockQ4K [1024, 1024/256]
    CUdeviceptr v_proj;    // BlockQ4K [1024, 1024/256]
    CUdeviceptr o_proj;    // BlockQ4K [1024, 2048/256]
    CUdeviceptr gate_proj; // BlockQ4K [3072, 1024/256]
    CUdeviceptr up_proj;   // BlockQ4K [3072, 1024/256]
    CUdeviceptr down_proj; // BlockQ4K [1024, 3072/256]
    CUdeviceptr in_norm;   // float [1024]
    CUdeviceptr post_norm; // float [1024]
    CUdeviceptr q_norm;    // float [128]
    CUdeviceptr k_norm;    // float [128]
};

struct MindGitCommit {
    bool valid;
    int commit_id;
    int pos;              // last verified token position (inclusive, -1 for empty)
    int kernel_id;
    size_t kv_bytes_used; // exact bytes copied for prefix 0..pos
    void* host_kv_buf;    // pinned host memory for K+V snapshot
};

struct SpecSassEngine {
    bool initialized;
    CUdevice dev;
    int total_sms;
    int primary_sms;
    int judge_sms;
    bool green_ctx_active;

    CUgreenCtx gctx_primary;
    CUgreenCtx gctx_judge;
    CUcontext ctx_primary;
    CUcontext ctx_judge;
    CUcontext ctx_sandbox; // Isolated GMMU Jail context for untrusted CUBIN smoke tests!

    CUstream stream_primary;
    CUstream stream_judge;

    // Supporting modules (qwen3 ops + potts mcmc)
    CUmodule mod_ops_primary;
    CUmodule mod_ops_judge;
    CUmodule mod_potts;

    CUfunction fn_embed;
    CUfunction fn_rmsnorm;
    CUfunction fn_qk_rope_kv;
    CUfunction fn_gqa_attn;
    CUfunction fn_swiglu;
    CUfunction fn_res_add;
    CUfunction fn_lm_head;
    CUfunction fn_argmax;
    CUfunction fn_judge_cmp_primary;
    CUfunction fn_judge_cmp_judge;

    CUfunction fn_potts_step;
    CUfunction fn_potts_exchange;
    CUfunction fn_potts_features;

    // Hot-swap mutant dispatch table
    MutantSlot slots[MAX_SLOTS];
    int num_slots;
    int active_slot;
    int golden_slot;

    // Reusable judge scratch buffers
    CUdeviceptr d_judge_Y_ref;
    size_t judge_Y_ref_bytes;
    CUdeviceptr d_judge_stats; // 4 floats
    CUdeviceptr d_judge_smids; // max 4096 uint32
    CUdeviceptr d_bench_clk;   // max 4096 uint64

    // Qwen3-0.6B model state on GPU 2
    bool model_loaded;
    int n_layers;
    int hidden_size;
    int inter_size;
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int vocab_size;
    int max_seq;
    int batch_B;
    float rms_eps;
    float rope_theta;

    Qwen3LayerDev layers[MAX_LAYERS];
    CUdeviceptr d_embed_f16;
    CUdeviceptr d_lm_head_f16;
    CUdeviceptr d_final_norm;

    // KV Cache: single contiguous allocation [n_layers, 2, B, max_seq, n_kv_heads, head_dim] fp16
    CUdeviceptr d_kv_cache;
    size_t kv_layer_half_elems; // B * max_seq * n_kv_heads * head_dim
    size_t kv_total_bytes;

    // Activation scratch buffers
    CUdeviceptr d_x;       // [B, H]
    CUdeviceptr d_xn;      // [B, H]
    CUdeviceptr d_q;       // [B, n_q_heads * head_dim]
    CUdeviceptr d_k;       // [B, n_kv_heads * head_dim]
    CUdeviceptr d_v;       // [B, n_kv_heads * head_dim]
    CUdeviceptr d_attn;    // [B, n_q_heads * head_dim]
    CUdeviceptr d_o;       // [B, H]
    CUdeviceptr d_gate;    // [B, inter]
    CUdeviceptr d_up;      // [B, inter]
    CUdeviceptr d_down;    // [B, H]
    CUdeviceptr d_logits;  // [B, vocab]
    CUdeviceptr d_tokens;  // [B] int32
    CUdeviceptr d_max_log; // [B] float

    // Mind-Git checkpoint ring
    MindGitCommit commits[MAX_COMMITS];
    size_t commit_slot_bytes;

    // GPU Parallel Tempering MCMC buffers
    bool potts_ready;
    int potts_R;
    int potts_N;
    CUdeviceptr d_potts_prob;
    CUdeviceptr d_potts_orders;
    CUdeviceptr d_potts_inv_pos;
    CUdeviceptr d_potts_stalls;
    CUdeviceptr d_potts_yields;
    CUdeviceptr d_potts_bars;
    CUdeviceptr d_potts_reg_maps;
    CUdeviceptr d_potts_energies;
    CUdeviceptr d_potts_temps;
    CUdeviceptr d_potts_rng;
    CUdeviceptr d_potts_accepted;
    CUdeviceptr d_potts_swaps;
    CUdeviceptr d_potts_feats;
};

static SpecSassEngine G;

// Helper: ensure current context
static inline CUresult set_ctx(CUcontext c) {
    return cuCtxSetCurrent(c);
}

static inline int grid_x_for_gemm(int M, int batch_cap) {
    return (batch_cap <= 8) ? ((M + 7) / 8) : ((M + 3) / 4);
}

extern "C" {

// ============================================================================
// 1. INITIALIZATION & GREEN CONTEXT HARDWARE SM PARTITIONING
// ============================================================================
int spec_sass_init(const char* ops_cubin_path, const char* potts_cubin_path, int judge_sm_req) {
    memset(&G, 0, sizeof(G));
    CHECK_CU(cuInit(0));
    CHECK_CU(cuDeviceGet(&G.dev, 0));
    CHECK_CU(cuDeviceGetAttribute(&G.total_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, G.dev));

    // Attempt real hardware SM partitioning via CUDA 12.4+ Green Contexts (4/82 SMs for Judge, 78/82 for Primary)
    G.green_ctx_active = false;
    if (judge_sm_req > 0) {
        CUdevResource sm_res;
        if (cuDeviceGetDevResource(G.dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
            CUdevResource judge_res[1];
            CUdevResource rem_res;
            unsigned int nb = 1;
            if (cuDevSmResourceSplitByCount(judge_res, &nb, &sm_res, &rem_res, 0, (unsigned int)judge_sm_req) == CUDA_SUCCESS && nb == 1) {
                CUdevResourceDesc desc_j, desc_p;
                if (cuDevResourceGenerateDesc(&desc_j, judge_res, 1) == CUDA_SUCCESS &&
                    cuDevResourceGenerateDesc(&desc_p, &rem_res, 1) == CUDA_SUCCESS) {
                    if (cuGreenCtxCreate(&G.gctx_primary, desc_p, G.dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                        cuGreenCtxCreate(&G.gctx_judge, desc_j, G.dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                        if (cuCtxFromGreenCtx(&G.ctx_primary, G.gctx_primary) == CUDA_SUCCESS &&
                            cuCtxFromGreenCtx(&G.ctx_judge, G.gctx_judge) == CUDA_SUCCESS) {
                            G.green_ctx_active = true;
                            G.judge_sms = (int)judge_res[0].sm.smCount;
                            G.primary_sms = (int)rem_res.sm.smCount;
                        }
                    }
                }
            }
        }
    }

    if (!G.green_ctx_active) {
        CHECK_CU(cuCtxCreate_v2(&G.ctx_primary, 0, G.dev));
        G.ctx_judge = G.ctx_primary;
        G.primary_sms = G.total_sms;
        G.judge_sms = G.total_sms;
    }

    // Create dedicated isolated Sandbox Jail context (separate GMMU virtual address space)
    CHECK_CU(cuCtxCreate_v2(&G.ctx_sandbox, 0, G.dev));

    // Setup Primary context streams & helper modules
    CHECK_CU(set_ctx(G.ctx_primary));
    CHECK_CU(cuStreamCreate(&G.stream_primary, CU_STREAM_NON_BLOCKING));

    if (ops_cubin_path && ops_cubin_path[0]) {
        CHECK_CU(cuModuleLoad(&G.mod_ops_primary, ops_cubin_path));
        CHECK_CU(cuModuleGetFunction(&G.fn_embed, G.mod_ops_primary, "qwen3_embed_f16_to_f32"));
        CHECK_CU(cuModuleGetFunction(&G.fn_rmsnorm, G.mod_ops_primary, "qwen3_rmsnorm_f32"));
        CHECK_CU(cuModuleGetFunction(&G.fn_qk_rope_kv, G.mod_ops_primary, "qwen3_qk_norm_rope_kv"));
        CHECK_CU(cuModuleGetFunction(&G.fn_gqa_attn, G.mod_ops_primary, "qwen3_gqa_attention"));
        CHECK_CU(cuModuleGetFunction(&G.fn_swiglu, G.mod_ops_primary, "qwen3_swiglu_mul"));
        CHECK_CU(cuModuleGetFunction(&G.fn_res_add, G.mod_ops_primary, "qwen3_residual_add"));
        CHECK_CU(cuModuleGetFunction(&G.fn_lm_head, G.mod_ops_primary, "qwen3_lm_head_f16"));
        CHECK_CU(cuModuleGetFunction(&G.fn_argmax, G.mod_ops_primary, "qwen3_argmax_f32"));
        CHECK_CU(cuModuleGetFunction(&G.fn_judge_cmp_primary, G.mod_ops_primary, "spec_sass_judge_compare"));
    }

    if (potts_cubin_path && potts_cubin_path[0]) {
        CHECK_CU(cuModuleLoad(&G.mod_potts, potts_cubin_path));
        CHECK_CU(cuModuleGetFunction(&G.fn_potts_step, G.mod_potts, "potts_mcmc_step_kernel"));
        CHECK_CU(cuModuleGetFunction(&G.fn_potts_exchange, G.mod_potts, "potts_pt_exchange_kernel"));
        CHECK_CU(cuModuleGetFunction(&G.fn_potts_features, G.mod_potts, "potts_extract_features_kernel"));
    }

    // Allocate reusable judge + bench buffers in primary unified VA space
    G.judge_Y_ref_bytes = (size_t)16 * 8192 * sizeof(float);
    CHECK_CU(cuMemAlloc_v2(&G.d_judge_Y_ref, G.judge_Y_ref_bytes));
    CHECK_CU(cuMemAlloc_v2(&G.d_judge_stats, 4 * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_judge_smids, 4096 * sizeof(uint32_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_bench_clk, 4096 * sizeof(uint64_t)));

    // Setup Judge Green Context stream & comparator module
    CHECK_CU(set_ctx(G.ctx_judge));
    if (G.green_ctx_active) {
        CHECK_CU(cuGreenCtxStreamCreate(&G.stream_judge, G.gctx_judge, CU_STREAM_NON_BLOCKING, 0));
    } else {
        CHECK_CU(cuStreamCreate(&G.stream_judge, CU_STREAM_NON_BLOCKING));
    }
    if (ops_cubin_path && ops_cubin_path[0]) {
        if (G.ctx_judge != G.ctx_primary) {
            CHECK_CU(cuModuleLoad(&G.mod_ops_judge, ops_cubin_path));
            CHECK_CU(cuModuleGetFunction(&G.fn_judge_cmp_judge, G.mod_ops_judge, "spec_sass_judge_compare"));
        } else {
            G.mod_ops_judge = G.mod_ops_primary;
            G.fn_judge_cmp_judge = G.fn_judge_cmp_primary;
        }
    }

    CHECK_CU(set_ctx(G.ctx_primary));
    G.active_slot = -1;
    G.golden_slot = -1;
    G.initialized = true;
    return 0;
}

void spec_sass_get_hw_info(int* total_sms, int* primary_sms, int* judge_sms, int* green_active) {
    if (total_sms) *total_sms = G.total_sms;
    if (primary_sms) *primary_sms = G.primary_sms;
    if (judge_sms) *judge_sms = G.judge_sms;
    if (green_active) *green_active = G.green_ctx_active ? 1 : 0;
}

void spec_sass_shutdown() {
    if (!G.initialized) return;
    set_ctx(G.ctx_primary);
    for (int i = 0; i < MAX_COMMITS; ++i) {
        if (G.commits[i].host_kv_buf) {
            cuMemFreeHost(G.commits[i].host_kv_buf);
            G.commits[i].host_kv_buf = nullptr;
        }
    }
    for (int i = 0; i < G.num_slots; ++i) {
        if (G.slots[i].valid) {
            if (G.slots[i].mod_primary) cuModuleUnload(G.slots[i].mod_primary);
            if (G.ctx_judge != G.ctx_primary && G.slots[i].mod_judge) {
                set_ctx(G.ctx_judge);
                cuModuleUnload(G.slots[i].mod_judge);
                set_ctx(G.ctx_primary);
            }
        }
    }
    if (G.d_judge_Y_ref) cuMemFree_v2(G.d_judge_Y_ref);
    if (G.d_judge_stats) cuMemFree_v2(G.d_judge_stats);
    if (G.d_judge_smids) cuMemFree_v2(G.d_judge_smids);
    if (G.d_bench_clk) cuMemFree_v2(G.d_bench_clk);

    if (G.model_loaded) {
        for (int l = 0; l < G.n_layers; ++l) {
            cuMemFree_v2(G.layers[l].q_proj);
            cuMemFree_v2(G.layers[l].k_proj);
            cuMemFree_v2(G.layers[l].v_proj);
            cuMemFree_v2(G.layers[l].o_proj);
            cuMemFree_v2(G.layers[l].gate_proj);
            cuMemFree_v2(G.layers[l].up_proj);
            cuMemFree_v2(G.layers[l].down_proj);
            cuMemFree_v2(G.layers[l].in_norm);
            cuMemFree_v2(G.layers[l].post_norm);
            cuMemFree_v2(G.layers[l].q_norm);
            cuMemFree_v2(G.layers[l].k_norm);
        }
        cuMemFree_v2(G.d_embed_f16);
        cuMemFree_v2(G.d_lm_head_f16);
        cuMemFree_v2(G.d_final_norm);
        cuMemFree_v2(G.d_kv_cache);
        cuMemFree_v2(G.d_x); cuMemFree_v2(G.d_xn);
        cuMemFree_v2(G.d_q); cuMemFree_v2(G.d_k); cuMemFree_v2(G.d_v);
        cuMemFree_v2(G.d_attn); cuMemFree_v2(G.d_o);
        cuMemFree_v2(G.d_gate); cuMemFree_v2(G.d_up); cuMemFree_v2(G.d_down);
        cuMemFree_v2(G.d_logits); cuMemFree_v2(G.d_tokens); cuMemFree_v2(G.d_max_log);
    }

    if (G.potts_ready) {
        cuMemFree_v2(G.d_potts_prob);
        cuMemFree_v2(G.d_potts_orders);
        cuMemFree_v2(G.d_potts_inv_pos);
        cuMemFree_v2(G.d_potts_stalls);
        cuMemFree_v2(G.d_potts_yields);
        cuMemFree_v2(G.d_potts_bars);
        cuMemFree_v2(G.d_potts_reg_maps);
        cuMemFree_v2(G.d_potts_energies);
        cuMemFree_v2(G.d_potts_temps);
        cuMemFree_v2(G.d_potts_rng);
        cuMemFree_v2(G.d_potts_accepted);
        cuMemFree_v2(G.d_potts_swaps);
        cuMemFree_v2(G.d_potts_feats);
    }

    if (G.stream_primary) cuStreamDestroy_v2(G.stream_primary);
    if (G.stream_judge) cuStreamDestroy_v2(G.stream_judge);
    if (G.ctx_sandbox) cuCtxDestroy_v2(G.ctx_sandbox);
    if (G.green_ctx_active) {
        cuGreenCtxDestroy(G.gctx_judge);
        cuGreenCtxDestroy(G.gctx_primary);
    } else if (G.ctx_primary) {
        cuCtxDestroy_v2(G.ctx_primary);
    }
    G.initialized = false;
}

// ============================================================================
// 2. GPU JAIL: SANDBOX VALIDATION, MODULE LOADING & <1 US HOT-SWAP TABLE
// ============================================================================

// Smoke-test an untrusted CUBIN inside the isolated Sandbox Jail CUcontext
// (separate GMMU). If the CUBIN triggers ILLEGAL_ADDRESS / ILLEGAL_INSTRUCTION,
// the sandbox context is cleanly recycled while Primary inference & KV-cache
// remain 100% untouched!
int jail_sandbox_smoke_test(
    const void* cubin_data, size_t cubin_len,
    const char* func_name, int batch_cap,
    const void* W_host, size_t W_bytes,
    const float* X_host, int M, int K, int B,
    float* Y_out_host
) {
    (void)cubin_len;
    if (set_ctx(G.ctx_sandbox) != CUDA_SUCCESS) {
        cuCtxCreate_v2(&G.ctx_sandbox, 0, G.dev);
        set_ctx(G.ctx_sandbox);
    }
    CUmodule mod = nullptr;
    CUresult r = cuModuleLoadData(&mod, cubin_data);
    if (r != CUDA_SUCCESS) {
        set_ctx(G.ctx_primary);
        return (int)r;
    }
    CUfunction fn = nullptr;
    r = cuModuleGetFunction(&fn, mod, func_name);
    if (r != CUDA_SUCCESS) {
        cuModuleUnload(mod);
        set_ctx(G.ctx_primary);
        return (int)r;
    }
    CUdeviceptr dY = 0, dW = 0, dX = 0;
    size_t Y_bytes = (size_t)B * M * sizeof(float);
    size_t X_bytes = (size_t)B * K * sizeof(float);
    cuMemAlloc_v2(&dY, Y_bytes);
    cuMemAlloc_v2(&dW, W_bytes);
    cuMemAlloc_v2(&dX, X_bytes);
    cuMemcpyHtoD_v2(dW, W_host, W_bytes);
    cuMemcpyHtoD_v2(dX, X_host, X_bytes);

    uint64_t null_p = 0;
    void* params[8] = { &dY, &dW, &dX, &M, &K, &B, &null_p, &null_p };
    int gx = grid_x_for_gemm(M, batch_cap);
    r = cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr);
    if (r == CUDA_SUCCESS) r = cuCtxSynchronize();

    if (r == CUDA_SUCCESS && Y_out_host) {
        cuMemcpyDtoH_v2(Y_out_host, dY, Y_bytes);
    }

    if (r != CUDA_SUCCESS) {
        // Mutant crashed the Jail sandbox! Destroy & recreate isolated Sandbox context cleanly.
        cuCtxDestroy_v2(G.ctx_sandbox);
        G.ctx_sandbox = nullptr;
        cuCtxCreate_v2(&G.ctx_sandbox, 0, G.dev);
    } else {
        cuMemFree_v2(dY); cuMemFree_v2(dW); cuMemFree_v2(dX);
        cuModuleUnload(mod);
    }
    set_ctx(G.ctx_primary);
    return (int)r;
}

int jail_load_mutant(
    const void* cubin_data, size_t cubin_len,
    const char* func_name, int batch_cap,
    int is_golden, double* out_load_ms
) {
    (void)cubin_len;
    if (G.num_slots >= MAX_SLOTS) return -1;
    int slot = G.num_slots;
    MutantSlot& s = G.slots[slot];
    memset(&s, 0, sizeof(s));
    strncpy(s.func_name, func_name, sizeof(s.func_name) - 1);
    s.batch_cap = batch_cap;

    double t0 = now_ns();
    CHECK_CU(set_ctx(G.ctx_primary));
    CUresult r = cuModuleLoadData(&s.mod_primary, cubin_data);
    if (r != CUDA_SUCCESS) return -((int)r);
    r = cuModuleGetFunction(&s.fn_primary, s.mod_primary, func_name);
    if (r != CUDA_SUCCESS) {
        cuModuleUnload(s.mod_primary);
        return -((int)r);
    }
    double t1 = now_ns();
    s.load_ms = (t1 - t0) * 1e-6;

    if (is_golden) {
        if (G.ctx_judge != G.ctx_primary) {
            CHECK_CU(set_ctx(G.ctx_judge));
            r = cuModuleLoadData(&s.mod_judge, cubin_data);
            if (r != CUDA_SUCCESS) {
                set_ctx(G.ctx_primary);
                return -((int)r);
            }
            r = cuModuleGetFunction(&s.fn_judge, s.mod_judge, func_name);
            set_ctx(G.ctx_primary);
            if (r != CUDA_SUCCESS) return -((int)r);
        } else {
            s.mod_judge = s.mod_primary;
            s.fn_judge = s.fn_primary;
        }
        G.golden_slot = slot;
    }

    s.valid = true;
    s.banned = false;
    G.num_slots++;
    if (G.active_slot < 0) G.active_slot = slot;
    if (out_load_ms) *out_load_ms = s.load_ms;
    return slot;
}

int jail_swap_active(int slot_id, double* out_swap_us) {
    if (slot_id < 0 || slot_id >= G.num_slots || !G.slots[slot_id].valid || G.slots[slot_id].banned) {
        return -1;
    }
    double t0 = now_ns();
    // Atomic pointer/index flip on token boundary (zero code patching, zero page fault!)
    __atomic_store_n(&G.active_slot, slot_id, __ATOMIC_RELEASE);
    double t1 = now_ns();
    if (out_swap_us) *out_swap_us = (t1 - t0) * 1e-3;
    return 0;
}

int jail_ban_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= G.num_slots) return -1;
    G.slots[slot_id].banned = true;
    if (G.active_slot == slot_id && G.golden_slot >= 0) {
        __atomic_store_n(&G.active_slot, G.golden_slot, __ATOMIC_RELEASE);
    }
    return 0;
}

int jail_get_active_slot() { return __atomic_load_n(&G.active_slot, __ATOMIC_ACQUIRE); }
int jail_is_banned(int slot_id) {
    return (slot_id >= 0 && slot_id < G.num_slots && G.slots[slot_id].banned) ? 1 : 0;
}

// ============================================================================
// 3. CALIBRATED ABBA / BAAB BENCHMARKING + %CLOCK64 + 4/82-SM JUDGE VERIFY
// ============================================================================
struct BenchBufferSet {
    CUdeviceptr dY, dW, dX;
    int M, K, B;
    size_t W_bytes;
};

void* jail_alloc_bench_buffers(const void* W_host, size_t W_bytes, const float* X_host, int M, int K, int B) {
    set_ctx(G.ctx_primary);
    BenchBufferSet* bs = new BenchBufferSet();
    bs->M = M; bs->K = K; bs->B = B; bs->W_bytes = W_bytes;
    cuMemAlloc_v2(&bs->dY, (size_t)B * M * sizeof(float));
    cuMemAlloc_v2(&bs->dW, W_bytes);
    cuMemAlloc_v2(&bs->dX, (size_t)B * K * sizeof(float));
    cuMemcpyHtoD_v2(bs->dW, W_host, W_bytes);
    cuMemcpyHtoD_v2(bs->dX, X_host, (size_t)B * K * sizeof(float));
    return bs;
}

void jail_free_bench_buffers(void* ptr) {
    if (!ptr) return;
    set_ctx(G.ctx_primary);
    BenchBufferSet* bs = (BenchBufferSet*)ptr;
    cuMemFree_v2(bs->dY); cuMemFree_v2(bs->dW); cuMemFree_v2(bs->dX);
    delete bs;
}

static double run_timed_batch(CUfunction fn, BenchBufferSet* bs, int batch_cap, int iters, CUevent ev0, CUevent ev1) {
    uint64_t null_p = 0;
    int M = bs->M, K = bs->K, B = bs->B;
    void* params[8] = { &bs->dY, &bs->dW, &bs->dX, &M, &K, &B, &null_p, &null_p };
    int gx = grid_x_for_gemm(M, batch_cap);
    cuEventRecord(ev0, G.stream_primary);
    for (int i = 0; i < iters; ++i) {
        cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, G.stream_primary, params, nullptr);
    }
    cuEventRecord(ev1, G.stream_primary);
    cuEventSynchronize(ev1);
    float ms = 0.0f;
    cuEventElapsedTime(&ms, ev0, ev1);
    return (double)ms * 1000.0 / (double)iters;
}

static double measure_median_clk64(CUfunction fn, BenchBufferSet* bs, int batch_cap) {
    uint64_t null_p = 0;
    int M = bs->M, K = bs->K, B = bs->B;
    int gx = grid_x_for_gemm(M, batch_cap);
    void* params[8] = { &bs->dY, &bs->dW, &bs->dX, &M, &K, &B, &G.d_bench_clk, &null_p };
    cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, G.stream_primary, params, nullptr);
    cuStreamSynchronize(G.stream_primary);
    std::vector<uint64_t> clk(gx);
    cuMemcpyDtoH_v2(clk.data(), G.d_bench_clk, (size_t)gx * sizeof(uint64_t));
    std::sort(clk.begin(), clk.end());
    return (double)clk[gx / 2];
}

// out_stats[8]:
//   [0]=med_A_us, [1]=med_B_us, [2]=delta_pct ((A-B)/A*100),
//   [3]=std_A_us, [4]=std_B_us, [5]=med_clk_A, [6]=med_clk_B, [7]=max_abs_diff
int jail_bench_abba(
    int slot_a, int slot_b, void* bench_bufs,
    int rounds, int iters, double* out_stats
) {
    if (slot_a < 0 || slot_a >= G.num_slots || slot_b < 0 || slot_b >= G.num_slots) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));
    BenchBufferSet* bs = (BenchBufferSet*)bench_bufs;
    CUfunction fn_a = G.slots[slot_a].fn_primary;
    CUfunction fn_b = G.slots[slot_b].fn_primary;
    int cap_a = G.slots[slot_a].batch_cap;
    int cap_b = G.slots[slot_b].batch_cap;

    CUevent ev0, ev1;
    CHECK_CU(cuEventCreate(&ev0, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventCreate(&ev1, CU_EVENT_DEFAULT));

    // Thermal & clock steady-state warmup
    run_timed_batch(fn_a, bs, cap_a, 25, ev0, ev1);
    run_timed_batch(fn_b, bs, cap_b, 25, ev0, ev1);

    std::vector<double> ta, tb;
    for (int r = 0; r < rounds; ++r) {
        const char* seq = (r % 2 == 0) ? "ABBA" : "BAAB";
        for (int k = 0; k < 4; ++k) {
            if (seq[k] == 'A') ta.push_back(run_timed_batch(fn_a, bs, cap_a, iters, ev0, ev1));
            else               tb.push_back(run_timed_batch(fn_b, bs, cap_b, iters, ev0, ev1));
        }
    }

    auto calc_med_std = [](std::vector<double>& v, double& med, double& sd) {
        std::sort(v.begin(), v.end());
        med = v[v.size() / 2];
        double mean = 0.0;
        for (double x : v) mean += x;
        mean /= (double)v.size();
        double var = 0.0;
        for (double x : v) var += (x - mean) * (x - mean);
        sd = sqrt(var / (double)v.size());
    };

    double med_a, sd_a, med_b, sd_b;
    calc_med_std(ta, med_a, sd_a);
    calc_med_std(tb, med_b, sd_b);

    // Separate non-timed %clock64 passes (zero serialization bias in CUDA events!)
    double clk_a = measure_median_clk64(fn_a, bs, cap_a);
    double clk_b = measure_median_clk64(fn_b, bs, cap_b);

    // Exact numerical check A vs B
    size_t n_out = (size_t)bs->B * bs->M;
    std::vector<float> ya(n_out), yb(n_out);
    uint64_t null_p = 0;
    int M = bs->M, K = bs->K, B = bs->B;
    void* params[8] = { &bs->dY, &bs->dW, &bs->dX, &M, &K, &B, &null_p, &null_p };
    cuLaunchKernel(fn_a, grid_x_for_gemm(M, cap_a), 1, 1, 128, 1, 1, 0, G.stream_primary, params, nullptr);
    cuStreamSynchronize(G.stream_primary);
    cuMemcpyDtoH_v2(ya.data(), bs->dY, n_out * sizeof(float));

    cuLaunchKernel(fn_b, grid_x_for_gemm(M, cap_b), 1, 1, 128, 1, 1, 0, G.stream_primary, params, nullptr);
    cuStreamSynchronize(G.stream_primary);
    cuMemcpyDtoH_v2(yb.data(), bs->dY, n_out * sizeof(float));

    double max_diff = 0.0;
    for (size_t i = 0; i < n_out; ++i) {
        if (isnan(yb[i]) || isinf(yb[i])) { max_diff = 1e30; break; }
        double d = fabs((double)ya[i] - (double)yb[i]);
        if (d > max_diff) max_diff = d;
    }

    cuEventDestroy_v2(ev0);
    cuEventDestroy_v2(ev1);

    out_stats[0] = med_a;
    out_stats[1] = med_b;
    out_stats[2] = (med_a - med_b) / med_a * 100.0;
    out_stats[3] = sd_a;
    out_stats[4] = sd_b;
    out_stats[5] = clk_a;
    out_stats[6] = clk_b;
    out_stats[7] = max_diff;
    return 0;
}

// Run 4/82-SM Hardware-Partitioned Green Context Reference Judge against a mutant slot!
// out_stats[6]: [0]=max_abs, [1]=max_rel, [2]=nan_cnt, [3]=judge_us, [4]=unique_sms_used, [5]=primary_sms_used
int jail_judge_verify_bench(int mutant_slot, void* bench_bufs, double* out_stats, int* out_judge_smids, int max_smid_out) {
    if (mutant_slot < 0 || mutant_slot >= G.num_slots || G.golden_slot < 0) return -1;
    BenchBufferSet* bs = (BenchBufferSet*)bench_bufs;
    int M = bs->M, K = bs->K, B = bs->B;
    int cap_m = G.slots[mutant_slot].batch_cap;
    int cap_g = G.slots[G.golden_slot].batch_cap;
    int gx_m = grid_x_for_gemm(M, cap_m);
    int gx_g = grid_x_for_gemm(M, cap_g);
    uint64_t null_p = 0;

    // 1. Run mutant on Primary (78-SM) context & record its hardware %smid distribution
    CHECK_CU(set_ctx(G.ctx_primary));
    void* p_mut[8] = { &bs->dY, &bs->dW, &bs->dX, &M, &K, &B, &null_p, &G.d_judge_smids };
    CHECK_CU(cuLaunchKernel(G.slots[mutant_slot].fn_primary, gx_m, 1, 1, 128, 1, 1, 0, G.stream_primary, p_mut, nullptr));
    CHECK_CU(cuStreamSynchronize(G.stream_primary));
    std::vector<uint32_t> sm_prim(gx_m);
    cuMemcpyDtoH_v2(sm_prim.data(), G.d_judge_smids, (size_t)gx_m * sizeof(uint32_t));
    std::set<uint32_t> uniq_prim(sm_prim.begin(), sm_prim.end());

    // 2. Run Golden Reference Kernel on 4/82-SM Judge Green Context!
    CHECK_CU(set_ctx(G.ctx_judge));
    CUevent jev0, jev1;
    CHECK_CU(cuEventCreate(&jev0, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventCreate(&jev1, CU_EVENT_DEFAULT));

    void* p_ref[8] = { &G.d_judge_Y_ref, &bs->dW, &bs->dX, &M, &K, &B, &null_p, &G.d_judge_smids };
    CHECK_CU(cuEventRecord(jev0, G.stream_judge));
    CHECK_CU(cuLaunchKernel(G.slots[G.golden_slot].fn_judge, gx_g, 1, 1, 128, 1, 1, 0, G.stream_judge, p_ref, nullptr));

    // Compare Y_mut vs Y_ref directly on Judge Green Context
    int total_n = B * M;
    cuMemsetD32Async(G.d_judge_stats, 0, 4, G.stream_judge);
    void* p_cmp[4] = { &bs->dY, &G.d_judge_Y_ref, &total_n, &G.d_judge_stats };
    int cmp_grid = std::min(64, (total_n + 255) / 256);
    CHECK_CU(cuLaunchKernel(G.fn_judge_cmp_judge, cmp_grid, 1, 1, 256, 1, 1, 0, G.stream_judge, p_cmp, nullptr));
    CHECK_CU(cuEventRecord(jev1, G.stream_judge));
    CHECK_CU(cuEventSynchronize(jev1));

    float j_ms = 0.0f;
    cuEventElapsedTime(&j_ms, jev0, jev1);
    cuEventDestroy_v2(jev0); cuEventDestroy_v2(jev1);

    float h_stats[4] = {0};
    uint32_t h_nan = 0;
    cuMemcpyDtoH_v2(h_stats, G.d_judge_stats, 4 * sizeof(float));
    memcpy(&h_nan, &h_stats[3], sizeof(uint32_t));

    std::vector<uint32_t> sm_judge(gx_g);
    cuMemcpyDtoH_v2(sm_judge.data(), G.d_judge_smids, (size_t)gx_g * sizeof(uint32_t));
    std::set<uint32_t> uniq_judge(sm_judge.begin(), sm_judge.end());

    if (out_judge_smids && max_smid_out > 0) {
        int idx = 0;
        for (uint32_t s : uniq_judge) {
            if (idx < max_smid_out) out_judge_smids[idx++] = (int)s;
        }
    }

    CHECK_CU(set_ctx(G.ctx_primary));
    out_stats[0] = (double)h_stats[0];
    out_stats[1] = (double)h_stats[1];
    out_stats[2] = (double)h_nan;
    out_stats[3] = (double)j_ms * 1000.0;
    out_stats[4] = (double)uniq_judge.size();
    out_stats[5] = (double)uniq_prim.size();
    return 0;
}

// ============================================================================
// 4. QWEN3-0.6B NATIVE Q4_K MODEL LOADING & MIND-GIT KV-CACHE ENGINE
// ============================================================================
int qwen3_init_model(
    int n_layers, int hidden_size, int inter_size,
    int n_q_heads, int n_kv_heads, int head_dim,
    int vocab_size, int max_seq, int batch_B,
    float rms_eps, float rope_theta
) {
    CHECK_CU(set_ctx(G.ctx_primary));
    G.n_layers = n_layers;
    G.hidden_size = hidden_size;
    G.inter_size = inter_size;
    G.n_q_heads = n_q_heads;
    G.n_kv_heads = n_kv_heads;
    G.head_dim = head_dim;
    G.vocab_size = vocab_size;
    G.max_seq = max_seq;
    G.batch_B = batch_B;
    G.rms_eps = rms_eps;
    G.rope_theta = rope_theta;

    int q_dim = n_q_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

    // Allocate activation scratch
    CHECK_CU(cuMemAlloc_v2(&G.d_x,       (size_t)batch_B * hidden_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_xn,      (size_t)batch_B * hidden_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_q,       (size_t)batch_B * q_dim * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_k,       (size_t)batch_B * kv_dim * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_v,       (size_t)batch_B * kv_dim * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_attn,    (size_t)batch_B * q_dim * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_o,       (size_t)batch_B * hidden_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_gate,    (size_t)batch_B * inter_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_up,      (size_t)batch_B * inter_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_down,    (size_t)batch_B * hidden_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_logits,  (size_t)batch_B * vocab_size * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_tokens,  (size_t)batch_B * sizeof(int)));
    CHECK_CU(cuMemAlloc_v2(&G.d_max_log, (size_t)batch_B * sizeof(float)));

    // Contiguous KV Cache: [n_layers, 2, B, max_seq, n_kv_heads, head_dim] fp16
    G.kv_layer_half_elems = (size_t)batch_B * max_seq * n_kv_heads * head_dim;
    G.kv_total_bytes = (size_t)n_layers * 2 * G.kv_layer_half_elems * sizeof(uint16_t);
    CHECK_CU(cuMemAlloc_v2(&G.d_kv_cache, G.kv_total_bytes));
    CHECK_CU(cuMemsetD8_v2(G.d_kv_cache, 0, G.kv_total_bytes));

    // Pre-allocate 8 pinned-host Mind-Git checkpoint slots for ultra-fast DMA snapshots/rollbacks!
    G.commit_slot_bytes = G.kv_total_bytes;
    for (int i = 0; i < 8; ++i) {
        CHECK_CU(cuMemHostAlloc(&G.commits[i].host_kv_buf, G.commit_slot_bytes, CU_MEMHOSTALLOC_PORTABLE));
        G.commits[i].valid = false;
    }

    G.model_loaded = true;
    return 0;
}

int qwen3_upload_globals(const void* embed_f16, const void* lm_head_f16, const float* final_norm_f32) {
    CHECK_CU(set_ctx(G.ctx_primary));
    size_t emb_bytes = (size_t)G.vocab_size * G.hidden_size * sizeof(uint16_t);
    size_t norm_bytes = (size_t)G.hidden_size * sizeof(float);
    CHECK_CU(cuMemAlloc_v2(&G.d_embed_f16, emb_bytes));
    CHECK_CU(cuMemAlloc_v2(&G.d_lm_head_f16, emb_bytes));
    CHECK_CU(cuMemAlloc_v2(&G.d_final_norm, norm_bytes));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_embed_f16, embed_f16, emb_bytes));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_lm_head_f16, lm_head_f16, emb_bytes));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_final_norm, final_norm_f32, norm_bytes));
    return 0;
}

int qwen3_upload_layer(
    int l,
    const void* q_q4k, size_t q_bytes,
    const void* k_q4k, size_t k_bytes,
    const void* v_q4k, size_t v_bytes,
    const void* o_q4k, size_t o_bytes,
    const void* gate_q4k, size_t gate_bytes,
    const void* up_q4k, size_t up_bytes,
    const void* down_q4k, size_t down_bytes,
    const float* in_norm, const float* post_norm,
    const float* q_norm, const float* k_norm
) {
    if (l < 0 || l >= G.n_layers) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));
    Qwen3LayerDev& L = G.layers[l];
    auto up = [](CUdeviceptr& dst, const void* src, size_t bytes) -> CUresult {
        CUresult r = cuMemAlloc_v2(&dst, bytes);
        if (r != CUDA_SUCCESS) return r;
        return cuMemcpyHtoD_v2(dst, src, bytes);
    };
    CHECK_CU(up(L.q_proj, q_q4k, q_bytes));
    CHECK_CU(up(L.k_proj, k_q4k, k_bytes));
    CHECK_CU(up(L.v_proj, v_q4k, v_bytes));
    CHECK_CU(up(L.o_proj, o_q4k, o_bytes));
    CHECK_CU(up(L.gate_proj, gate_q4k, gate_bytes));
    CHECK_CU(up(L.up_proj, up_q4k, up_bytes));
    CHECK_CU(up(L.down_proj, down_q4k, down_bytes));
    CHECK_CU(up(L.in_norm, in_norm, (size_t)G.hidden_size * sizeof(float)));
    CHECK_CU(up(L.post_norm, post_norm, (size_t)G.hidden_size * sizeof(float)));
    CHECK_CU(up(L.q_norm, q_norm, (size_t)G.head_dim * sizeof(float)));
    CHECK_CU(up(L.k_norm, k_norm, (size_t)G.head_dim * sizeof(float)));
    return 0;
}

int qwen3_clear_kv() {
    CHECK_CU(set_ctx(G.ctx_primary));
    CHECK_CU(cuMemsetD8_v2(G.d_kv_cache, 0, G.kv_total_bytes));
    return 0;
}

// Mind-Git Checkpoint Commit: DMA-snapshot GPU KV-cache to pinned host slot!
// Measures exact DMA latency in ms.
int mindgit_commit(int slot_idx, int commit_id, int pos, int kernel_id, double* out_ms) {
    if (slot_idx < 0 || slot_idx >= 8 || !G.commits[slot_idx].host_kv_buf) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));
    CHECK_CU(cuStreamSynchronize(G.stream_primary));
    double t0 = now_ns();
    CHECK_CU(cuMemcpyDtoH_v2(G.commits[slot_idx].host_kv_buf, G.d_kv_cache, G.kv_total_bytes));
    double t1 = now_ns();
    G.commits[slot_idx].valid = true;
    G.commits[slot_idx].commit_id = commit_id;
    G.commits[slot_idx].pos = pos;
    G.commits[slot_idx].kernel_id = kernel_id;
    G.commits[slot_idx].kv_bytes_used = G.kv_total_bytes;
    if (out_ms) *out_ms = (t1 - t0) * 1e-6;
    return 0;
}

// Mind-Git Rollback: restore GPU KV-cache verbatim from pinned host checkpoint!
int mindgit_rollback(int slot_idx, double* out_ms) {
    if (slot_idx < 0 || slot_idx >= 8 || !G.commits[slot_idx].valid) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));
    CHECK_CU(cuStreamSynchronize(G.stream_primary));
    double t0 = now_ns();
    CHECK_CU(cuMemcpyHtoD_v2(G.d_kv_cache, G.commits[slot_idx].host_kv_buf, G.kv_total_bytes));
    double t1 = now_ns();
    if (out_ms) *out_ms = (t1 - t0) * 1e-6;
    return 0;
}

size_t mindgit_kv_total_bytes() { return G.kv_total_bytes; }

int mindgit_read_kv_bytes(void* dst_host, size_t max_bytes) {
    if (max_bytes < G.kv_total_bytes) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));
    CHECK_CU(cuStreamSynchronize(G.stream_primary));
    CHECK_CU(cuMemcpyDtoH_v2(dst_host, G.d_kv_cache, G.kv_total_bytes));
    return 0;
}

static inline CUresult launch_q4k_gemm(
    CUfunction fn, int batch_cap, CUstream st,
    CUdeviceptr dY, CUdeviceptr dW, CUdeviceptr dX,
    int M, int K, int B, CUdeviceptr d_smids
) {
    uint64_t null_p = 0;
    uint64_t sm_p = (uint64_t)d_smids;
    void* params[8] = { &dY, &dW, &dX, &M, &K, &B, &null_p, &sm_p };
    int gx = grid_x_for_gemm(M, batch_cap);
    return cuLaunchKernel(fn, gx, 1, 1, 128, 1, 1, 0, st, params, nullptr);
}

// Execute ONE complete 28-layer batched Qwen3-0.6B decode step at sequence position `pos`!
// Every single one of the 196 Q4_K linear projections dispatches through slots[active_slot].fn_primary!
// If `run_judge != 0`, launches the untouched Golden Reference kernel on the 4/82-SM Judge Green Context
// for the checked projection(s) (same input activation tensor!) and returns ULP / relative error stats!
// out_judge[5]: [0]=max_abs, [1]=max_rel, [2]=nan_cnt, [3]=judge_us, [4]=judge_unique_sms
int qwen3_decode_step(
    const int* in_tokens_host,  // [B]
    int pos,
    int run_judge,
    int judge_layer,            // which layer (0..27) to verify on 4/82-SM Judge Green Context
    int* out_next_tokens_host,  // [B]
    float* out_max_logits_host, // [B] (optional)
    double* out_step_ms,
    double* out_judge           // [5] (optional)
) {
    if (!G.model_loaded || G.active_slot < 0) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));

    int act_id = __atomic_load_n(&G.active_slot, __ATOMIC_ACQUIRE);
    CUfunction fn_gemm = G.slots[act_id].fn_primary;
    int cap = G.slots[act_id].batch_cap;
    int B = G.batch_B;
    int H = G.hidden_size;
    int I = G.inter_size;
    int q_dim = G.n_q_heads * G.head_dim;
    int kv_dim = G.n_kv_heads * G.head_dim;

    double t0 = now_ns();
    CHECK_CU(cuMemcpyHtoDAsync_v2(G.d_tokens, in_tokens_host, (size_t)B * sizeof(int), G.stream_primary));

    // 0. Embedding lookup
    {
        int total = B * H;
        void* p[5] = { &G.d_x, &G.d_embed_f16, &G.d_tokens, &B, &H };
        CHECK_CU(cuLaunchKernel(G.fn_embed, (total + 255) / 256, 1, 1, 256, 1, 1, 0, G.stream_primary, p, nullptr));
    }

    if (out_judge) { for (int k = 0; k < 5; ++k) out_judge[k] = 0.0; }

    // 28 Transformer layers
    for (int l = 0; l < G.n_layers; ++l) {
        Qwen3LayerDev& L = G.layers[l];

        // 1. Input RMSNorm
        {
            void* p[6] = { &G.d_xn, &G.d_x, &L.in_norm, &B, &H, &G.rms_eps };
            CHECK_CU(cuLaunchKernel(G.fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, G.stream_primary, p, nullptr));
        }

        // 2. Q, K, V projections via live SM86 SASS Q4_K GEMM!
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, G.stream_primary, G.d_q, L.q_proj, G.d_xn, q_dim, H, B, 0));
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, G.stream_primary, G.d_k, L.k_proj, G.d_xn, kv_dim, H, B, 0));
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, G.stream_primary, G.d_v, L.v_proj, G.d_xn, kv_dim, H, B, 0));

        // 3. QK-Norm + NeoX RoPE + write KV cache
        size_t layer_kv_off_bytes = (size_t)l * 2 * G.kv_layer_half_elems * sizeof(uint16_t);
        CUdeviceptr d_K_cache = G.d_kv_cache + layer_kv_off_bytes;
        CUdeviceptr d_V_cache = d_K_cache + G.kv_layer_half_elems * sizeof(uint16_t);
        {
            void* p[15] = {
                &G.d_q, &G.d_k, &G.d_v, &L.q_norm, &L.k_norm,
                &d_K_cache, &d_V_cache,
                &B, &G.n_q_heads, &G.n_kv_heads, &G.head_dim,
                &G.max_seq, &pos, &G.rope_theta, &G.rms_eps
            };
            CHECK_CU(cuLaunchKernel(G.fn_qk_rope_kv, B, G.n_q_heads + G.n_kv_heads, 1,
                                    G.head_dim, 1, 1, 0, G.stream_primary, p, nullptr));
        }

        // 4. Causal GQA Attention
        {
            void* p[10] = {
                &G.d_attn, &G.d_q, &d_K_cache, &d_V_cache,
                &B, &G.n_q_heads, &G.n_kv_heads, &G.head_dim, &G.max_seq, &pos
            };
            CHECK_CU(cuLaunchKernel(G.fn_gqa_attn, B, G.n_q_heads, 1,
                                    G.head_dim, 1, 1, 0, G.stream_primary, p, nullptr));
        }

        // 5. O projection + Residual
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, G.stream_primary, G.d_o, L.o_proj, G.d_attn, H, q_dim, B, 0));
        {
            int n = B * H;
            void* p[3] = { &G.d_x, &G.d_o, &n };
            CHECK_CU(cuLaunchKernel(G.fn_res_add, (n + 255) / 256, 1, 1, 256, 1, 1, 0, G.stream_primary, p, nullptr));
        }

        // 6. Post-Attn RMSNorm
        {
            void* p[6] = { &G.d_xn, &G.d_x, &L.post_norm, &B, &H, &G.rms_eps };
            CHECK_CU(cuLaunchKernel(G.fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, G.stream_primary, p, nullptr));
        }

        // 7. Gate + Up projections via live SM86 SASS Q4_K GEMM!
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, G.stream_primary, G.d_gate, L.gate_proj, G.d_xn, I, H, B, 0));
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, G.stream_primary, G.d_up, L.up_proj, G.d_xn, I, H, B, 0));

        // 8. Speculative 1/64 Reference Judge hook on 4/82-SM Green Context!
        // Compares live mutant output G.d_gate against untouched Golden Reference on 4 SMs!
        if (run_judge && l == judge_layer && G.golden_slot >= 0) {
            CHECK_CU(cuStreamSynchronize(G.stream_primary));
            double jt0 = now_ns();
            CHECK_CU(set_ctx(G.ctx_judge));
            int cap_g = G.slots[G.golden_slot].batch_cap;
            int gx_g = grid_x_for_gemm(I, cap_g);
            CHECK_CU(launch_q4k_gemm(G.slots[G.golden_slot].fn_judge, cap_g, G.stream_judge,
                                     G.d_judge_Y_ref, L.gate_proj, G.d_xn, I, H, B, G.d_judge_smids));
            int total_n = B * I;
            cuMemsetD32Async(G.d_judge_stats, 0, 4, G.stream_judge);
            void* p_cmp[4] = { &G.d_gate, &G.d_judge_Y_ref, &total_n, &G.d_judge_stats };
            int cmp_grid = std::min(64, (total_n + 255) / 256);
            CHECK_CU(cuLaunchKernel(G.fn_judge_cmp_judge, cmp_grid, 1, 1, 256, 1, 1, 0, G.stream_judge, p_cmp, nullptr));
            CHECK_CU(cuStreamSynchronize(G.stream_judge));
            double jt1 = now_ns();

            float h_stats[4] = {0};
            uint32_t h_nan = 0;
            cuMemcpyDtoH_v2(h_stats, G.d_judge_stats, 4 * sizeof(float));
            memcpy(&h_nan, &h_stats[3], sizeof(uint32_t));

            std::vector<uint32_t> sm_j(gx_g);
            cuMemcpyDtoH_v2(sm_j.data(), G.d_judge_smids, (size_t)gx_g * sizeof(uint32_t));
            std::set<uint32_t> uniq_j(sm_j.begin(), sm_j.end());

            CHECK_CU(set_ctx(G.ctx_primary));
            if (out_judge) {
                out_judge[0] = (double)h_stats[0];
                out_judge[1] = (double)h_stats[1];
                out_judge[2] = (double)h_nan;
                out_judge[3] = (jt1 - jt0) * 1e-3;
                out_judge[4] = (double)uniq_j.size();
            }
        }

        // 9. SwiGLU + Down projection + Residual
        {
            int n = B * I;
            void* p[4] = { &G.d_gate, &G.d_gate, &G.d_up, &n };
            CHECK_CU(cuLaunchKernel(G.fn_swiglu, (n + 255) / 256, 1, 1, 256, 1, 1, 0, G.stream_primary, p, nullptr));
        }
        CHECK_CU(launch_q4k_gemm(fn_gemm, cap, G.stream_primary, G.d_down, L.down_proj, G.d_gate, H, I, B, 0));
        {
            int n = B * H;
            void* p[3] = { &G.d_x, &G.d_down, &n };
            CHECK_CU(cuLaunchKernel(G.fn_res_add, (n + 255) / 256, 1, 1, 256, 1, 1, 0, G.stream_primary, p, nullptr));
        }
    }

    // Final RMSNorm + FP16 LM-Head + Argmax
    {
        void* p[6] = { &G.d_xn, &G.d_x, &G.d_final_norm, &B, &H, &G.rms_eps };
        CHECK_CU(cuLaunchKernel(G.fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, G.stream_primary, p, nullptr));
    }
    {
        int V = G.vocab_size;
        void* p[6] = { &G.d_logits, &G.d_lm_head_f16, &G.d_xn, &B, &V, &H };
        CHECK_CU(cuLaunchKernel(G.fn_lm_head, (V + 3) / 4, B, 1, 128, 1, 1, 0, G.stream_primary, p, nullptr));
    }
    {
        int V = G.vocab_size;
        void* p[5] = { &G.d_tokens, &G.d_max_log, &G.d_logits, &B, &V };
        CHECK_CU(cuLaunchKernel(G.fn_argmax, B, 1, 1, 256, 1, 1, 0, G.stream_primary, p, nullptr));
    }

    CHECK_CU(cuMemcpyDtoHAsync_v2(out_next_tokens_host, G.d_tokens, (size_t)B * sizeof(int), G.stream_primary));
    if (out_max_logits_host) {
        CHECK_CU(cuMemcpyDtoHAsync_v2(out_max_logits_host, G.d_max_log, (size_t)B * sizeof(float), G.stream_primary));
    }
    CHECK_CU(cuStreamSynchronize(G.stream_primary));
    double t1 = now_ns();
    if (out_step_ms) *out_step_ms = (t1 - t0) * 1e-6;
    return 0;
}

// ============================================================================
// 5. GPU PARALLEL TEMPERING MCMC BRIDGE (1,024+ REPLICAS ON GPU 2)
// ============================================================================
int potts_init_gpu(
    int R, int N,
    const void* prob_struct_bytes, size_t prob_size,
    const int16_t* init_orders,
    const int16_t* init_inv_pos,
    const uint8_t* init_stalls,
    const uint8_t* init_yields,
    const uint8_t* init_bars,
    const uint8_t* init_reg_maps,
    const float* temps,
    uint32_t seed
) {
    CHECK_CU(set_ctx(G.ctx_primary));
    if (G.potts_ready) {
        cuMemFree_v2(G.d_potts_prob);
        cuMemFree_v2(G.d_potts_orders);
        cuMemFree_v2(G.d_potts_inv_pos);
        cuMemFree_v2(G.d_potts_stalls);
        cuMemFree_v2(G.d_potts_yields);
        cuMemFree_v2(G.d_potts_bars);
        cuMemFree_v2(G.d_potts_reg_maps);
        cuMemFree_v2(G.d_potts_energies);
        cuMemFree_v2(G.d_potts_temps);
        cuMemFree_v2(G.d_potts_rng);
        cuMemFree_v2(G.d_potts_accepted);
        cuMemFree_v2(G.d_potts_swaps);
        cuMemFree_v2(G.d_potts_feats);
    }

    G.potts_R = R;
    G.potts_N = N;
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_prob, prob_size));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_prob, prob_struct_bytes, prob_size));

    CHECK_CU(cuMemAlloc_v2(&G.d_potts_orders,   (size_t)R * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_inv_pos,  (size_t)R * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_stalls,   (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_yields,   (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_bars,     (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_reg_maps, (size_t)R * POTTS_MAX_REGS * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_energies, (size_t)R * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_temps,    (size_t)R * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_rng,      (size_t)R * sizeof(uint32_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_accepted, (size_t)R * sizeof(uint64_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_swaps,    sizeof(uint64_t)));
    CHECK_CU(cuMemAlloc_v2(&G.d_potts_feats,    (size_t)R * POTTS_NUM_FEATS * sizeof(float)));

    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_orders,   init_orders,   (size_t)R * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_inv_pos,  init_inv_pos,  (size_t)R * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_stalls,   init_stalls,   (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_yields,   init_yields,   (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_bars,     init_bars,     (size_t)R * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_reg_maps, init_reg_maps, (size_t)R * POTTS_MAX_REGS * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_temps,    temps,         (size_t)R * sizeof(float)));

    std::vector<float> init_e(R, 1e30f);
    std::vector<uint32_t> rngs(R);
    for (int i = 0; i < R; ++i) rngs[i] = seed ^ (uint32_t)(i * 2654435761u + 17u);
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_energies, init_e.data(), (size_t)R * sizeof(float)));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_rng,      rngs.data(),   (size_t)R * sizeof(uint32_t)));
    CHECK_CU(cuMemsetD8_v2(G.d_potts_accepted, 0, (size_t)R * sizeof(uint64_t)));
    CHECK_CU(cuMemsetD8_v2(G.d_potts_swaps, 0, sizeof(uint64_t)));

    G.potts_ready = true;
    return 0;
}

int potts_update_problem(const void* prob_struct_bytes, size_t prob_size) {
    if (!G.potts_ready) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));
    CHECK_CU(cuMemcpyHtoD_v2(G.d_potts_prob, prob_struct_bytes, prob_size));
    // Re-evaluate all replica energies under updated Potts Hamiltonian theta!
    void* p[10] = {
        &G.d_potts_prob, &G.d_potts_orders, &G.d_potts_inv_pos,
        &G.d_potts_stalls, &G.d_potts_yields, &G.d_potts_bars,
        &G.d_potts_reg_maps, &G.d_potts_feats, &G.d_potts_energies, &G.potts_R
    };
    int gx = (G.potts_R + 127) / 128;
    CHECK_CU(cuLaunchKernel(G.fn_potts_features, gx, 1, 1, 128, 1, 1, 0, G.stream_primary, p, nullptr));
    CHECK_CU(cuStreamSynchronize(G.stream_primary));
    return 0;
}

int potts_extract_features_batch(
    int count,
    const void* prob_struct_bytes, size_t prob_size,
    const int16_t* orders, const int16_t* inv_pos,
    const uint8_t* stalls, const uint8_t* yields,
    const uint8_t* bars, const uint8_t* reg_maps,
    float* out_features, float* out_energies
) {
    CHECK_CU(set_ctx(G.ctx_primary));
    CUdeviceptr d_prob, d_ord, d_inv, d_st, d_yl, d_br, d_rm, d_ft, d_en;
    CHECK_CU(cuMemAlloc_v2(&d_prob, prob_size));
    CHECK_CU(cuMemAlloc_v2(&d_ord,  (size_t)count * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemAlloc_v2(&d_inv,  (size_t)count * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemAlloc_v2(&d_st,   (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&d_yl,   (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&d_br,   (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&d_rm,   (size_t)count * POTTS_MAX_REGS * sizeof(uint8_t)));
    CHECK_CU(cuMemAlloc_v2(&d_ft,   (size_t)count * POTTS_NUM_FEATS * sizeof(float)));
    CHECK_CU(cuMemAlloc_v2(&d_en,   (size_t)count * sizeof(float)));

    CHECK_CU(cuMemcpyHtoD_v2(d_prob, prob_struct_bytes, prob_size));
    CHECK_CU(cuMemcpyHtoD_v2(d_ord, orders, (size_t)count * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_inv, inv_pos, (size_t)count * POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_st,  stalls, (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_yl,  yields, (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_br,  bars, (size_t)count * POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyHtoD_v2(d_rm,  reg_maps, (size_t)count * POTTS_MAX_REGS * sizeof(uint8_t)));

    void* p[10] = { &d_prob, &d_ord, &d_inv, &d_st, &d_yl, &d_br, &d_rm, &d_ft, &d_en, &count };
    int gx = (count + 127) / 128;
    CHECK_CU(cuLaunchKernel(G.fn_potts_features, gx, 1, 1, 128, 1, 1, 0, G.stream_primary, p, nullptr));
    CHECK_CU(cuStreamSynchronize(G.stream_primary));

    CHECK_CU(cuMemcpyDtoH_v2(out_features, d_ft, (size_t)count * POTTS_NUM_FEATS * sizeof(float)));
    if (out_energies) CHECK_CU(cuMemcpyDtoH_v2(out_energies, d_en, (size_t)count * sizeof(float)));

    cuMemFree_v2(d_prob); cuMemFree_v2(d_ord); cuMemFree_v2(d_inv);
    cuMemFree_v2(d_st); cuMemFree_v2(d_yl); cuMemFree_v2(d_br);
    cuMemFree_v2(d_rm); cuMemFree_v2(d_ft); cuMemFree_v2(d_en);
    return 0;
}

int potts_run_pt_rounds(
    int rounds, int steps_per_round,
    float* out_energies,
    double* out_ms,
    uint64_t* out_total_proposals,
    uint64_t* out_total_accepted,
    uint64_t* out_total_swaps
) {
    if (!G.potts_ready) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));
    int R = G.potts_R;
    int N = G.potts_N;
    int gx_step = (R + 127) / 128;
    int gx_exch = ((R / 2) + 127) / 128;

    CHECK_CU(cuMemsetD8_v2(G.d_potts_accepted, 0, (size_t)R * sizeof(uint64_t)));
    CHECK_CU(cuMemsetD8_v2(G.d_potts_swaps, 0, sizeof(uint64_t)));

    double t0 = now_ns();
    for (int rd = 0; rd < rounds; ++rd) {
        void* p_step[12] = {
            &G.d_potts_prob, &G.d_potts_orders, &G.d_potts_inv_pos,
            &G.d_potts_stalls, &G.d_potts_yields, &G.d_potts_bars,
            &G.d_potts_reg_maps, &G.d_potts_energies, &G.d_potts_temps,
            &G.d_potts_rng, &G.d_potts_accepted, &R
        };
        // Note: potts_mcmc_step_kernel has 13 args; pass steps_per_round properly
        void* p_step13[13] = {
            &G.d_potts_prob, &G.d_potts_orders, &G.d_potts_inv_pos,
            &G.d_potts_stalls, &G.d_potts_yields, &G.d_potts_bars,
            &G.d_potts_reg_maps, &G.d_potts_energies, &G.d_potts_temps,
            &G.d_potts_rng, &G.d_potts_accepted, &R, &steps_per_round
        };
        (void)p_step;
        CHECK_CU(cuLaunchKernel(G.fn_potts_step, gx_step, 1, 1, 128, 1, 1, 0, G.stream_primary, p_step13, nullptr));

        int parity = rd & 1;
        void* p_exch[13] = {
            &G.d_potts_orders, &G.d_potts_inv_pos, &G.d_potts_stalls,
            &G.d_potts_yields, &G.d_potts_bars, &G.d_potts_reg_maps,
            &G.d_potts_energies, &G.d_potts_temps, &G.d_potts_rng,
            &G.d_potts_swaps, &R, &N, &parity
        };
        CHECK_CU(cuLaunchKernel(G.fn_potts_exchange, gx_exch, 1, 1, 128, 1, 1, 0, G.stream_primary, p_exch, nullptr));
    }
    CHECK_CU(cuStreamSynchronize(G.stream_primary));
    double t1 = now_ns();

    if (out_energies) {
        CHECK_CU(cuMemcpyDtoH_v2(out_energies, G.d_potts_energies, (size_t)R * sizeof(float)));
    }
    std::vector<uint64_t> acc(R);
    CHECK_CU(cuMemcpyDtoH_v2(acc.data(), G.d_potts_accepted, (size_t)R * sizeof(uint64_t)));
    uint64_t tot_acc = 0;
    for (uint64_t x : acc) tot_acc += x;
    uint64_t tot_swaps = 0;
    CHECK_CU(cuMemcpyDtoH_v2(&tot_swaps, G.d_potts_swaps, sizeof(uint64_t)));

    if (out_ms) *out_ms = (t1 - t0) * 1e-6;
    if (out_total_proposals) *out_total_proposals = (uint64_t)R * (uint64_t)rounds * (uint64_t)steps_per_round;
    if (out_total_accepted) *out_total_accepted = tot_acc;
    if (out_total_swaps) *out_total_swaps = tot_swaps;
    return 0;
}

int potts_read_replica(
    int r,
    int16_t* out_order, uint8_t* out_stall, uint8_t* out_yield,
    uint8_t* out_bar, uint8_t* out_reg_map, float* out_energy
) {
    if (!G.potts_ready || r < 0 || r >= G.potts_R) return -1;
    CHECK_CU(set_ctx(G.ctx_primary));
    CHECK_CU(cuMemcpyDtoH_v2(out_order,   G.d_potts_orders   + (size_t)r * POTTS_MAX_N * sizeof(int16_t), POTTS_MAX_N * sizeof(int16_t)));
    CHECK_CU(cuMemcpyDtoH_v2(out_stall,   G.d_potts_stalls   + (size_t)r * POTTS_MAX_N * sizeof(uint8_t), POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyDtoH_v2(out_yield,   G.d_potts_yields   + (size_t)r * POTTS_MAX_N * sizeof(uint8_t), POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyDtoH_v2(out_bar,     G.d_potts_bars     + (size_t)r * POTTS_MAX_N * sizeof(uint8_t), POTTS_MAX_N * sizeof(uint8_t)));
    CHECK_CU(cuMemcpyDtoH_v2(out_reg_map, G.d_potts_reg_maps + (size_t)r * POTTS_MAX_REGS * sizeof(uint8_t), POTTS_MAX_REGS * sizeof(uint8_t)));
    if (out_energy) CHECK_CU(cuMemcpyDtoH_v2(out_energy, G.d_potts_energies + (size_t)r * sizeof(float), sizeof(float)));
    return 0;
}

} // extern "C"
