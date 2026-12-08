"""Comprehensive Unit, Hardware Isolation, ABBA/BAAB, Fault-Injection & Bit-Exactness Suite.

Run on GPU 2 with coexistence lock:
  CUDA_VISIBLE_DEVICES=2 flock /tmp/gpu2_bench.lock python3 -m unittest -v tests/test_spec_sass.py
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from spec_sass.potts_surrogate import PottsSurrogateOptimizer
from spec_sass.qwen3_q4k import (
    Qwen3Tokenizer,
    SpecSassDecoder,
    dequantize_q4k_cpu,
    prepare_or_load_qwen3_q4k,
    quantize_f32_to_q4k,
    upload_qwen3_to_gpu,
)
from spec_sass.runtime_bridge import SpecSassRuntime
from spec_sass.sass_mutator import ControlWord, SM86CubinMutator

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build"
MODEL_DIR = Path("/mnt/ssd/models/qwen3-0.6b/bf16")
Q4K_CACHE = Path("/mnt/nvme/projects/spec-sass/cache/qwen3_0.6b_q4k.pack")


class TestSpecSassEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = SpecSassRuntime(BUILD_DIR, judge_sms=4)
        cls.mut_o1 = SM86CubinMutator(BUILD_DIR / "q4k_gemm_sm86_O1.cubin", "q4k_gemm_b8")
        cls.mut_o3 = SM86CubinMutator(BUILD_DIR / "q4k_gemm_sm86_O3.cubin", "q4k_gemm_b8")
        cls.slot_o3, cls.ld_o3 = cls.rt.load_mutant(
            cls.mut_o3.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=True
        )
        cls.slot_o1, cls.ld_o1 = cls.rt.load_mutant(
            cls.mut_o1.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt.close()

    def test_01_control_word_matches_engine_codec(self) -> None:
        """ControlWord encoding matches 00-engine/tools/sass-toolchain/codec.py bit-for-bit."""
        for st in (0, 1, 4, 11, 12, 15):
            for yh in (0, 1):
                for wr in (0, 3, 5, 7):
                    for rd in (0, 7):
                        for wt in (0, 1, 0x15, 0x3F):
                            for ru in (0, 1, 4, 7):
                                cw = ControlWord(st, yh, wr, rd, wt, ru)
                                self.assertTrue(cw.verify_matches_engine_codec())
                                dec = ControlWord.decode_hi(cw.encode_hi_bits())
                                self.assertEqual(dec.stall, st)
                                self.assertEqual(dec.yield_hint, 1 if st >= 12 else yh)
                                self.assertEqual(dec.wr, wr)
                                self.assertEqual(dec.rd, rd)
                                self.assertEqual(dec.wait, wt)
                                self.assertEqual(dec.reuse, ru)

    def test_02_q4k_quant_dequant_and_gpu_parity(self) -> None:
        """SM86 Q4_K GEMM B=8 matches exact GGML FP32 CPU reference on GPU 2."""
        rng = np.random.default_rng(77)
        M, K, B = 256, 512, 8
        W_f32 = rng.standard_normal((M, K), dtype=np.float32) * 0.2
        W_q4k = quantize_f32_to_q4k(W_f32)
        W_deq = dequantize_q4k_cpu(W_q4k, M, K)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        Y_cpu = X @ W_deq.T

        rc, Y_gpu = self.rt.sandbox_smoke_test(
            self.mut_o3.orig_cubin, "q4k_gemm_b8", 8, W_q4k, X, M, K, B
        )
        self.assertEqual(rc, 0)
        max_abs = float(np.max(np.abs(Y_gpu - Y_cpu)))
        rel_l2 = float(np.linalg.norm(Y_gpu - Y_cpu) / (np.linalg.norm(Y_cpu) + 1e-9))
        self.assertLess(max_abs, 1e-4, f"Q4_K GPU vs CPU max_abs={max_abs}")
        self.assertLess(rel_l2, 1e-5, f"Q4_K GPU vs CPU rel_l2={rel_l2}")

    def test_03_dag_reordering_bank_swizzle_and_nvdisasm(self) -> None:
        """All SM86 mutation classes (order, barriers, stalls, yield, reuse, bank swizzle)
        disassemble cleanly via nvdisasm and execute bit-exact on GPU 2."""
        st = self.mut_o3.baseline_state()
        st.order = self.mut_o3.list_schedule(w_ldg=220, w_lds=80, w_depth=12, w_ffma=5, lds_cooldown=2)
        self.assertTrue(self.mut_o3.verify_dag_legal(st.order))
        # Apply bijective register-bank swizzle if BB-local registers exist
        if len(self.mut_o3.swizzlable_regs) >= 2:
            r0, r1 = self.mut_o3.swizzlable_regs[0], self.mut_o3.swizzlable_regs[1]
            st.reg_map[r0], st.reg_map[r1] = r1, r0

        cb, stats = self.mut_o3.emit_cubin(st, respect_state_stalls=False, enable_reuse=True, lds_implicit_threshold=0)
        ok, err = self.mut_o3.verify_cubin_nvdisasm(cb)
        self.assertTrue(ok, f"nvdisasm failed: {err}")

        rng = np.random.default_rng(11)
        M, K, B = 512, 1024, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.2)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        rc0, Y_ref = self.rt.sandbox_smoke_test(self.mut_o3.orig_cubin, "q4k_gemm_b8", 8, W_q4k, X, M, K, B)
        rc1, Y_mut = self.rt.sandbox_smoke_test(cb, "q4k_gemm_b8", 8, W_q4k, X, M, K, B)
        self.assertEqual(rc0, 0)
        self.assertEqual(rc1, 0)
        self.assertTrue(np.array_equal(Y_ref.view(np.uint32), Y_mut.view(np.uint32)))

    def test_04_green_ctx_4sm_isolation_and_fault_detection(self) -> None:
        """4/82-SM Green Context executes Judge exclusively on <=4 hardware SMs (%smid proof)
        and catches stripped-LDS-wait silent RAW corruption."""
        hw = self.rt.hw_info()
        self.assertTrue(hw["green_ctx_active"])
        self.assertEqual(hw["judge_sms"], 4)

        rng = np.random.default_rng(19)
        M, K, B = 2048, 1024, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.2)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        bh = self.rt.alloc_bench_buffers(W_q4k, X, M, K, B)
        try:
            j_clean = self.rt.judge_verify_bench(self.slot_o1, bh)
            self.assertLessEqual(j_clean.judge_unique_sms, 4)
            self.assertGreater(j_clean.primary_unique_sms, 4)
            self.assertFalse(j_clean.diverged())

            fault_cb, meta = self.mut_o3.emit_fault_injected_cubin(self.mut_o3.baseline_state(), "strip_lds_wait")
            self.assertGreater(meta["num_patched_sites"], 0)
            slot_fault, _ = self.rt.load_mutant(fault_cb, "q4k_gemm_b8", batch_cap=8)
            j_fault = self.rt.judge_verify_bench(slot_fault, bh)
            self.assertLessEqual(j_fault.judge_unique_sms, 4)
            self.assertTrue(j_fault.diverged(), f"Expected fault divergence, got {j_fault}")

            # Verify <5 us atomic hot-swap & banlist enforcement
            sw_us = self.rt.swap_active(self.slot_o3)
            self.assertLess(sw_us, 5.0)
            self.rt.ban_slot(slot_fault)
            self.assertTrue(self.rt.is_banned(slot_fault))
            with self.assertRaises(RuntimeError):
                self.rt.swap_active(slot_fault)
        finally:
            self.rt.free_bench_buffers(bh)

    def test_05_potts_parallel_tempering_abba_speedup(self) -> None:
        """Potts/Ising + GPU Parallel Tempering MCMC achieves ABBA-verified speedup on GPU 2."""
        rng = np.random.default_rng(31)
        M, K, B = 4096, 2048, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.2)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        bh = self.rt.alloc_bench_buffers(W_q4k, X, M, K, B)
        try:
            cons_st = self.mut_o3.conservative_sass_state()
            cons_cb, _ = self.mut_o3.emit_cubin(cons_st, respect_state_stalls=True, enable_reuse=False, lds_implicit_threshold=0)
            slot_cons, _ = self.rt.load_mutant(cons_cb, "q4k_gemm_b8", batch_cap=8)

            opt = PottsSurrogateOptimizer(self.mut_o3, self.rt, bh, batch_cap=8, num_replicas=512, seed=99)
            rep = opt.optimize(
                baseline_slot=slot_cons,
                baseline_state=cons_st,
                n_cal=14,
                hil_rounds=2,
                pt_rounds_per_hil=6,
                pt_steps_per_round=10,
                topk_per_hil=4,
                abba_iters_fast=20,
                abba_iters_final=40,
                lds_implicit_threshold=0,
            )
            self.assertTrue(rep.abba_final.exact)
            self.assertGreater(rep.abba_final.delta_pct, 5.0, f"Expected >5% speedup vs conservative SASS, got {rep.abba_final}")
            self.assertGreater(rep.total_mcmc_proposals, 50_000)
        finally:
            self.rt.free_bench_buffers(bh)

    def test_06_qwen3_live_fault_injection_mindgit_bit_exact_sha256(self) -> None:
        """Live Qwen3-0.6B decode catches injected LDS fault via 1/64 Judge, rolls back
        KV-cache via Mind-Git, replays cleanly, and matches Golden SHA-256 bit-for-bit!"""
        if not MODEL_DIR.exists():
            self.skipTest("Qwen3-0.6B model directory not present")
        cfg, pack = prepare_or_load_qwen3_q4k(MODEL_DIR, Q4K_CACHE)
        tok = Qwen3Tokenizer(MODEL_DIR)
        upload_qwen3_to_gpu(self.rt, cfg, pack, batch_B=8, max_seq=192)

        prompts = [tok.encode(f"Test prompt {i}: GPU SASS scheduling improves")[:8] for i in range(8)]
        dec = SpecSassDecoder(self.rt, tok, batch_B=8, golden_slot=self.slot_o3, judge_window=32, seed=1234)

        golden = dec.run_decode(prompts, gen_steps=48, initial_slot=self.slot_o3, enable_judge=False)

        fault_cb, _ = self.mut_o3.emit_fault_injected_cubin(self.mut_o3.baseline_state(), "strip_lds_wait")
        slot_fault, _ = self.rt.load_mutant(fault_cb, "q4k_gemm_b8", batch_cap=8)

        recovered = dec.run_decode(
            prompts, gen_steps=48, initial_slot=self.slot_o1,
            swap_schedule={16: slot_fault}, enable_judge=True,
        )
        self.assertTrue(recovered.fault_caught)
        self.assertIn(slot_fault, recovered.banned_slots)
        self.assertGreater(recovered.mindgit_rollbacks, 0)
        self.assertEqual(recovered.sha256_tokens, golden.sha256_tokens)
        self.assertEqual(recovered.sha256_kv, golden.sha256_kv)

    def test_07_sandbox_jail_contains_crashing_mutant(self) -> None:
        """GPU Jail process+GMMU isolated sandbox contains a hard-faulting SASS mutant
        (corrupted opcode / ILLEGAL_INSTRUCTION) without damaging Primary context!"""
        import struct
        bad = bytearray(self.mut_o3.orig_cubin)
        # Corrupt one instruction word in compute BB to trigger CUDA_ERROR_ILLEGAL_INSTRUCTION
        off = self.mut_o3.text_off + self.mut_o3.bb[0].pc
        struct.pack_into("<QQ", bad, off, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF)
        rng = np.random.default_rng(5)
        M, K, B = 128, 256, 8
        W_q4k = quantize_f32_to_q4k(rng.standard_normal((M, K), dtype=np.float32) * 0.1)
        X = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
        rc, _ = self.rt.sandbox_smoke_test(
            bytes(bad), "q4k_gemm_b8", 8, W_q4k, X, M, K, B, isolate_process=True
        )
        self.assertNotEqual(rc, 0, "Expected corrupted SASS to fail inside Sandbox Jail")
        # Verify parent Primary & Sandbox contexts remain 100% healthy after hard fault containment!
        rc_ok, _ = self.rt.sandbox_smoke_test(
            self.mut_o3.orig_cubin, "q4k_gemm_b8", 8, W_q4k, X, M, K, B, isolate_process=False
        )
        self.assertEqual(rc_ok, 0, "Parent CUDA context was not isolated from sandbox fault!")


if __name__ == "__main__":
    unittest.main()
