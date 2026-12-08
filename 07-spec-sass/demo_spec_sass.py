#!/usr/bin/env python3
"""SPEC-SASS Live Demo & Real-Time Terminal HUD (RTX 3090 SM86, GPU 2).

Demonstrates all four SPEC-SASS subsystems live on real silicon:
  1. SM86 Binary SASS Mutator + GPU Jail (isolated GMMU sandbox + <1 us pointer hot-swap)
  2. Hardware-Grounded Potts/Ising Surrogate + 1,024-Replica GPU Parallel Tempering MCMC
     with ABBA/BAAB + A/A noise-floor verified speedup on native GGML Q4_K GEMM (B=8)
  3. Live 28-layer Qwen3-0.6B Native Q4_K Batched Decode with 1/64 Randomized-Phase
     4/82-SM Hardware Green Context Reference Judge + Mind-Git KV-Cache Rollback
  4. Live Fault Injection (stripped LDS scoreboard wait -> silent RAW race) caught
     by the Judge, banned, rolled back via Mind-Git, replayed cleanly, and proven
     100% BIT-EXACT (SHA-256 of full token stream AND full final GPU KV-cache!).

Usage (always wrap with GPU 2 lock per coexistence protocol):
  CUDA_VISIBLE_DEVICES=2 flock /tmp/gpu2_bench.lock python3 demo_spec_sass.py
  CUDA_VISIBLE_DEVICES=2 flock /tmp/gpu2_bench.lock python3 demo_spec_sass.py --plain --fast
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from spec_sass.potts_surrogate import PottsSurrogateOptimizer
from spec_sass.qwen3_q4k import (
    Qwen3Tokenizer,
    SpecSassDecoder,
    prepare_or_load_qwen3_q4k,
    upload_qwen3_to_gpu,
)
from spec_sass.runtime_bridge import SpecSassRuntime
from spec_sass.sass_mutator import SM86CubinMutator

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    HAS_RICH = True
except Exception:
    HAS_RICH = False


PROMPTS_B8 = [
    "Why do register bank conflicts stall GPU warps? Answer:",
    "How does shared memory differ from global memory on GPUs?",
    "In computer architecture, speculative execution recovers from errors by",
    "Quantizing neural network weights to 4 bits reduces memory traffic",
    "A thermodynamic Ising model assigns low energy to spin configurations",
    "Omitting a scoreboard barrier in GPU assembly causes a hazard",
    "The Fourier transform decomposes a time-domain signal into frequency",
    "Linux virtual memory maps virtual addresses to physical frames via",
]


def _make_q4k_bench_data(M: int, K: int, B: int, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    nb = K // 256
    W_raw = np.zeros((M, nb, 144), dtype=np.uint8)
    W_raw[:, :, 0:2] = rng.uniform(0.01, 0.05, size=(M, nb)).astype(np.float16).view(np.uint8).reshape(M, nb, 2)
    W_raw[:, :, 2:4] = rng.uniform(0.005, 0.02, size=(M, nb)).astype(np.float16).view(np.uint8).reshape(M, nb, 2)
    W_raw[:, :, 4:16] = rng.integers(0, 255, size=(M, nb, 12), dtype=np.uint8)
    W_raw[:, :, 16:144] = rng.integers(0, 255, size=(M, nb, 128), dtype=np.uint8)
    W_arr = np.ascontiguousarray(W_raw.reshape(-1))
    X_arr = np.ascontiguousarray(rng.standard_normal((B, K), dtype=np.float32))
    return W_arr, X_arr


def run_demo(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    build_dir = root / "build"
    model_dir = Path(args.model_dir)
    cache_path = Path(args.q4k_cache)
    use_rich = HAS_RICH and (not args.plain) and sys.stdout.isatty()
    console = Console() if use_rich else None

    def log(msg: str, style: str = "") -> None:
        if console is not None:
            console.print(msg, style=style)
        else:
            print(msg, flush=True)

    t_demo_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Initialize SPEC-SASS CUDA Driver API Engine + 4/82-SM Green Context
    # ------------------------------------------------------------------
    rt = SpecSassRuntime(build_dir, judge_sms=4)
    hw = rt.hw_info()

    banner = (
        f"SPEC-SASS LIVE DEMO  |  RTX 3090 SM86 (GA102)  |  GPU 2\n"
        f"Hardware SM Partition : Primary={hw['primary_sms']}/{hw['total_sms']} SMs | "
        f"Speculative Judge={hw['judge_sms']}/{hw['total_sms']} SMs "
        f"(cuGreenCtxCreate={'ACTIVE' if hw['green_ctx_active'] else 'FALLBACK'})\n"
        f"GPU Jail Isolation    : Separate Sandbox CUcontext (GMMU) + Atomic <1us Dispatch Table"
    )
    if console is not None:
        console.print(Panel(banner, title="[bold cyan]SPEC-SASS · Flagship #1[/bold cyan]", border_style="cyan"))
    else:
        print("=" * 84)
        print(banner)
        print("=" * 84, flush=True)

    # ------------------------------------------------------------------
    # STAGE 1: Thermodynamic Potts/Ising + GPU Parallel Tempering SM86 Evolution
    # ------------------------------------------------------------------
    log("\n[STAGE 1] SM86 Q4_K Dequant+GEMM (B=8) · Potts/Ising Surrogate + 1,024-Replica GPU Parallel Tempering", "bold yellow")

    cubin_o1 = build_dir / "q4k_gemm_sm86_O1.cubin"
    cubin_o3 = build_dir / "q4k_gemm_sm86_O3.cubin"
    mut_o3 = SM86CubinMutator(cubin_o3, "q4k_gemm_b8")

    # Load Golden Reference (untouched ptxas -O3), ptxas -O1 baseline, and Conservative SM86 SASS baseline
    slot_o3_golden, ld_o3_ms = rt.load_mutant(mut_o3.orig_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=True)
    slot_o1_base, ld_o1_ms = rt.load_mutant(cubin_o1.read_bytes(), "q4k_gemm_b8", batch_cap=8, is_golden=False)

    cons_state = mut_o3.conservative_sass_state()
    cons_cubin, cons_stats = mut_o3.emit_cubin(cons_state, respect_state_stalls=True, enable_reuse=False, lds_implicit_threshold=0)
    slot_cons, ld_cons_ms = rt.load_mutant(cons_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False)

    M_b, K_b, B_b = args.bench_m, args.bench_k, 8
    W_b, X_b = _make_q4k_bench_data(M_b, K_b, B_b)
    bh = rt.alloc_bench_buffers(W_b, X_b, M_b, K_b, B_b)
    flops_per_call = 2.0 * M_b * K_b * B_b

    # Stabilize GPU 2 boost clock before initial anchor readings
    rt.bench_abba(slot_o3_golden, slot_o3_golden, bh, rounds=2, iters=250)

    # Measure initial 3-way anchor: Conservative SASS vs ptxas -O1 vs ptxas -O3
    abba_cons_o3 = rt.bench_abba(slot_cons, slot_o3_golden, bh, rounds=4, iters=60)
    abba_o1_o3 = rt.bench_abba(slot_o1_base, slot_o3_golden, bh, rounds=4, iters=60)
    log(
        f"  Baselines (M={M_b}, K={K_b}, B={B_b}, compute BB={len(mut_o3.bb)} SM86 insns, {len(mut_o3.swizzlable_regs)} swizzlable regs):\n"
        f"    Conservative SM86 SASS : {abba_cons_o3.med_a_us:6.2f} us | {flops_per_call/(abba_cons_o3.med_a_us*1e-6)/1e9:6.1f} GF/s | clk={abba_cons_o3.clk_a:7.0f}\n"
        f"    ptxas -O1              : {abba_o1_o3.med_a_us:6.2f} us | {flops_per_call/(abba_o1_o3.med_a_us*1e-6)/1e9:6.1f} GF/s | clk={abba_o1_o3.clk_a:7.0f}\n"
        f"    ptxas -O3 (Golden Ref) : {abba_o1_o3.med_b_us:6.2f} us | {flops_per_call/(abba_o1_o3.med_b_us*1e-6)/1e9:6.1f} GF/s | clk={abba_o1_o3.clk_b:7.0f}\n"
        f"    cuModuleLoadData       : O3={ld_o3_ms:.2f} ms, O1={ld_o1_ms:.2f} ms, Cons={ld_cons_ms:.2f} ms"
    )

    # Run Potts/Ising + 1,024-Replica GPU Parallel Tempering MCMC starting from Conservative SM86 SASS
    # (and directly comparing every verified champion against BOTH Conservative SASS and stock ptxas -O3!)
    opt = PottsSurrogateOptimizer(
        mut_o3, rt, bh, batch_cap=8, num_replicas=args.replicas, seed=args.seed
    )

    def on_opt_event(ev: Dict[str, object]) -> None:
        ph = ev["phase"]
        if ph == "aa_calibration":
            log(f"  [Calib] A/A noise floor = {ev['aa_noise_pct']:.3f}% | Conservative SASS anchor = {ev['baseline_us']:.2f} us (clk={ev['baseline_clk']:.0f})")
        elif ph == "potts_trained":
            log(
                f"  [Potts] Fitted 24-coupling SM86 Hamiltonian on {ev['n_samples']} silicon points | "
                f"5-fold CV Spearman rho = {ev['cv_spearman']:+.3f}, Pearson r = {ev['cv_pearson']:+.3f}, MAE = {ev['cv_mae_us']:.2f} us",
                "cyan",
            )
        elif ph in ("cal_champion", "pt_champion"):
            gf = flops_per_call / (float(ev["us"]) * 1e-6) / 1e9
            src = "PT-MCMC" if ph == "pt_champion" else "Calib"
            log(
                f"  [EVOLVE:{src}] NEW CHAMPION slot={ev['slot']} | {ev['us']:.2f} us ({gf:.1f} GF/s) | "
                f"clk={ev['clk']:.0f} | +{ev['gain_pct']:.2f}% vs Conservative SASS | stats={ev['stats']}",
                "green",
            )
        elif ph == "hil_round_done":
            log(
                f"  [HIL R{ev['hil_round']}] E_min={ev['best_energy']:.2f} E_cold={ev['cold_mean_energy']:.2f} | "
                f"{float(ev['proposals_per_sec'])/1e6:.2f}M props/s | PT_swaps={ev['pt_swaps']} | "
                f"CV_rho={ev['cv_spearman']:+.3f} | champ={ev['champion_us']:.2f} us (+{ev['gain_pct']:.2f}%)"
            )

    n_cal = 20 if args.fast else 34
    hil_rounds = 3 if args.fast else 5
    pt_rounds = 8 if args.fast else 14
    pt_steps = 12 if args.fast else 16

    report_opt = opt.optimize(
        baseline_slot=slot_cons,
        baseline_state=cons_state,
        n_cal=n_cal,
        hil_rounds=hil_rounds,
        pt_rounds_per_hil=pt_rounds,
        pt_steps_per_round=pt_steps,
        topk_per_hil=5 if args.fast else 7,
        abba_iters_fast=25 if args.fast else 40,
        abba_iters_final=60 if args.fast else 100,
        lds_implicit_threshold=0,
        on_event=on_opt_event,
    )

    # Strict 6-round ABBA/BAAB of our Evolved Champion against Conservative SASS, ptxas -O1, AND stock ptxas -O3!
    abba_champ_vs_cons = report_opt.abba_final
    abba_champ_vs_o1 = rt.bench_abba(slot_o1_base, report_opt.champion_slot, bh, rounds=6, iters=80)
    abba_champ_vs_o3 = rt.bench_abba(slot_o3_golden, report_opt.champion_slot, bh, rounds=6, iters=80)

    best_live_slot = report_opt.champion_slot
    best_live_mut = mut_o3
    best_live_state = report_opt.champion_state
    best_live_cubin = report_opt.champion_cubin

    # Verify 4/82-SM Hardware Green Context Judge directly on bench buffers (clean vs fault!)
    fault_cubin, fault_meta = best_live_mut.emit_fault_injected_cubin(best_live_state, "strip_lds_wait")
    slot_fault, ld_fault_ms = rt.load_mutant(fault_cubin, "q4k_gemm_b8", batch_cap=8, is_golden=False)

    j_bench_clean = rt.judge_verify_bench(best_live_slot, bh)
    j_bench_fault = rt.judge_verify_bench(slot_fault, bh)
    swap_us_sample = rt.swap_active(best_live_slot)

    log(
        f"\n  [STAGE 1 VERIFIED ABBA/BAAB SUMMARY] (A/A noise floor = {report_opt.aa_noise_pct:.3f}%):\n"
        f"    vs Conservative SASS : {abba_champ_vs_cons.med_a_us:.2f} -> {abba_champ_vs_cons.med_b_us:.2f} us "
        f"({abba_champ_vs_cons.delta_pct:+.2f}%, clk {abba_champ_vs_cons.clk_delta_pct:+.2f}%, exact={abba_champ_vs_cons.exact})\n"
        f"    vs ptxas -O1 (77r)   : {abba_champ_vs_o1.med_a_us:.2f} -> {abba_champ_vs_o1.med_b_us:.2f} us "
        f"({abba_champ_vs_o1.delta_pct:+.2f}%, clk {abba_champ_vs_o1.clk_delta_pct:+.2f}%, exact={abba_champ_vs_o1.exact})\n"
        f"    vs ptxas -O3 (94r)   : {abba_champ_vs_o3.med_a_us:.2f} -> {abba_champ_vs_o3.med_b_us:.2f} us "
        f"({abba_champ_vs_o3.delta_pct:+.2f}%, clk {abba_champ_vs_o3.clk_delta_pct:+.2f}%, exact={abba_champ_vs_o3.exact})\n"
        f"    MCMC Throughput      : {report_opt.total_mcmc_proposals:,} proposals @ {report_opt.mcmc_proposals_per_sec/1e6:.2f}M props/s "
        f"(accepted={report_opt.total_mcmc_accepted:,}, PT_swaps={report_opt.total_pt_swaps:,})\n"
        f"    Hot-Swap Latency     : {swap_us_sample:.3f} us (atomic dispatch pointer flip, target <5 us)\n"
        f"    4/82-SM Judge (Clean): max_rel={j_bench_clean.max_rel_err:.2e} | SMs={j_bench_clean.judge_unique_sms}/{hw['total_sms']} "
        f"(hw %smids={list(j_bench_clean.judge_smids)}) vs primary={j_bench_clean.primary_unique_sms} SMs\n"
        f"    4/82-SM Judge (Fault): max_rel={j_bench_fault.max_rel_err:.2e} nan={j_bench_fault.nan_count} "
        f"(patched {fault_meta['num_patched_sites']} LDS wait sites, ZERO CUDA error -> caught={j_bench_fault.diverged()})",
        "bold green",
    )

    rt.free_bench_buffers(bh)

    # ------------------------------------------------------------------
    # STAGE 2: Real Batched Qwen3-0.6B Q4_K Decode + Live Fault Injection
    #          + 1/64 Randomized-Phase Judge + Mind-Git Bit-Exact Rollback
    # ------------------------------------------------------------------
    log("\n[STAGE 2] Live Qwen3-0.6B Native Q4_K Batched Decode (B=8, 28 Layers) + Fault Injection + Mind-Git", "bold yellow")
    t_load_m0 = time.perf_counter()
    cfg, pack_path = prepare_or_load_qwen3_q4k(model_dir, cache_path)
    tokenizer = Qwen3Tokenizer(model_dir)
    upload_qwen3_to_gpu(rt, cfg, pack_path, batch_B=8, max_seq=256)
    t_load_m1 = time.perf_counter()
    log(
        f"  Loaded Qwen3-0.6B Native GGML Q4_K ({cfg['num_hidden_layers']} layers, 196 Q4_K projections) "
        f"in {t_load_m1 - t_load_m0:.2f}s | KV-cache={rt.lib.mindgit_kv_total_bytes()/1e6:.1f} MB"
    )

    # Tokenize 8 real prompts padded to identical prefill length
    raw_ids = [tokenizer.encode(p) for p in PROMPTS_B8]
    plen = min(len(x) for x in raw_ids)
    prompt_ids = [x[:plen] for x in raw_ids]
    gen_steps = args.gen_steps

    decoder = SpecSassDecoder(
        rt, tokenizer, batch_B=8, golden_slot=slot_o3_golden,
        judge_window=64, judge_rel_thresh=2e-3, judge_abs_thresh=1e-3, seed=args.seed,
    )

    # 2A. Conservative SM86 SASS baseline vs Clean Golden-Only (ptxas -O3) Reference Run
    log(f"  [2A] Running Conservative SM86 SASS & Golden-Only (ptxas -O3) baselines ({gen_steps} steps x B=8 = {gen_steps*8} tokens)...")
    cons_run = decoder.run_decode(
        prompt_ids, gen_steps=gen_steps, initial_slot=slot_cons, enable_judge=False
    )
    golden_run = decoder.run_decode(
        prompt_ids, gen_steps=gen_steps, initial_slot=slot_o3_golden, enable_judge=False
    )
    log(
        f"       Conservative : {cons_run.tok_per_sec:6.1f} tok/s ({cons_run.total_ms:.1f} ms) | "
        f"SHA_match_golden={cons_run.sha256_tokens == golden_run.sha256_tokens}"
    )
    log(
        f"       Golden (-O3) : {golden_run.tok_per_sec:6.1f} tok/s ({golden_run.total_ms:.1f} ms) | "
        f"SHA256(tokens)={golden_run.sha256_tokens[:16]}... | SHA256(KV)={golden_run.sha256_kv[:16]}..."
    )

    # 2B. Clean Evolved-Champion + 1/64 Judge Run (measures pure steady-state speedup + exact 1/64 Judge overhead!)
    log(f"  [2B] Running Evolved SM86 SASS Champion + 1/64 Randomized-Phase Judge (no fault)...")
    evolved_run = decoder.run_decode(
        prompt_ids, gen_steps=gen_steps, initial_slot=best_live_slot, enable_judge=True
    )
    evolved_vs_cons_pct = (evolved_run.tok_per_sec - cons_run.tok_per_sec) / cons_run.tok_per_sec * 100.0
    evolved_speedup_pct = (evolved_run.tok_per_sec - golden_run.tok_per_sec) / golden_run.tok_per_sec * 100.0
    log(
        f"       Evolved+1/64 : {evolved_run.tok_per_sec:6.1f} tok/s ({evolved_vs_cons_pct:+.2f}% vs Cons, {evolved_speedup_pct:+.2f}% vs -O3) | "
        f"Judge checks={evolved_run.judge_checks}, overhead={evolved_run.judge_overhead_pct:.3f}% (4/82 SMs={evolved_run.judge_unique_sms}) | "
        f"SHA_match={evolved_run.sha256_tokens == golden_run.sha256_tokens and evolved_run.sha256_kv == golden_run.sha256_kv}"
    )

    # 2C. LIVE FAULT INJECTION RUN!
    # Start with Evolved Champion; at step 64 (Window 1) inject broken SM86 SASS mutant `slot_fault`!
    inject_step = min(64, max(8, gen_steps // 2))
    log(f"  [2C] Running LIVE FAULT-INJECTION Demo (injecting broken LDS-wait-stripped mutant at step {inject_step})...", "bold red")

    def on_decode_ev(ev: Dict[str, object]) -> None:
        et = ev["type"]
        if et == "swap":
            tag = "FAULTY MUTANT (STRIPPED LDS WAIT!)" if ev["new_slot"] == slot_fault else f"slot={ev['new_slot']}"
            log(f"       [step {ev['step']:3d}] HOT-SWAP -> {tag} ({ev['swap_us']:.3f} us pointer flip)", "bold magenta")
        elif et == "judge_ok":
            log(
                f"       [step {ev['step']:3d}] 1/64 JUDGE (4/82 SM) PASS | slot={ev['slot']} | "
                f"max_rel={ev['max_rel_err']:.2e} | {ev['judge_us']:.0f} us | Mind-Git commit={ev['commit_ms']:.2f} ms",
                "green",
            )
        elif et == "fault_caught_rollback":
            log(
                f"       [step {ev['step']:3d}] !!! 1/64 JUDGE CAUGHT SILENT RAW CORRUPTION !!!\n"
                f"                  bad_slot={ev['bad_slot']} BANNED | max_rel_err={ev['max_rel_err']:.3e} (nan={ev['nan_count']}) | "
                f"judge_SMs={ev['judge_sms']}/{hw['total_sms']}\n"
                f"                  MIND-GIT ROLLBACK: {ev['rollback_ms']:.2f} ms -> replaying {ev['n_replay']} steps "
                f"[{ev['replay_from']}..{ev['replay_to']}] cleanly on Golden Reference!",
                "bold red",
            )

    fault_run = decoder.run_decode(
        prompt_ids,
        gen_steps=gen_steps,
        initial_slot=best_live_slot,
        swap_schedule={inject_step: slot_fault},
        enable_judge=True,
        on_step=on_decode_ev,
    )

    tok_match = (fault_run.sha256_tokens == golden_run.sha256_tokens)
    kv_match = (fault_run.sha256_kv == golden_run.sha256_kv)
    elapsed_demo = time.perf_counter() - t_demo_start

    # Display real decoded Qwen3-0.6B sample outputs
    log("\n[SAMPLE REAL QWEN3-0.6B OUTPUTS (Native GGML Q4_K on GPU 2)]", "bold cyan")
    for b_idx in range(min(3, len(fault_run.decoded_texts))):
        txt = fault_run.decoded_texts[b_idx].replace("\n", " ")[:150]
        log(f"  Seq[{b_idx}]: {txt}...")

    # Final Verification Verdict Box
    verdict_lines = [
        f"Fault Caught & Banned        : {fault_run.fault_caught} (step={fault_run.fault_catch_step}, banned_slots={fault_run.banned_slots}, max_rel_err={fault_run.fault_max_rel_err:.3e}, nan_blocks={fault_run.fault_nan_count})",
        f"Mind-Git Commit / Rollback   : commit_med={float(np.median(fault_run.mindgit_commit_ms_list)):.2f} ms | rollback={fault_run.mindgit_rollback_ms_list[0] if fault_run.mindgit_rollback_ms_list else 0.0:.2f} ms | replayed={fault_run.replayed_steps} steps",
        f"1/64 Judge Overhead (4/82SM) : {evolved_run.judge_overhead_pct:.3f}% (avg {evolved_run.judge_total_us/max(1,evolved_run.judge_checks):.0f} us/check on {evolved_run.judge_unique_sms}/{hw['total_sms']} hw SMs)",
        f"FINAL TOKEN STREAM SHA256    : {fault_run.sha256_tokens}",
        f"GOLDEN TOKEN STREAM SHA256   : {golden_run.sha256_tokens}",
        f"FINAL OUTPUT SHA256 == GOLDEN SHA256 : {'MATCH (100% BIT-EXACT)' if tok_match else 'MISMATCH!'}",
        f"FINAL KV-CACHE SHA256        : {fault_run.sha256_kv}",
        f"GOLDEN KV-CACHE SHA256       : {golden_run.sha256_kv}",
        f"FINAL KV-CACHE SHA256 == GOLDEN      : {'MATCH (100% BIT-EXACT)' if kv_match else 'MISMATCH!'}",
        f"Total Live Demo Wall Time    : {elapsed_demo:.1f} s",
    ]
    verdict = "\n".join(verdict_lines)
    if console is not None:
        border = "bold green" if (tok_match and kv_match and fault_run.fault_caught) else "bold red"
        console.print(Panel(verdict, title="[bold]SPEC-SASS BIT-EXACT VERIFICATION[/bold]", border_style=border))
    else:
        print("\n" + "=" * 84)
        print(verdict)
        print("=" * 84, flush=True)

    # Persist structured run artifact under /mnt/nvme/projects/spec-sass/runs/<UTC-ts>/
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path("/mnt/nvme/projects/spec-sass/runs") / f"{ts}-demo"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hw_info": hw,
        "bench_shape": {"M": M_b, "K": K_b, "B": B_b},
        "aa_noise_pct": report_opt.aa_noise_pct,
        "abba_champ_vs_conservative": abba_champ_vs_cons.__dict__,
        "abba_champ_vs_o1": abba_champ_vs_o1.__dict__,
        "abba_champ_vs_o3": abba_champ_vs_o3.__dict__,
        "potts_surrogate": {
            "cv_spearman": report_opt.surrogate_cv_spearman,
            "cv_pearson": report_opt.surrogate_cv_pearson,
            "cv_mae_us": report_opt.surrogate_cv_mae_us,
            "total_mcmc_proposals": report_opt.total_mcmc_proposals,
            "total_mcmc_accepted": report_opt.total_mcmc_accepted,
            "total_pt_swaps": report_opt.total_pt_swaps,
            "mcmc_proposals_per_sec": report_opt.mcmc_proposals_per_sec,
            "energy_history": report_opt.energy_history,
        },
        "hot_swap_us": swap_us_sample,
        "load_ms": {"o3": ld_o3_ms, "o1": ld_o1_ms, "cons": ld_cons_ms, "fault": ld_fault_ms},
        "judge_bench_clean": {
            "max_rel_err": j_bench_clean.max_rel_err,
            "judge_us": j_bench_clean.judge_us,
            "judge_unique_sms": j_bench_clean.judge_unique_sms,
            "judge_smids": list(j_bench_clean.judge_smids),
            "primary_unique_sms": j_bench_clean.primary_unique_sms,
        },
        "judge_bench_fault": {
            "max_rel_err": j_bench_fault.max_rel_err,
            "nan_count": j_bench_fault.nan_count,
            "diverged": j_bench_fault.diverged(),
            "fault_meta": fault_meta,
        },
        "qwen3_decode": {
            "gen_steps": gen_steps,
            "batch_B": 8,
            "conservative_tok_s": cons_run.tok_per_sec,
            "golden_tok_s": golden_run.tok_per_sec,
            "evolved_tok_s": evolved_run.tok_per_sec,
            "evolved_vs_conservative_pct": evolved_vs_cons_pct,
            "evolved_vs_golden_pct": evolved_speedup_pct,
            "judge_overhead_pct": evolved_run.judge_overhead_pct,
            "judge_unique_sms": evolved_run.judge_unique_sms,
            "fault_caught": fault_run.fault_caught,
            "fault_catch_step": fault_run.fault_catch_step,
            "fault_max_rel_err": fault_run.fault_max_rel_err,
            "mindgit_commit_ms_median": float(np.median(fault_run.mindgit_commit_ms_list)),
            "mindgit_rollback_ms": fault_run.mindgit_rollback_ms_list,
            "replayed_steps": fault_run.replayed_steps,
            "sha256_tokens_match": tok_match,
            "sha256_kv_match": kv_match,
            "sha256_tokens": fault_run.sha256_tokens,
            "sha256_kv": fault_run.sha256_kv,
        },
        "elapsed_demo_s": elapsed_demo,
    }
    (run_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"  Saved run report to: {run_dir / 'report.json'}")

    rt.close()
    return 0 if (tok_match and kv_match and fault_run.fault_caught) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="SPEC-SASS Live Demo on RTX 3090 SM86 (GPU 2)")
    ap.add_argument("--model-dir", default="/mnt/ssd/models/qwen3-0.6b/bf16")
    ap.add_argument("--q4k-cache", default="/mnt/nvme/projects/spec-sass/cache/qwen3_0.6b_q4k.pack")
    ap.add_argument("--bench-m", type=int, default=4096)
    ap.add_argument("--bench-k", type=int, default=4096)
    ap.add_argument("--replicas", type=int, default=1024)
    ap.add_argument("--gen-steps", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--fast", action="store_true", help="Shorter ~20-25s live demo sweep")
    ap.add_argument("--plain", action="store_true", help="Plain stdout (no Rich TTY panels)")
    ap.add_argument("--run-dir", default="", help="Optional output run directory")
    args = ap.parse_args()
    return run_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
