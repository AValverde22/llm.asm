"""Real Qwen3-0.6B Native GGML Q4_K Quantizer, Pure-Python BPE Tokenizer,
and Live Batched Decode Engine with 1/64 Randomized-Phase Judge + Mind-Git Rollback.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .runtime_bridge import JudgeResult, SpecSassRuntime


# ============================================================================
# 1. Exact Native GGML_TYPE_Q4_K Quantizer & CPU Reference Dequantizer
# ============================================================================
def quantize_f32_to_q4k(W_f32: np.ndarray) -> np.ndarray:
    """Vectorized exact GGML Q4_K quantization (144 bytes / 256 weights).

    Matches `struct BlockQ4K` in `kernels/q4k_gemm_sm86.cu` and `00-engine` bit-for-bit:
      w = d * sc * q4 - dmin * m
    """
    M, K = W_f32.shape
    assert K % 256 == 0, f"K={K} must be divisible by 256 for GGML Q4_K"
    nb = K // 256
    # Shape: [M, nb, 8 subblocks, 32 elems]
    x = np.ascontiguousarray(W_f32, dtype=np.float32).reshape(M, nb, 8, 32)

    w_min = np.minimum(0.0, x.min(axis=-1))         # [M, nb, 8] <= 0
    w_max = x.max(axis=-1)                          # [M, nb, 8]
    span = np.maximum(w_max - w_min, 1e-8)          # [M, nb, 8]
    scales_f = span / 15.0                          # [M, nb, 8] >= 0
    mins_f = -w_min                                 # [M, nb, 8] >= 0

    max_s = np.maximum(scales_f.max(axis=-1), 1e-12)  # [M, nb]
    max_m = np.maximum(mins_f.max(axis=-1), 1e-12)    # [M, nb]

    d_f16 = (max_s / 63.0).astype(np.float16)
    dm_f16 = (max_m / 63.0).astype(np.float16)
    d = np.maximum(d_f16.astype(np.float32), 1e-12)[..., None]     # [M, nb, 1]
    dm = np.maximum(dm_f16.astype(np.float32), 1e-12)[..., None]   # [M, nb, 1]

    sc = np.clip(np.rint(scales_f / d), 0, 63).astype(np.uint8)    # [M, nb, 8]
    mn = np.clip(np.rint(mins_f / dm), 0, 63).astype(np.uint8)     # [M, nb, 8]

    eff_s = np.maximum(d * sc.astype(np.float32), 1e-12)[..., None]  # [M, nb, 8, 1]
    eff_m = (dm * mn.astype(np.float32))[..., None]                  # [M, nb, 8, 1]

    q4 = np.clip(np.rint((x + eff_m) / eff_s), 0, 15).astype(np.uint8)  # [M, nb, 8, 32]

    out = np.zeros((M, nb, 144), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(M, nb, 2)
    out[:, :, 2:4] = dm_f16.view(np.uint8).reshape(M, nb, 2)

    # Exact GGML 12-byte packed 6-bit scales/mins
    out[:, :, 4:8] = (sc[:, :, 0:4] & 0x3F) | ((sc[:, :, 4:8] & 0x30) << 2)
    out[:, :, 8:12] = (mn[:, :, 0:4] & 0x3F) | ((mn[:, :, 4:8] & 0x30) << 2)
    out[:, :, 12:16] = (sc[:, :, 4:8] & 0x0F) | ((mn[:, :, 4:8] & 0x0F) << 4)

    # 4 chunks of 32 bytes: low nibble = subblock 2c, high nibble = subblock 2c+1
    for c in range(4):
        lo = q4[:, :, 2 * c, :]
        hi = q4[:, :, 2 * c + 1, :]
        out[:, :, 16 + c * 32 : 16 + (c + 1) * 32] = (lo & 0x0F) | ((hi & 0x0F) << 4)

    return np.ascontiguousarray(out.reshape(-1))


def dequantize_q4k_cpu(W_raw: np.ndarray, M: int, K: int) -> np.ndarray:
    """Exact CPU FP32 reference dequantizer for unit-testing SM86 Q4_K GEMM parity."""
    nb = K // 256
    raw = W_raw.reshape(M, nb, 144)
    d = raw[:, :, 0:2].copy().view(np.float16).reshape(M, nb, 1).astype(np.float32)
    dm = raw[:, :, 2:4].copy().view(np.float16).reshape(M, nb, 1).astype(np.float32)

    s0 = raw[:, :, 4:8]
    s1 = raw[:, :, 8:12]
    s2 = raw[:, :, 12:16]

    sc = np.zeros((M, nb, 8), dtype=np.float32)
    mn = np.zeros((M, nb, 8), dtype=np.float32)
    sc[:, :, 0:4] = (s0 & 0x3F).astype(np.float32)
    mn[:, :, 0:4] = (s1 & 0x3F).astype(np.float32)
    sc[:, :, 4:8] = ((s2 & 0x0F) | ((s0 & 0xC0) >> 2)).astype(np.float32)
    mn[:, :, 4:8] = (((s2 >> 4) & 0x0F) | ((s1 & 0xC0) >> 2)).astype(np.float32)

    out = np.zeros((M, nb, 8, 32), dtype=np.float32)
    for c in range(4):
        qb = raw[:, :, 16 + c * 32 : 16 + (c + 1) * 32]
        q_lo = (qb & 0x0F).astype(np.float32)
        q_hi = ((qb >> 4) & 0x0F).astype(np.float32)
        out[:, :, 2 * c, :] = d * sc[:, :, 2 * c : 2 * c + 1] * q_lo - dm * mn[:, :, 2 * c : 2 * c + 1]
        out[:, :, 2 * c + 1, :] = d * sc[:, :, 2 * c + 1 : 2 * c + 2] * q_hi - dm * mn[:, :, 2 * c + 1 : 2 * c + 2]
    return out.reshape(M, K)


# ============================================================================
# 2. Pure-Python Byte-Level BPE Tokenizer for Qwen3
# ============================================================================
def _bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class Qwen3Tokenizer:
    """Zero-dependency HuggingFace Qwen3 tokenizer.json encoder/decoder."""

    def __init__(self, model_dir: str | Path) -> None:
        tok_path = Path(model_dir) / "tokenizer.json"
        data = json.loads(tok_path.read_text(encoding="utf-8"))
        self.vocab: Dict[str, int] = data["model"]["vocab"]
        self.id_to_tok: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        for item in data.get("added_tokens", []):
            self.vocab[item["content"]] = int(item["id"])
            self.id_to_tok[int(item["id"])] = item["content"]

        merges_raw = data["model"]["merges"]
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges_raw):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.bpe_ranks[(a, b)] = rank

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.eos_id = self.vocab.get("<|im_end|>", 151645)

    def _bpe(self, token: str) -> List[str]:
        word = list(token)
        if len(word) <= 1:
            return word
        while True:
            best_pair = None
            best_rank = 10**12
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
        return word

    def encode(self, text: str) -> List[int]:
        # Split cleanly into whitespace+word chunks for fast exact byte-BPE encoding
        import re
        chunks = re.findall(r" ?[^\s\w]+| ?\w+|\s+", text)
        ids: List[int] = []
        for ch in chunks:
            enc = "".join(self.byte_encoder[b] for b in ch.encode("utf-8"))
            for piece in self._bpe(enc):
                tid = self.vocab.get(piece)
                if tid is not None:
                    ids.append(tid)
        return ids

    def decode(self, ids: List[int]) -> str:
        pieces = []
        raw_bytes = bytearray()
        for tid in ids:
            tok = self.id_to_tok.get(int(tid), "")
            if tok.startswith("<|") and tok.endswith("|>"):
                if raw_bytes:
                    pieces.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                pieces.append(tok)
                continue
            for ch in tok:
                b = self.byte_decoder.get(ch)
                if b is not None:
                    raw_bytes.append(b)
        if raw_bytes:
            pieces.append(raw_bytes.decode("utf-8", errors="replace"))
        return "".join(pieces)


# ============================================================================
# 3. Qwen3-0.6B Safetensors -> Native Q4_K Pack Loader & GPU Uploader
# ============================================================================
def _read_bf16_as_f32(f, base_off: int, meta: Dict) -> np.ndarray:
    start, end = meta["data_offsets"]
    shape = meta["shape"]
    f.seek(base_off + start)
    raw = np.frombuffer(f.read(end - start), dtype=np.uint16)
    f32 = (raw.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(shape)


def prepare_or_load_qwen3_q4k(
    model_dir: str | Path,
    cache_path: str | Path,
) -> Tuple[Dict, Path]:
    """Quantize Qwen3-0.6B BF16 linear weights to native GGML Q4_K once and cache cleanly."""
    model_dir = Path(model_dir)
    cache_path = Path(cache_path)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if cache_path.exists() and cache_path.stat().st_size > 100_000_000:
        return cfg, cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sf_path = model_dir / "model.safetensors"
    with open(sf_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        data_base = 8 + hlen

        index: Dict[str, Tuple[int, int, str, List[int]]] = {}
        payload = bytearray()

        def append_tensor(name: str, arr: np.ndarray, dtype_tag: str) -> None:
            off = len(payload)
            b = np.ascontiguousarray(arr).tobytes()
            payload.extend(b)
            index[name] = (off, len(b), dtype_tag, list(arr.shape))

        # Globals in FP16 / FP32
        emb_f32 = _read_bf16_as_f32(f, data_base, hdr["model.embed_tokens.weight"])
        append_tensor("embed_tokens", emb_f32.astype(np.float16), "f16")
        if "lm_head.weight" in hdr:
            lm_f32 = _read_bf16_as_f32(f, data_base, hdr["lm_head.weight"])
            append_tensor("lm_head", lm_f32.astype(np.float16), "f16")
        else:
            append_tensor("lm_head", emb_f32.astype(np.float16), "f16")
        append_tensor("final_norm", _read_bf16_as_f32(f, data_base, hdr["model.norm.weight"]), "f32")

        n_layers = int(cfg["num_hidden_layers"])
        proj_names = [
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        ]
        norm_names = [
            "input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm",
        ]
        for l in range(n_layers):
            for pn in proj_names:
                key = f"model.layers.{l}.{pn}.weight"
                w_f32 = _read_bf16_as_f32(f, data_base, hdr[key])
                q4k = quantize_f32_to_q4k(w_f32)
                append_tensor(f"L{l}.{pn}", q4k, "q4k")
            for nn in norm_names:
                key = f"model.layers.{l}.{nn}.weight"
                append_tensor(f"L{l}.{nn}", _read_bf16_as_f32(f, data_base, hdr[key]), "f32")

    hdr_bytes = json.dumps(index).encode("utf-8")
    tmp = cache_path.with_suffix(".tmp")
    with open(tmp, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        out_f.write(payload)
    os.replace(tmp, cache_path)
    return cfg, cache_path


def upload_qwen3_to_gpu(
    rt: SpecSassRuntime,
    cfg: Dict,
    pack_path: str | Path,
    batch_B: int = 8,
    max_seq: int = 256,
) -> None:
    """Load cached native Q4_K Qwen3-0.6B weights onto GPU 2."""
    n_layers = int(cfg["num_hidden_layers"])
    H = int(cfg["hidden_size"])
    I = int(cfg["intermediate_size"])
    nq = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    V = int(cfg["vocab_size"])
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])

    rc = rt.lib.qwen3_init_model(n_layers, H, I, nq, nkv, hd, V, max_seq, batch_B, eps, theta)
    if rc != 0:
        raise RuntimeError(f"qwen3_init_model failed: {rc}")

    with open(pack_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        index = json.loads(f.read(hlen))
        base = 8 + hlen

        def load_buf(name: str) -> bytes:
            off, sz, _dt, _sh = index[name]
            f.seek(base + off)
            return f.read(sz)

        emb = ctypes.create_string_buffer(load_buf("embed_tokens"))
        lmh = ctypes.create_string_buffer(load_buf("lm_head"))
        fnm = ctypes.create_string_buffer(load_buf("final_norm"))
        rc = rt.lib.qwen3_upload_globals(emb, lmh, fnm)
        if rc != 0:
            raise RuntimeError(f"qwen3_upload_globals failed: {rc}")

        for l in range(n_layers):
            q = load_buf(f"L{l}.self_attn.q_proj")
            k = load_buf(f"L{l}.self_attn.k_proj")
            v = load_buf(f"L{l}.self_attn.v_proj")
            o = load_buf(f"L{l}.self_attn.o_proj")
            g = load_buf(f"L{l}.mlp.gate_proj")
            u = load_buf(f"L{l}.mlp.up_proj")
            d = load_buf(f"L{l}.mlp.down_proj")
            in_n = load_buf(f"L{l}.input_layernorm")
            po_n = load_buf(f"L{l}.post_attention_layernorm")
            q_n = load_buf(f"L{l}.self_attn.q_norm")
            k_n = load_buf(f"L{l}.self_attn.k_norm")
            rc = rt.lib.qwen3_upload_layer(
                l,
                q, len(q), k, len(k), v, len(v), o, len(o),
                g, len(g), u, len(u), d, len(d),
                in_n, po_n, q_n, k_n,
            )
            if rc != 0:
                raise RuntimeError(f"qwen3_upload_layer({l}) failed: {rc}")


# ============================================================================
# 4. Live Speculative Decode Controller with 1/64 Randomized Judge + Mind-Git
# ============================================================================
@dataclass
class DecodeRunReport:
    generated_tokens: List[List[int]]  # [B][total_steps]
    decoded_texts: List[str]
    provenance_kernel_ids: List[int]
    total_steps: int
    total_batch_tokens: int
    total_ms: float
    tok_per_sec: float
    judge_checks: int
    judge_total_us: float
    judge_overhead_pct: float
    judge_unique_sms: int
    mindgit_commits: int
    mindgit_commit_ms_list: List[float]
    mindgit_rollbacks: int
    mindgit_rollback_ms_list: List[float]
    replayed_steps: int
    banned_slots: List[int]
    fault_caught: bool
    fault_catch_step: int
    fault_max_rel_err: float
    fault_nan_count: int
    sha256_tokens: str
    sha256_kv: str
    events: List[Dict[str, object]] = field(default_factory=list)


class SpecSassDecoder:
    """Runs live batched Qwen3-0.6B decode with 1/64 randomized-phase Judge & Mind-Git rollback."""

    def __init__(
        self,
        rt: SpecSassRuntime,
        tokenizer: Qwen3Tokenizer,
        batch_B: int = 8,
        golden_slot: int = 0,
        judge_window: int = 64,
        judge_rel_thresh: float = 2e-3,
        judge_abs_thresh: float = 1e-3,
        seed: int = 20261208,
    ) -> None:
        self.rt = rt
        self.tok = tokenizer
        self.B = batch_B
        self.golden_slot = golden_slot
        self.judge_window = judge_window
        self.judge_rel_thresh = judge_rel_thresh
        self.judge_abs_thresh = judge_abs_thresh
        self.seed = seed

    def _run_one_step(
        self, in_tokens: np.ndarray, pos: int, run_judge: bool, judge_layer: int
    ) -> Tuple[np.ndarray, np.ndarray, float, Optional[JudgeResult]]:
        out_toks = np.zeros(self.B, dtype=np.int32)
        out_logs = np.zeros(self.B, dtype=np.float32)
        step_ms = ctypes.c_double(0.0)
        j_out = (ctypes.c_double * 5)()
        rc = self.rt.lib.qwen3_decode_step(
            in_tokens.ctypes.data,
            int(pos),
            1 if run_judge else 0,
            int(judge_layer),
            out_toks.ctypes.data,
            out_logs.ctypes.data,
            ctypes.byref(step_ms),
            j_out,
        )
        if rc != 0:
            raise RuntimeError(f"qwen3_decode_step(pos={pos}) failed: {rc}")
        jres = None
        if run_judge:
            jres = JudgeResult(
                max_abs_err=j_out[0],
                max_rel_err=j_out[1],
                nan_count=int(j_out[2]),
                judge_us=j_out[3],
                judge_unique_sms=int(j_out[4]),
            )
        return out_toks, out_logs, step_ms.value, jres

    def run_decode(
        self,
        prompt_token_lists: List[List[int]],
        gen_steps: int = 96,
        initial_slot: int = 0,
        swap_schedule: Optional[Dict[int, int]] = None,
        enable_judge: bool = True,
        on_step: Optional[Callable[[Dict[str, object]], None]] = None,
    ) -> DecodeRunReport:
        """Run batched prefill + autoregressive decode with live kernel hot-swaps,
        1/64 randomized-phase 4/82-SM Judge, and Mind-Git rollback + bit-exact replay!
        """
        assert len(prompt_token_lists) == self.B
        prompt_len = min(len(p) for p in prompt_token_lists)
        assert prompt_len >= 1

        self.rt.lib.qwen3_clear_kv()
        self.rt.swap_active(initial_slot)

        rng = np.random.default_rng(self.seed)
        swap_map = dict(swap_schedule or {})

        # Prefill prompt tokens cleanly using golden kernel, then commit Mind-Git checkpoint #0!
        self.rt.swap_active(self.golden_slot)
        all_tokens: List[List[int]] = [[] for _ in range(self.B)]
        provenance: List[int] = []

        cur_in = np.zeros(self.B, dtype=np.int32)
        next_toks = np.zeros(self.B, dtype=np.int32)
        for p in range(prompt_len):
            for b in range(self.B):
                cur_in[b] = prompt_token_lists[b][p]
                all_tokens[b].append(int(cur_in[b]))
            next_toks, _logs, _ms, _ = self._run_one_step(cur_in, p, False, 0)
            provenance.append(self.golden_slot)

        # Mind-Git Commit #0 right after verified prompt prefill!
        commit_ring_idx = 0
        commit_id = 0
        commit_ms_list: List[float] = []
        rollback_ms_list: List[float] = []

        c_ms = self.rt.mindgit_commit(commit_ring_idx, commit_id, prompt_len - 1, self.golden_slot)
        commit_ms_list.append(c_ms)
        last_verified_step = -1  # index in generation steps (0..gen_steps-1)
        last_verified_slot_idx = commit_ring_idx
        last_verified_next_toks = next_toks.copy()
        last_verified_len = prompt_len
        last_safe_kernel = initial_slot if not self.rt.is_banned(initial_slot) else self.golden_slot

        # Switch to initial active kernel for generation!
        if initial_slot != self.golden_slot and not self.rt.is_banned(initial_slot):
            self.rt.swap_active(initial_slot)

        # Pre-sample randomized phase offsets per `judge_window` (Astra Round 2 protocol!)
        n_windows = (gen_steps // self.judge_window) + 2
        window_offsets = [int(rng.integers(0, self.judge_window)) for _ in range(n_windows)]
        window_layers = [int(rng.integers(0, 28)) for _ in range(n_windows)]

        # Ensure if a swap happens at step `s_swap`, we commit a clean checkpoint right before swap
        # and make sure the randomized phase checks within the post-swap window too.
        judge_checks = 0
        judge_total_us = 0.0
        judge_sms_seen = 0
        replayed_steps = 0
        banned_slots: List[int] = []
        fault_caught = False
        fault_catch_step = -1
        fault_max_rel_err = 0.0
        fault_nan_count = 0
        events: List[Dict[str, object]] = []

        total_decode_ms = 0.0
        step = 0
        cur_next = next_toks.copy()

        while step < gen_steps:
            pos = prompt_len + step

            # Scheduled hot-swap on token boundary (<1 us pointer flip!)
            # Strict Mind-Git invariant: NEVER commit unverified state; rollback always
            # returns to the last Judge-verified (or Golden-prefill) checkpoint.
            if step in swap_map:
                new_slot = swap_map.pop(step)
                if not self.rt.is_banned(new_slot):
                    swap_us = self.rt.swap_active(new_slot)
                    ev = {
                        "type": "swap", "step": step, "pos": pos,
                        "new_slot": new_slot, "swap_us": swap_us,
                    }
                    events.append(ev)
                    if on_step:
                        on_step(ev)

            # Determine if this step triggers the 1/64 Randomized-Phase Reference Judge
            w_idx = step // self.judge_window
            w_off = step % self.judge_window
            do_judge = enable_judge and (w_off == window_offsets[w_idx])
            # Also judge on the final step if any unverified mutant steps remain!
            if enable_judge and step == gen_steps - 1 and self.rt.active_slot() != self.golden_slot:
                do_judge = True

            cur_in = cur_next.copy()
            for b in range(self.B):
                all_tokens[b].append(int(cur_in[b]))
            act_slot = self.rt.active_slot()
            provenance.append(act_slot)

            cur_next, _logs, step_ms, jres = self._run_one_step(
                cur_in, pos, do_judge, window_layers[w_idx]
            )
            total_decode_ms += step_ms

            if do_judge and jres is not None:
                judge_checks += 1
                judge_total_us += jres.judge_us
                judge_sms_seen = max(judge_sms_seen, jres.judge_unique_sms)

                if jres.diverged(self.judge_rel_thresh, self.judge_abs_thresh):
                    # === SPECULATIVE JUDGE CAUGHT SILENT RAW DIVERGENCE! ===
                    bad_slot = act_slot
                    fault_caught = True
                    fault_catch_step = step
                    fault_max_rel_err = max(fault_max_rel_err, jres.max_rel_err)
                    fault_nan_count = max(fault_nan_count, jres.nan_count)

                    # 1. Immediately BAN the divergent mutant kernel!
                    self.rt.ban_slot(bad_slot)
                    if bad_slot not in banned_slots:
                        banned_slots.append(bad_slot)

                    # 2. Switch active pointer cleanly back to Golden Reference (<1 us!)
                    swap_us = self.rt.swap_active(self.golden_slot)

                    # 3. Mind-Git Rollback GPU KV-cache & token stream to last verified commit!
                    rb_ms = self.rt.mindgit_rollback(last_verified_slot_idx)
                    rollback_ms_list.append(rb_ms)

                    replay_from = last_verified_step + 1
                    replay_to = step
                    n_replay = replay_to - replay_from + 1

                    # Truncate unverified tail from token history & provenance
                    for b in range(self.B):
                        del all_tokens[b][last_verified_len:]
                    del provenance[last_verified_len:]
                    cur_next = last_verified_next_toks.copy()

                    ev_catch = {
                        "type": "fault_caught_rollback",
                        "step": step,
                        "bad_slot": bad_slot,
                        "max_abs_err": jres.max_abs_err,
                        "max_rel_err": jres.max_rel_err,
                        "nan_count": jres.nan_count,
                        "judge_us": jres.judge_us,
                        "judge_sms": jres.judge_unique_sms,
                        "rollback_ms": rb_ms,
                        "swap_us": swap_us,
                        "replay_from": replay_from,
                        "replay_to": replay_to,
                        "n_replay": n_replay,
                    }
                    events.append(ev_catch)
                    if on_step:
                        on_step(ev_catch)

                    # 4. Replay the unverified tail cleanly with the untouched Golden Reference kernel!
                    for r_step in range(replay_from, replay_to + 1):
                        r_pos = prompt_len + r_step
                        r_in = cur_next.copy()
                        for b in range(self.B):
                            all_tokens[b].append(int(r_in[b]))
                        provenance.append(self.golden_slot)
                        cur_next, _rlogs, r_ms, _ = self._run_one_step(r_in, r_pos, False, 0)
                        total_decode_ms += r_ms
                        replayed_steps += 1

                    # 5. Commit newly verified clean checkpoint and restore safe champion (or golden)!
                    commit_id += 1
                    commit_ring_idx = commit_id % 8
                    cm = self.rt.mindgit_commit(commit_ring_idx, commit_id, pos, self.golden_slot)
                    commit_ms_list.append(cm)
                    last_verified_step = step
                    last_verified_slot_idx = commit_ring_idx
                    last_verified_next_toks = cur_next.copy()
                    last_verified_len = len(all_tokens[0])

                    if last_safe_kernel != bad_slot and not self.rt.is_banned(last_safe_kernel):
                        self.rt.swap_active(last_safe_kernel)
                else:
                    # Verified clean! Commit Mind-Git checkpoint!
                    last_safe_kernel = act_slot
                    commit_id += 1
                    commit_ring_idx = commit_id % 8
                    cm = self.rt.mindgit_commit(commit_ring_idx, commit_id, pos, act_slot)
                    commit_ms_list.append(cm)
                    last_verified_step = step
                    last_verified_slot_idx = commit_ring_idx
                    last_verified_next_toks = cur_next.copy()
                    last_verified_len = len(all_tokens[0])
                    ev_ok = {
                        "type": "judge_ok",
                        "step": step,
                        "slot": act_slot,
                        "max_abs_err": jres.max_abs_err,
                        "max_rel_err": jres.max_rel_err,
                        "judge_us": jres.judge_us,
                        "judge_sms": jres.judge_unique_sms,
                        "commit_ms": cm,
                    }
                    events.append(ev_ok)
                    if on_step:
                        on_step(ev_ok)

            if on_step and (step % 4 == 0 or step == gen_steps - 1):
                on_step({
                    "type": "token_tick",
                    "step": step,
                    "pos": pos,
                    "slot": self.rt.active_slot(),
                    "step_ms": step_ms,
                    "batch_tok_s": (self.B / (step_ms * 1e-3)) if step_ms > 0 else 0.0,
                    "sample_text": self.tok.decode(all_tokens[0][prompt_len:]),
                })

            step += 1

        # Compute exact bit-for-bit SHA-256 over (1) full token stream and (2) complete GPU KV-cache!
        tok_arr = np.asarray(all_tokens, dtype=np.int32)
        sha_tokens = hashlib.sha256(tok_arr.tobytes()).hexdigest()
        kv_bytes = self.rt.mindgit_read_kv()
        sha_kv = hashlib.sha256(kv_bytes).hexdigest()

        tot_toks = gen_steps * self.B
        tok_s = (tot_toks / (total_decode_ms * 1e-3)) if total_decode_ms > 0 else 0.0
        judge_oh_pct = ((judge_total_us * 1e-3) / total_decode_ms * 100.0) if total_decode_ms > 0 else 0.0

        return DecodeRunReport(
            generated_tokens=all_tokens,
            decoded_texts=[self.tok.decode(t) for t in all_tokens],
            provenance_kernel_ids=provenance,
            total_steps=gen_steps,
            total_batch_tokens=tot_toks,
            total_ms=total_decode_ms,
            tok_per_sec=tok_s,
            judge_checks=judge_checks,
            judge_total_us=judge_total_us,
            judge_overhead_pct=judge_oh_pct,
            judge_unique_sms=judge_sms_seen,
            mindgit_commits=len(commit_ms_list),
            mindgit_commit_ms_list=commit_ms_list,
            mindgit_rollbacks=len(rollback_ms_list),
            mindgit_rollback_ms_list=rollback_ms_list,
            replayed_steps=replayed_steps,
            banned_slots=banned_slots,
            fault_caught=fault_caught,
            fault_catch_step=fault_catch_step,
            fault_max_rel_err=fault_max_rel_err,
            fault_nan_count=fault_nan_count,
            sha256_tokens=sha_tokens,
            sha256_kv=sha_kv,
            events=events,
        )
