"""Inspect linked ELF headers and decode the exact SASS payload of each object."""
from collections import defaultdict, deque
import hashlib
from pathlib import Path
import re
import tempfile

from rig import HERE, ROOT, TARGETS, run

OBJECTS = {"07": "kernels_sm86.o", "q4k": "kernels_q4k_sm86.o",
           "08": "kernels.o", "09": "kernels_sm86.o"}


def elf(module):
    exe = TARGETS[module]
    headers = run(["readelf", "-lW", exe]).stdout
    dynamic = run(["readelf", "-dW", exe]).stdout
    symbols = run(["readelf", "--dyn-syms", "--wide", exe]).stdout
    stack = re.search(r"^\s*GNU_STACK\s+.*?\s+([RWE ]+)\s+0x[0-9a-f]+\s*$", headers, re.M)
    info = dict(bytes=exe.stat().st_size, sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                interp=bool(re.search(r"^\s*INTERP\b", headers, re.M)), needed=dynamic.count("(NEEDED)"),
                dynsymbols=len(re.findall(r"^\s*[1-9]\d*:", symbols, re.M)),
                stack=stack[1].strip() if stack else "absent")
    info["exec"] = "EXEC (Executable file)" in run(["readelf", "-h", exe]).stdout
    ok = info["exec"] and not (info["interp"] or info["needed"] or info["dynsymbols"])
    return ok, info


def declarations(module, names):
    """Read constant register and shared memory parameters at ordinary launch sites."""
    result = defaultdict(set)
    if module == "08":
        source = (ROOT / "08-qwen35-moe/host_device.asm").read_text().split("launch:\n")[1]
        block = source.split("call gpu_fill_qmd_base")[0]
        for name in names:
            result[name].add((immediate(block, "r8d"), immediate(block, "r9d")))
        return result
    q4 = module == "q4k"
    path = ROOT / ("07-gpu-sass/q4k/test_q4k_bench.asm" if q4 else "07-gpu-sass/gpu_model.asm")
    source = re.sub(r";[^\n]*", "", path.read_text())
    # Only bind symbols in the current call's argument setup.
    prev = 0
    for call in re.finditer(r"\bcall\s+" + ("gpu_launch_chain" if q4 else "alloc_qmd_slot") + r"\b", source):
        block = source[prev:call.start()]
        prev = call.end()
        entries = re.findall(r"\blea\s+(?:rsi|rdi|rax),\s*\[rel\s+(k_\w+)\]", block)
        if entries:
            args = immediate(block, "r8d"), immediate(block, "r9d")
            for name in entries:
                result[name].add(args)
    if not q4:
        # Packed chains replace these slots after graph construction. Decode the
        # actual descriptor words from the four profile blocks in the builder.
        def word(block, offset):
            match = re.search(rf"mov\s+dword\s+\[rsp\s*\+\s*{offset}\],\s*(0x[\da-fA-F]+)", block)
            return int(match[1], 16)
        for begin, end, offset, kernel in [
                ("; Profile for wide GEMMs", ".wide_64:", 76, "k_gemm_imma_16x16_sk4_q8_0"),
                (".wide_64:", ".sel_nar:", 76, "k_gemm_imma_q8_0"),
                (".sel_nar:", ".nar_64:", 104, "k_gemm_imma_16x16_sk4_q8_0"),
                (".nar_64:", ".sel_gqa:", 104, "k_gemm_imma_q8_0")]:
            block = path.read_text().split(begin, 1)[1].split(end, 1)[0]
            result[kernel].add(((word(block, offset+8) >> 8) & 255, word(block, offset) & 0x3ffff))
        shared = immediate(source.split(";")[0].split("add     rdi, 3 * QMD_SIZE")[-1].split("call    patch_qmd_kernel")[0], "r8d") & 0x3ffff
        for begin, end, kernel in [(".sel_gqa:", ".gqa_hmma:", "k_causal_gqa_batch"),
                                   (".gqa_hmma:", ".patch_chain:", "k_causal_gqa_hmma_batch")]:
            block = source.split(begin, 1)[1].split(end, 1)[0]
            for suffix in ("", "_f16"):
                result[kernel + suffix].add(((word(block, 156) >> 8) & 255, shared))
    return result


def immediate(block, reg):
    values = re.findall(rf"\bmov\s+{reg},\s*(0x[0-9a-fA-F]+|\d+)\b", block)
    if not values:
        raise ValueError(f"unresolved {reg} at QMD construction")
    return int(values[-1], 0)


def control(raw, pc):
    hi = int.from_bytes(raw[pc+8:pc+16], "little")
    return ((hi >> 41) & 15, (hi >> 45) & 1, (hi >> 46) & 7, (hi >> 49) & 7, (hi >> 52) & 63)


def hazards(inst, raw, start, end):
    # May-analysis across direct branches and loop backedges. Each bit is an
    # outstanding XU producer on the corresponding scoreboard barrier.
    queue = deque([start])
    incoming = {start: 0}
    collisions = set()
    while queue:
        pc = queue.popleft()
        op = inst[pc]
        _, _, wr, _, wait = control(raw, pc)
        live = incoming[pc] & ~wait
        if wr < 6:
            bit = 1 << wr
            if live & bit:
                collisions.add((hex(pc), wr))
            if re.search(r"\b(?:F2I|I2FP?|F2FP?|MUFU)\.", op):
                live |= bit
        branch = re.search(r"\bBRA\s+(0x[\da-f]+)", op)
        successors = [int(branch[1], 16)] if branch else []
        if op.startswith("@") or (not branch and not op.startswith("EXIT")):
            successors.append(pc + 16)
        for nxt in successors:
            if start <= nxt < end and (nxt not in incoming or live & ~incoming[nxt]):
                incoming[nxt] = incoming.get(nxt, 0) | live
                queue.append(nxt)
    return sorted(collisions)


def max_register(op):
    """Account for paired addresses, MMA operand bundles and vector loads/stores."""
    op = re.sub(r"^@!?P\d+\s+", "", op)
    matches = list(re.finditer(r"\bR(\d+)(\.64)?\b", op))
    regs = [int(m[1]) + bool(m[2]) for m in matches]
    if not regs:
        return -1
    fields = op.split(None, 1)
    operands = fields[1].split(",") if len(fields) > 1 else []
    widths = []
    mnemonic = fields[0]
    if mnemonic.startswith(("HMMA.", "IMMA.")):
        widths = [4, 4, 2, 4]
    elif mnemonic.startswith("LDSM."):
        widths = [int(mnemonic.split(".")[-1])]
    elif mnemonic.startswith("IMAD.WIDE"):
        widths = [2, 1, 1, 2]
    elif mnemonic.startswith(("LD", "ST")):
        width = 4 if ".128" in mnemonic else 2 if ".64" in mnemonic else 1
        widths = [1, width] if mnemonic.startswith("ST") else [width]
    for field, width in zip(operands, widths):
        m = re.fullmatch(r"\s*R(\d+)\s*", field)
        if m:
            regs.append(int(m[1]) + width - 1)
    return max(regs)


def sass(module):
    obj = TARGETS[module].parent / OBJECTS[module]
    nm = run(["nm", "-ng", "--defined-only", obj]).stdout
    entries = [(int(pc, 16), sym) for pc, sym in
               re.findall(r"^([\da-fA-F]+) R (k_\w+)$", nm, re.M)]
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        binary = Path(folder) / "kernels.bin"
        run(["objcopy", "-O", "binary", "-j", ".rodata", obj, binary])
        raw = binary.read_bytes()
        decoded = run(["nvdisasm", "-b", "SM86", binary]).stdout
        # Check the bytes that shipped, including stripped executables.
        run(["objcopy", "-O", "binary", "-j", ".rodata", TARGETS[module], binary])
        rodata = binary.read_bytes()
        if rodata.count(raw) != 1:
            raise ValueError("expected one complete copy of the audited object in linked .rodata")
        sections = run(["readelf", "-SW", TARGETS[module]]).stdout
        base = int(re.search(r"\.rodata\s+PROGBITS\s+([0-9a-fA-F]+)", sections)[1], 16)
        linked_base = base + rodata.index(raw)
    inst = {int(pc, 16): op.strip() for pc, op in
            re.findall(r"/\*([0-9a-f]+)\*/\s*([^;\n]+);", decoded)}
    if not entries or entries[0][0] != 0 or set(inst) != set(range(0, len(raw), 16)):
        raise ValueError("disassembly or symbol coverage incomplete")
    decl = declarations(module, [name for _, name in entries])
    limits = []
    issues = []
    for i, (start, name) in enumerate(entries):
        end = entries[i+1][0] if i+1 < len(entries) else len(raw)
        high = -1
        static_extent = indexed = 0
        for pc in range(start, end, 16):
            stall, yld, wr, rd, wait = control(raw, pc)
            if stall >= 12 and yld:
                issues.append([name, hex(pc), "reserved stall/yield"])
            if 6 in (wr, rd):
                issues.append([name, hex(pc), "reserved barrier field"])
            op = inst[pc]
            high = max(high, max_register(op))
            smem = re.search(r"\b(LDSM|LDS|STS)(\.[\w.]+)?\s+[^\[]*\[([^\]]+)\]", op)
            if smem:
                address = smem[3]
                indexed += bool(re.search(r"\bR\d+", address))
                disp = re.search(r"0x([0-9a-f]+)", address)
                size = 16 if "128" in (smem[2] or "") or smem[1] == "LDSM" else (
                    8 if ".64" in op.split()[0] else 2 if ".U16" in op else 4)
                static_extent = max(static_extent, (int(disp[1], 16) if disp else 0) + size)
        if start % 256 or (linked_base + start) % 256:
            issues.append([name, hex(start), "unaligned entry"])
        for pc, bar in hazards(inst, raw, start, end):
            issues.append([name, pc, f"possible XU barrier {bar} reuse"])
        profiles = sorted(decl[name])
        for reg, shared in profiles:
            if reg <= high or shared < static_extent:
                issues.append([name, "QMD capacity", high, static_extent, reg, shared])
        limits.append(dict(name=name, reg_high=high, shared_immediate_end=static_extent,
                           indexed_accesses=indexed, qmd=profiles))
    return not issues, dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
        instructions=len(inst), kernels=len(entries), linked_base=hex(linked_base),
        issues=issues, resources=limits)


def audits():
    for module in TARGETS:
        yield "elf/" + module, elf, (module,)
        yield "sass/" + module, sass, (module,)


if __name__ == "__main__":
    import json
    import sys
    failed = False
    for name, fn, args in audits():
        ok, evidence = fn(*args)
        print(json.dumps({"case": name, "ok": ok, "evidence": evidence}))
        failed |= not ok
    sys.exit(int(failed))
