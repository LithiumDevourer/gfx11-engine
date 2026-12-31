#!/usr/bin/env python3
"""tools/audit_tu_split.py — v0.5.0 Track S5 Static ISA, Spill, Host-AVX512, LDD & -fno-gpu-rdc Auditor.

Audits built gfx11-engine binaries or object files against v0.5.0 certification gates:
  1. `tools/readelf_desc.py` AMDHSA kernel descriptors:
     - `SPILL_SUM <= 82` (configurable via `--max-spill-sum`)
     - `max_lds <= 65536` (configurable via `--max-lds`)
     - Optional `--zero-spill-prefix` filter (e.g. `_v05`) requiring `spill == 0 && priv == 0`.
  2. `objdump -d -C` host x86-64 disassembly:
     - `STRAY_NON_AVX512_SYMS == 0`: zero AVX-512 instructions (`zmm*`, `k[0-7]` opmasks,
       `{1to*}` broadcast, `{k[0-7]}`) outside explicitly target-attributed `cpu_moe_avx512`
       / `avx512` symbols.
  3. `ldd` dynamic linkage hygiene (for linked ELF executables):
     - `ldd_bad == 0`: zero `not found` shared library entries.
  4. `-fno-gpu-rdc` device-link cleanliness:
     - Zero relocatable device-code (`-fgpu-rdc`) LLVM bitcode offload bundles or undefined
       relocatable device link stubs (`__hipRegisterVar` RDC bitcode, `llvm-bitcode`, `.llvmbc`).

Usage:
  python3 tools/audit_tu_split.py build/gfx11-qfn-tp2 [build/gfx11-qfn-tp1 ...]
  python3 tools/audit_tu_split.py --self-test
"""

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Tuple


DEFAULT_MAX_SPILL_SUM = 82
DEFAULT_MAX_LDS = 65536

# Host symbols explicitly allowed to emit target-attributed AVX-512 instructions.
ALLOWED_AVX512_SYM_PATTERNS = (
    re.compile(r"avx512", re.IGNORECASE),
    re.compile(r"cpumoe.*(?:dot|gemv|row|quant|iq|q2|q3|q4|q5|q6|q8)", re.IGNORECASE),
    re.compile(r"cpu_moe_.*(?:avx512|512)", re.IGNORECASE),
)

# Regex matching x86-64 AVX-512 instruction operands/syntax in `objdump -d -C` output.
AVX512_INSN_RE = re.compile(
    r"(?:%zmm\d+|\bzmm\d+|\{k[1-7]\}|\{z\}|\{1to(?:2|4|8|16|32)\}|\bkmov[bwdq]\b|\bvpbroadcast|\bvpternlog)"
)
# Exclude plain AVX2 `vpbroadcast` unless paired with zmm or opmask; keep exact zmm/opmask/evex check.
AVX512_STRICT_RE = re.compile(
    r"(?:%zmm\d+|\bzmm\d+|\{k[1-7]\}|\{z\}|\{1to(?:2|4|8|16|32)\}|\{rn-sae\}|\{rd-sae\}|\{ru-sae\}|\{rz-sae\}|\{sae\}|\bk(?:mov|add|and|andn|or|xor|not|shiftl|shiftr|test|ortest|unpck)[bwdq]\b)"
)

SYM_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<(.+)>:\s*$")

# Relocatable device code (-fgpu-rdc) markers in ELF sections / offload dumps / symbols.
RDC_SECTION_MARKERS = (".llvmbc", ".llvmcmd", "__CLANG_OFFLOAD_BUNDLE__")
RDC_OFFLOAD_MARKERS = ("hip-amdgcn-", "hipv4-amdgcn-amd-amdhsa--", "bitcode", ".bc")
RDC_SYMBOL_RE = re.compile(r"(?:__hip_gpubin_handle_rdc|__clang_gpu_rdc|__amdgcn_rdc_)")


def parse_readelf_desc_output(stdout: str) -> List[Dict[str, object]]:
    """Parse stdout table emitted by `tools/readelf_desc.py`."""
    rows: List[Dict[str, object]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("kernel "):
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        try:
            vgpr, sgpr, lds, spill, priv, maxwg, agpr = (int(x) for x in parts[-7:])
        except ValueError:
            continue
        kernel = " ".join(parts[:-7])
        rows.append(
            {
                "kernel": kernel,
                "vgpr": vgpr,
                "sgpr": sgpr,
                "lds": lds,
                "spill": spill,
                "priv": priv,
                "maxwg": maxwg,
                "agpr": agpr,
            }
        )
    return rows


def evaluate_readelf_rows(
    rows: List[Dict[str, object]],
    max_spill_sum: int = DEFAULT_MAX_SPILL_SUM,
    max_lds: int = DEFAULT_MAX_LDS,
    zero_spill_substrs: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Evaluate kernel descriptor rows against spill and LDS ceilings."""
    spill_sum = sum(int(r["spill"]) for r in rows)
    max_lds_seen = max((int(r["lds"]) for r in rows), default=0)
    max_vgpr_seen = max((int(r["vgpr"]) for r in rows), default=0)
    lds_violations = [
        {"kernel": r["kernel"], "lds": int(r["lds"])}
        for r in rows
        if int(r["lds"]) > max_lds
    ]
    new_spill_violations = []
    if zero_spill_substrs:
        for r in rows:
            name = str(r["kernel"])
            if any(sub in name for sub in zero_spill_substrs):
                if int(r["spill"]) > 0 or int(r["priv"]) > 0:
                    new_spill_violations.append(
                        {
                            "kernel": name,
                            "spill": int(r["spill"]),
                            "priv": int(r["priv"]),
                        }
                    )
    ok = (
        len(rows) > 0
        and spill_sum <= max_spill_sum
        and len(lds_violations) == 0
        and len(new_spill_violations) == 0
    )
    return {
        "ok": ok,
        "kernel_count": len(rows),
        "spill_sum": spill_sum,
        "max_spill_sum": max_spill_sum,
        "max_lds": max_lds_seen,
        "max_lds_limit": max_lds,
        "max_vgpr": max_vgpr_seen,
        "lds_violations": lds_violations,
        "zero_spill_violations": new_spill_violations,
    }


def is_allowed_avx512_symbol(sym: str) -> bool:
    return any(p.search(sym) for p in ALLOWED_AVX512_SYM_PATTERNS)


def scan_objdump_for_stray_avx512(disasm_text: str) -> Dict[str, object]:
    """Scan `objdump -d -C` output for AVX-512 instructions outside allowed symbols."""
    cur_sym = ""
    stray_syms: Dict[str, str] = {}
    allowed_hits = 0
    for line in disasm_text.splitlines():
        m = SYM_HEADER_RE.match(line)
        if m:
            cur_sym = m.group(1)
            continue
        if not cur_sym:
            continue
        # Only inspect instruction lines (contain hex address + tab + encoding + mnemonic)
        if "\t" not in line:
            continue
        if AVX512_STRICT_RE.search(line):
            if is_allowed_avx512_symbol(cur_sym):
                allowed_hits += 1
            elif cur_sym not in stray_syms:
                stray_syms[cur_sym] = line.strip()
    return {
        "ok": len(stray_syms) == 0,
        "stray_non_avx512_syms": len(stray_syms),
        "allowed_avx512_insns": allowed_hits,
        "stray_samples": [{"symbol": k, "insn": v} for k, v in list(stray_syms.items())[:20]],
    }


def parse_ldd_output(ldd_stdout: str) -> Dict[str, object]:
    """Parse `ldd` output and count missing/unresolved shared libraries."""
    bad: List[str] = []
    total = 0
    for raw in ldd_stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        total += 1
        if "not found" in line or "cannot open shared object" in line:
            bad.append(line)
    return {
        "ok": len(bad) == 0,
        "total_entries": total,
        "ldd_bad": len(bad),
        "bad_entries": bad,
    }


def evaluate_rdc_hygiene(
    section_names: List[str],
    offload_stdout: str,
    symbol_names: List[str],
    bitcode_bundles: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Verify binary/object contains zero `-fgpu-rdc` relocatable device bitcode artifacts."""
    bad_sections: List[str] = []
    has_hip_fatbin = False
    for sec in section_names:
        s = sec.strip()
        if s == ".hip_fatbin":
            has_hip_fatbin = True
        if any(m in s for m in RDC_SECTION_MARKERS):
            bad_sections.append(s)

    bad_offload_lines: List[str] = list(bitcode_bundles or [])
    has_linked_hsaco = False
    for raw in offload_stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        # Linked non-RDC binaries embed HSACO ELF objects:
        #   - ROCm 6/7:  `hipv4-amdgcn-amd-amdhsa--gfx1100`
        #   - ROCm 10.2: `<bin>.0.hip-amdgcn-amd-amdhsa--gfx1100` (ELF shared object, magic \x7fELF)
        # Relocatable `-fgpu-rdc` embeds LLVM bitcode (`.bc`, `bitcode`, or magic `BC\xc0\xde`).
        is_bc_line = ("bitcode" in low) or low.endswith(".bc") or (".bc " in low)
        if is_bc_line:
            bad_offload_lines.append(line)
        elif "gfx110" in low and ("--gfx110" in low or "hipv4-amdgcn-" in low):
            has_linked_hsaco = True
        elif "hip-amdgcn-" in low and "--gfx" not in low:
            bad_offload_lines.append(line)

    bad_symbols = [sym for sym in symbol_names if RDC_SYMBOL_RE.search(sym)]

    ok = (
        len(bad_sections) == 0
        and len(bad_offload_lines) == 0
        and len(bad_symbols) == 0
    )
    return {
        "ok": ok,
        "has_hip_fatbin": has_hip_fatbin,
        "has_linked_hsaco": has_linked_hsaco,
        "rdc_bad_sections": bad_sections,
        "rdc_bad_offload": bad_offload_lines,
        "rdc_bad_symbols": bad_symbols,
    }


def _find_rocm_tool(tool_name: str) -> Optional[str]:
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    for sub in ("lib/llvm/bin", "llvm/bin", "bin"):
        cand = os.path.join(rocm, sub, tool_name)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _is_relocatable_obj(path: str) -> bool:
    p = subprocess.run(["readelf", "-h", path], capture_output=True, text=True)
    return "REL (Relocatable file)" in p.stdout


def audit_target(
    path: str,
    repo_root: str,
    max_spill_sum: int,
    max_lds: int,
    zero_spill_substrs: List[str],
) -> Dict[str, object]:
    if not os.path.isfile(path):
        return {"target": path, "ok": False, "error": f"file not found: {path}"}

    is_obj = _is_relocatable_obj(path)
    readelf_desc_py = os.path.join(repo_root, "tools", "readelf_desc.py")

    # 1. AMDHSA kernel descriptors via tools/readelf_desc.py
    rd_proc = subprocess.run(
        [sys.executable, readelf_desc_py, path],
        capture_output=True,
        text=True,
    )
    if rd_proc.returncode == 0:
        rows = parse_readelf_desc_output(rd_proc.stdout)
        isa_res = evaluate_readelf_rows(
            rows,
            max_spill_sum=max_spill_sum,
            max_lds=max_lds,
            zero_spill_substrs=zero_spill_substrs,
        )
    elif is_obj:
        # Pure-host C++20 object (e.g. tu_serve_host.o) legitimately has zero GPU kernels.
        isa_res = {
            "ok": True,
            "pure_host_object": True,
            "kernel_count": 0,
            "spill_sum": 0,
            "max_spill_sum": max_spill_sum,
            "max_lds": 0,
            "max_lds_limit": max_lds,
            "max_vgpr": 0,
            "lds_violations": [],
            "zero_spill_violations": [],
        }
    else:
        isa_res = {
            "ok": False,
            "error": (rd_proc.stderr or rd_proc.stdout).strip(),
        }

    # 2. Host x86-64 AVX-512 stray symbol check via objdump -d -C
    od_proc = subprocess.run(
        ["objdump", "-d", "-C", path],
        capture_output=True,
        text=True,
    )
    if od_proc.returncode != 0:
        avx_res = {"ok": False, "error": od_proc.stderr.strip()}
    else:
        avx_res = scan_objdump_for_stray_avx512(od_proc.stdout)

    # 3. Dynamic library check via ldd (skip on relocatable .o files)
    if is_obj:
        ldd_res = {"ok": True, "skipped_relocatable_obj": True, "ldd_bad": 0}
    else:
        ldd_proc = subprocess.run(["ldd", path], capture_output=True, text=True)
        if ldd_proc.returncode != 0:
            ldd_res = {"ok": False, "ldd_bad": 1, "error": (ldd_proc.stderr or ldd_proc.stdout).strip()}
        else:
            ldd_res = parse_ldd_output(ldd_proc.stdout)

    # 4. -fno-gpu-rdc cleanliness check (sections + offload bundles + symbols)
    sec_proc = subprocess.run(["readelf", "-SW", path], capture_output=True, text=True)
    sec_names = []
    for line in sec_proc.stdout.splitlines():
        m = re.search(r"\[\s*\d+\]\s+(\S+)", line)
        if m:
            sec_names.append(m.group(1))

    nm_proc = subprocess.run(["nm", "-C", path], capture_output=True, text=True)
    sym_names = []
    for line in nm_proc.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3:
            sym_names.append(parts[2])

    offload_stdout = ""
    bitcode_bundles: List[str] = []
    llvm_objdump = _find_rocm_tool("llvm-objdump")
    if llvm_objdump:
        # Symlink target inside a temporary directory so `llvm-objdump --offloading` extracts
        # bundles into `td` (never polluting the build directory) and verify ELF vs bitcode magic.
        import tempfile

        with tempfile.TemporaryDirectory(prefix="audit_tu_rdc_") as td:
            link_path = os.path.join(td, os.path.basename(path))
            os.symlink(os.path.abspath(path), link_path)
            op = subprocess.run(
                [llvm_objdump, "--offloading", link_path],
                cwd=td,
                capture_output=True,
                text=True,
            )
            offload_stdout = op.stdout
            for line in offload_stdout.splitlines():
                if "Extracting offload bundle:" in line:
                    ext = line.split(":", 1)[1].strip()
                    if ext and os.path.isfile(ext):
                        try:
                            with open(ext, "rb") as bf:
                                magic = bf.read(4)
                            if magic in (b"BC\xc0\xde", b"\xde\xc0\x17\x0b"):
                                bitcode_bundles.append(f"bitcode-magic:{os.path.basename(ext)}")
                        except OSError:
                            pass

    rdc_res = evaluate_rdc_hygiene(sec_names, offload_stdout, sym_names, bitcode_bundles=bitcode_bundles)

    overall_ok = bool(isa_res.get("ok") and avx_res.get("ok") and ldd_res.get("ok") and rdc_res.get("ok"))
    return {
        "target": path,
        "is_relocatable_obj": is_obj,
        "ok": overall_ok,
        "isa": isa_res,
        "avx512": avx_res,
        "ldd": ldd_res,
        "rdc": rdc_res,
    }


def run_self_test() -> int:
    """Offline self-test verifying all 4 audit stages without requiring compiled binaries."""
    # 1. readelf_desc parser & threshold checks
    sample_table = """\
kernel                                                          vgpr  sgpr     lds  spill   priv  maxwg  agpr
k_hc_rms_f32                                                      32    40    2048      0      0    256     0
k_moe_gu_iqn                                                      96    64   16384     42      0    256     0
k_v05_gpu_sampler                                                 48    48    4096      0      0    256     0
k_legacy_heavy                                                   128    80   55296     40      0    256     0
"""
    rows = parse_readelf_desc_output(sample_table)
    assert len(rows) == 4, f"expected 4 rows, got {len(rows)}"
    r_ok = evaluate_readelf_rows(rows, max_spill_sum=82, max_lds=65536, zero_spill_substrs=["_v05"])
    assert r_ok["ok"] is True and r_ok["spill_sum"] == 82 and r_ok["max_lds"] == 55296

    # Spill sum > 82 must fail
    r_bad_spill = evaluate_readelf_rows(rows, max_spill_sum=81, max_lds=65536)
    assert r_bad_spill["ok"] is False

    # LDS > 65536 must fail
    bad_lds_rows = rows + [
        {"kernel": "k_lds_ovf", "vgpr": 32, "sgpr": 32, "lds": 65537, "spill": 0, "priv": 0, "maxwg": 256, "agpr": 0}
    ]
    r_bad_lds = evaluate_readelf_rows(bad_lds_rows, max_spill_sum=82, max_lds=65536)
    assert r_bad_lds["ok"] is False and len(r_bad_lds["lds_violations"]) == 1

    # New v05 kernel spill must fail when zero_spill_substrs=["_v05"]
    bad_v05_rows = rows + [
        {"kernel": "k_bad_v05_kernel", "vgpr": 64, "sgpr": 48, "lds": 0, "spill": 1, "priv": 0, "maxwg": 256, "agpr": 0}
    ]
    r_bad_v05 = evaluate_readelf_rows(bad_v05_rows, max_spill_sum=90, max_lds=65536, zero_spill_substrs=["_v05"])
    assert r_bad_v05["ok"] is False and len(r_bad_v05["zero_spill_violations"]) == 1

    # 2. objdump stray AVX-512 detector
    clean_disasm = """\
0000000000401000 <gx::cpumoe::dot_iq3s_avx512(float const*, unsigned char const*)>:
  401004:\t62 f2 7d 48 50 c0    \tvpdpbusd %zmm0,%zmm1,%zmm2
  40100a:\tc5 f8 92 c8          \tkmovw  %eax,%k1

0000000000402000 <gx::serve::HttpServer::handle_request()>:
  402004:\tc5 fc 58 c1          \tvaddps %ymm1,%ymm0,%ymm0
  402008:\tc3                   \tret
"""
    avx_ok = scan_objdump_for_stray_avx512(clean_disasm)
    assert avx_ok["ok"] is True and avx_ok["stray_non_avx512_syms"] == 0 and avx_ok["allowed_avx512_insns"] == 2

    tainted_disasm = clean_disasm + """\
0000000000403000 <gx::serve::RadixCache::lookup()>:
  403004:\t62 f1 7c 48 58 c1    \tvaddps %zmm1,%zmm0,%zmm0
"""
    avx_bad = scan_objdump_for_stray_avx512(tainted_disasm)
    assert avx_bad["ok"] is False and avx_bad["stray_non_avx512_syms"] == 1

    # 3. ldd parser
    ldd_clean = """\
        linux-vdso.so.1 (0x00007fff00000000)
        libamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x00007f0000000000)
        libc.so.6 => /usr/lib/libc.so.6 (0x00007f0000100000)
"""
    assert parse_ldd_output(ldd_clean)["ok"] is True
    ldd_missing = ldd_clean + "        librocblas.so.4 => not found\n"
    ldd_bad_res = parse_ldd_output(ldd_missing)
    assert ldd_bad_res["ok"] is False and ldd_bad_res["ldd_bad"] == 1

    # 4. -fno-gpu-rdc hygiene check (both ROCm 6/7 hipv4 and ROCm 10.2 hip-amdgcn--gfx1100 linked ELF)
    rdc_clean = evaluate_rdc_hygiene(
        section_names=[".text", ".rodata", ".hip_fatbin", ".bss"],
        offload_stdout="Extracting offload bundle: /tmp/a-hipv4-amdgcn-amd-amdhsa--gfx1100\n",
        symbol_names=["main", "gx_tu_serve_host_manifest", "__hip_fatbin"],
    )
    assert rdc_clean["ok"] is True and rdc_clean["has_hip_fatbin"] is True and rdc_clean["has_linked_hsaco"] is True

    rdc_clean_rocm10 = evaluate_rdc_hygiene(
        section_names=[".text", ".rodata", ".hip_fatbin", ".bss"],
        offload_stdout="Extracting offload bundle: /tmp/gfx11-qfn-tp2.0.hip-amdgcn-amd-amdhsa--gfx1100\n",
        symbol_names=["main", "__hip_fatbin"],
    )
    assert rdc_clean_rocm10["ok"] is True and rdc_clean_rocm10["has_linked_hsaco"] is True

    rdc_tainted_sec = evaluate_rdc_hygiene(
        section_names=[".text", ".llvmbc", ".hip_fatbin"],
        offload_stdout="",
        symbol_names=["main"],
    )
    assert rdc_tainted_sec["ok"] is False and ".llvmbc" in rdc_tainted_sec["rdc_bad_sections"]

    rdc_tainted_bc = evaluate_rdc_hygiene(
        section_names=[".text", ".hip_fatbin"],
        offload_stdout="Extracting offload bundle: /tmp/a-hip-amdgcn-amd-amdhsa-gfx1100.bc\n",
        symbol_names=["main"],
    )
    assert rdc_tainted_bc["ok"] is False and len(rdc_tainted_bc["rdc_bad_offload"]) == 1

    rdc_tainted_magic = evaluate_rdc_hygiene(
        section_names=[".text", ".hip_fatbin"],
        offload_stdout="Extracting offload bundle: /tmp/gfx11-qfn-tp2.0.hip-amdgcn-amd-amdhsa--gfx1100\n",
        symbol_names=["main"],
        bitcode_bundles=["bitcode-magic:gfx11-qfn-tp2.0.hip-amdgcn-amd-amdhsa--gfx1100"],
    )
    assert rdc_tainted_magic["ok"] is False and len(rdc_tainted_magic["rdc_bad_offload"]) == 1

    print("audit_tu_split.py --self-test: ALL PASS (4/4 subsystems verified offline)")
    return 0


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Audit gfx11-engine binaries/objects for v0.5.0 TU-split gates.")
    ap.add_argument("targets", nargs="*", help="Paths to built binaries or .o files")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests without built binaries")
    ap.add_argument("--max-spill-sum", type=int, default=DEFAULT_MAX_SPILL_SUM, help="Global spill sum ceiling")
    ap.add_argument("--max-lds", type=int, default=DEFAULT_MAX_LDS, help="Max LDS bytes per kernel")
    ap.add_argument(
        "--zero-spill-substr",
        action="append",
        default=[],
        help="Kernel name substring that must have spill==0 and priv==0 (repeatable)",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.targets:
        ap.error("provide at least one target binary/object or pass --self-test")

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    results = [
        audit_target(
            t,
            repo_root=repo_root,
            max_spill_sum=args.max_spill_sum,
            max_lds=args.max_lds,
            zero_spill_substrs=args.zero_spill_substr,
        )
        for t in args.targets
    ]
    all_ok = all(r["ok"] for r in results)

    if args.json:
        print(json.dumps({"ok": all_ok, "results": results}, indent=2))
    else:
        for r in results:
            status = "PASS" if r["ok"] else "FAIL"
            isa = r.get("isa", {})
            avx = r.get("avx512", {})
            ldd = r.get("ldd", {})
            rdc = r.get("rdc", {})
            print(
                f"[{status}] {r['target']} "
                f"kernels={isa.get('kernel_count', 'err')} "
                f"SPILL_SUM={isa.get('spill_sum', 'err')}/{args.max_spill_sum} "
                f"max_lds={isa.get('max_lds', 'err')}/{args.max_lds} "
                f"STRAY_AVX512={avx.get('stray_non_avx512_syms', 'err')} "
                f"ldd_bad={ldd.get('ldd_bad', 'err')} "
                f"rdc_ok={rdc.get('ok', False)}"
            )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
