#!/usr/bin/env python3
"""AMDGPU gfx942 ISA & Post-Link ELF Code-Object Resource Gate."""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys


def _parse_amdhsa_kernel_blocks(text: str) -> tuple[bool, list[dict]]:
    """Parse per-kernel YAML entries under `amdhsa.kernels:` at kernel-field indentation only.

    Returns ``(has_structured_section, kernels)``. Nested sub-mappings such as ``.args:``
    (which contain their own ``.name:`` entries) sit at deeper indentation and are ignored
    so an argument name can never spoof or hijack a kernel's identity or resource fields.
    """
    m = re.search(r"(?m)^([ \t]*)amdhsa\.kernels:\s*$", text)
    if not m:
        return False, []
    base_indent = len(m.group(1).expandtabs(4))
    lines = text[m.end():].splitlines()
    item_indent: int | None = None
    chunks: list[list[str]] = []
    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            continue
        if stripped in ("...", "---"):
            break
        indent = len(ln[: len(ln) - len(ln.lstrip(" \t"))].expandtabs(4))
        is_dash = stripped.startswith("- ") or stripped == "-"
        if indent < base_indent or (indent == base_indent and not is_dash):
            break
        if item_indent is None:
            if not is_dash:
                # Structured header present but non-sequence body: fail closed.
                return True, []
            item_indent = indent
        if indent == item_indent and is_dash:
            chunks.append([ln])
        elif chunks:
            chunks[-1].append(ln)
    if not chunks or item_indent is None:
        return True, []

    kernels: list[dict] = []
    for ch_lines in chunks:
        # Collect ONLY top-level key:value lines of this kernel mapping.
        # On the `- ` header line, the first key begins immediately after `- ` (column >= item_indent + 2).
        # Subsequent kernel-level fields share that exact indentation (field_indent).
        first = ch_lines[0].expandtabs(4)
        dash_pos = first.find("-")
        after_dash = first[dash_pos + 1:]
        lead_ws = len(after_dash) - len(after_dash.lstrip(" "))
        field_indent: int | None = None
        top_fields: list[str] = []
        if after_dash.strip():
            field_indent = dash_pos + 1 + lead_ws
            top_fields.append(after_dash.strip())
        for sub in ch_lines[1:]:
            exp = sub.expandtabs(4)
            s = exp.strip()
            if not s or s.startswith("#"):
                continue
            ind = len(exp) - len(exp.lstrip(" "))
            if field_indent is None:
                if ind <= item_indent or s.startswith("- ") or s == "-":
                    break
                field_indent = ind
            if ind == field_indent and not s.startswith("- ") and s != "-":
                top_fields.append(s)

        names: list[str] = []
        symbols: list[str] = []
        priv: list[int] = []
        spill: list[int] = []
        lds: list[int] = []
        registers: dict[str, list[int]] = {"vgpr": [], "sgpr": []}
        parse_ok = True
        # Require horizontal whitespace before any inline YAML `#` comment so a
        # token like `foo.kd#other` cannot be silently truncated into `foo.kd`.
        _id_re = r":[ \t]*(?:'([^']+)'|\"([^\"]+)\"|([^\s#'\"]+))(?:[ \t]+#.*)?[ \t]*$"
        _int_re = r":[ \t]*(\d+)(?:[ \t]+#.*)?[ \t]*$"
        for entry in top_fields:
            if re.match(r"^\.name\s*:", entry):
                mm = re.match(r"^\.name" + _id_re, entry)
                if mm:
                    names.append(mm.group(1) or mm.group(2) or mm.group(3))
                else:
                    parse_ok = False
            elif re.match(r"^\.symbol\s*:", entry):
                mm = re.match(r"^\.symbol" + _id_re, entry)
                if mm:
                    symbols.append(mm.group(1) or mm.group(2) or mm.group(3))
                else:
                    parse_ok = False
            elif re.match(r"^\.private_segment_fixed_size\s*:", entry):
                mm = re.match(r"^\.private_segment_fixed_size" + _int_re, entry)
                if mm:
                    priv.append(int(mm.group(1)))
                else:
                    parse_ok = False
            elif re.match(r"^\.vgpr_spill_count\s*:", entry):
                mm = re.match(r"^\.vgpr_spill_count" + _int_re, entry)
                if mm:
                    spill.append(int(mm.group(1)))
                else:
                    parse_ok = False
            elif re.match(r"^\.group_segment_fixed_size\s*:", entry):
                mm = re.match(r"^\.group_segment_fixed_size" + _int_re, entry)
                if mm:
                    lds.append(int(mm.group(1)))
                else:
                    parse_ok = False
            elif reg := re.match(r"^\.(vgpr|sgpr)_count\s*:", entry):
                mm = re.match(r"^\.(?:vgpr|sgpr)_count" + _int_re, entry)
                registers[reg.group(1)].append(int(mm.group(1)) if mm else -1)

        # Reject unparseable, duplicate, or conflicting kernel-level .name / .symbol identities.
        name = names[0] if len(names) == 1 else ""
        sym = symbols[0] if len(symbols) == 1 else ""
        identity_ok = (parse_ok and len(names) <= 1 and len(symbols) <= 1 and bool(name or sym))
        if identity_ok and name and sym and sym not in (name, f"{name}.kd"):
            identity_ok = False
        kernels.append({
            "name": name,
            "symbol": sym,
            "identity_ok": identity_ok,
            "private": priv,
            "vgpr_spill": spill,
            "lds": lds,
            **registers,
        })
    return True, kernels


def _complete_kernel_meta(k: dict) -> bool:
    return (
        bool(k.get("identity_ok"))
        and len(k["private"]) == 1
        and len(k["vgpr_spill"]) == 1
        and len(k["lds"]) == 1
    )


def audit_asm_text(text: str) -> dict:
    instructions = []
    for line in text.splitlines():
        code = line.split(";", 1)[0].split("//", 1)[0].strip()
        if code:
            instructions.append(code)
    scratch_load = sum(1 for line in instructions if re.match(r"^scratch_load(?:_|\b)", line))
    scratch_store = sum(1 for line in instructions if re.match(r"^scratch_store(?:_|\b)", line))
    s_barrier = sum(1 for line in instructions if re.match(r"^s_barrier\b", line))
    s_sleep = sum(1 for line in instructions if re.match(r"^s_sleep\b", line))
    vgpr_spills = [int(v) for v in re.findall(r"\.vgpr_spill_count:\s*(\d+)", text)]
    sgpr_spills = [int(v) for v in re.findall(r"\.sgpr_spill_count:\s*(\d+)", text)]
    private = [int(v) for v in re.findall(r"\.private_segment_fixed_size:\s*(\d+)", text)]
    vgpr_cnt = [int(v) for v in re.findall(r"\.vgpr_count:\s*(\d+)", text)]
    agpr_cnt = [int(v) for v in re.findall(r"\.agpr_count:\s*(\d+)", text)]
    sgpr_cnt = [int(v) for v in re.findall(r"\.sgpr_count:\s*(\d+)", text)]
    lds_bytes = [int(v) for v in re.findall(r"\.group_segment_fixed_size:\s*(\d+)", text)]
    has_struct, kernels = _parse_amdhsa_kernel_blocks(text)
    if has_struct:
        has_meta = bool(kernels) and all(_complete_kernel_meta(k) for k in kernels)
        if has_meta:
            vgpr_spills = [k["vgpr_spill"][0] for k in kernels]
            private = [k["private"][0] for k in kernels]
            lds_bytes = [k["lds"][0] for k in kernels]
    else:
        # Flat fallback requires positive, mutually consistent single-kernel evidence.
        # Parse line-by-line with horizontal whitespace only so an empty directive
        # (`.amdhsa_kernel\n.vgpr_spill_count: 0`) can never capture the next line.
        asm_k_decls: list[str] = []
        func_decls: list[str] = []
        decl_parse_ok = True
        for raw_ln in text.splitlines():
            code_ln = raw_ln.split(";", 1)[0].split("//", 1)[0].strip()
            if not code_ln:
                continue
            if re.match(r"^\.amdhsa_kernel(?:$|[ \t])", code_ln):
                mm = re.match(r"^\.amdhsa_kernel[ \t]+([A-Za-z_.$][A-Za-z0-9_.$]*)$", code_ln)
                if mm:
                    asm_k_decls.append(mm.group(1))
                else:
                    decl_parse_ok = False
            elif re.match(r"^\.type(?:$|[ \t])", code_ln) and "@function" in code_ln:
                mm = re.match(r"^\.type[ \t]+([A-Za-z_.$][A-Za-z0-9_.$]*)[ \t]*,[ \t]*@function$", code_ln)
                if mm:
                    func_decls.append(mm.group(1))
                else:
                    decl_parse_ok = False
        decl_names = set(asm_k_decls) | set(func_decls)
        single_kernel = (
            decl_parse_ok
            and len(asm_k_decls) <= 1
            and len(func_decls) <= 1
            and len(decl_names) == 1
        )
        has_meta = (
            single_kernel
            and len(vgpr_spills) == 1
            and len(private) == 1
            and len(lds_bytes) == 1
        )
    return {
        "has_metadata": has_meta,
        "scratch_load": scratch_load,
        "scratch_store": scratch_store,
        "s_barrier": s_barrier,
        "s_sleep": s_sleep,
        "vgpr_count_max": max(vgpr_cnt, default=0),
        "agpr_count_max": max(agpr_cnt, default=0),
        "sgpr_count_max": max(sgpr_cnt, default=0),
        "group_segment_fixed_size_max": max(lds_bytes, default=-1) if has_meta else -1,
        "vgpr_spill_count_max": max(vgpr_spills, default=-1) if has_meta else -1,
        "vgpr_spill_kernels": sum(1 for v in vgpr_spills if v != 0),
        # Note: on gfx942, when private_segment_fixed_size == 0 and scratch_load/store == 0,
        # nonzero sgpr_spill_count means scalar registers spilled into unused lanes of a VGPR
        # via v_writelane_b32 / v_readlane_b32 (0 B memory/scratch traffic).
        "sgpr_to_vgpr_lane_spill_max": max(sgpr_spills, default=0),
        "private_segment_fixed_size_max": max(private, default=-1) if has_meta else -1,
    }


def audit_co_elf(co_path: str, llvm_bin: str = "",
                 symbol: str = "v1864_ov1_runtime_roles") -> dict:
    if not llvm_bin:
        llvm_bin = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib", "llvm", "bin")
    readobj = subprocess.run(
        [f"{llvm_bin}/llvm-readobj", "--notes", co_path],
        capture_output=True, text=True, check=True,
    ).stdout
    objdump = subprocess.run(
        [f"{llvm_bin}/llvm-objdump", "-d", "--mcpu=gfx942", co_path],
        capture_output=True, text=True, check=True,
    ).stdout
    dis_lines = [ln.strip() for ln in objdump.splitlines() if "\t" in ln or "s_" in ln or "scratch_" in ln]
    co_scratch_ld = sum(1 for ln in dis_lines if re.search(r"\bscratch_load", ln))
    co_scratch_st = sum(1 for ln in dis_lines if re.search(r"\bscratch_store", ln))
    co_s_barrier  = sum(1 for ln in dis_lines if re.search(r"\bs_barrier\b", ln))
    # Require an exact disassembly symbol header (`<hex> <symbol>:`) rather than
    # substring matching, and bind ELF metadata strictly per kernel (or verified
    # single-kernel object) so a secondary kernel cannot mask missing target fields.
    dis_syms = re.findall(r"(?m)^[0-9a-fA-F]+\s+<([^>]+)>:\s*$", objdump)
    has_sym = symbol in dis_syms
    has_struct, kernels = _parse_amdhsa_kernel_blocks(readobj)
    if has_struct:
        all_complete = bool(kernels) and all(_complete_kernel_meta(k) for k in kernels)
        target_ks = [
            k for k in kernels
            if k["identity_ok"] and (k["name"] == symbol or k["symbol"] in (symbol, f"{symbol}.kd"))
        ]
        has_co_meta = (len(target_ks) == 1) and all_complete
        co_priv = [k["private"][0] for k in kernels if len(k["private"]) == 1]
        co_vgpr_spill = [k["vgpr_spill"][0] for k in kernels if len(k["vgpr_spill"]) == 1]
        co_lds = [k["lds"][0] for k in kernels if len(k["lds"]) == 1]
    else:
        co_priv = [int(v) for v in re.findall(r"\.private_segment_fixed_size:\s*(\d+)", readobj)]
        co_vgpr_spill = [int(v) for v in re.findall(r"\.vgpr_spill_count:\s*(\d+)", readobj)]
        co_lds = [int(v) for v in re.findall(r"\.group_segment_fixed_size:\s*(\d+)", readobj)]
        has_co_meta = (
            len(dis_syms) == 1
            and has_sym
            and len(co_priv) == 1
            and len(co_vgpr_spill) == 1
            and len(co_lds) == 1
        )
    return {
        "co_path": co_path,
        "entry_symbol_present": has_sym,
        "co_has_metadata": has_co_meta,
        "co_scratch_load": co_scratch_ld,
        "co_scratch_store": co_scratch_st,
        "co_s_barrier": co_s_barrier,
        "co_vgpr_spill_count_max": max(co_vgpr_spill, default=-1) if has_co_meta else -1,
        "co_private_segment_fixed_size_max": max(co_priv, default=-1) if has_co_meta else -1,
        "co_lds_bytes_max": max(co_lds, default=-1) if has_co_meta else -1,
        "co_passed": (
            has_sym
            and has_co_meta
            and max(co_priv) == 0
            and max(co_vgpr_spill) == 0
            and co_scratch_ld == 0
            and co_scratch_st == 0
            and 0 <= max(co_lds) <= 65536
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("asm_path")
    ap.add_argument("--co", default="", help="Optional post-link P.co to verify")
    ap.add_argument("--max-barriers", type=int, default=1)
    ap.add_argument("--symbol", default="v1864_ov1_runtime_roles",
                    help="Expected kernel entry symbol (EP8=v1864_ov1_runtime_roles, "
                         "EP16=stage_ep16_turbo_overlap)")
    ap.add_argument("--advisory", action="store_true")
    args = ap.parse_args()

    rep = audit_asm_text(pathlib.Path(args.asm_path).read_text(encoding="utf-8", errors="replace"))
    rep["path"] = args.asm_path
    asm_ok = (
        rep["has_metadata"]
        and rep["scratch_load"] == 0
        and rep["scratch_store"] == 0
        and rep["vgpr_spill_count_max"] == 0
        and rep["private_segment_fixed_size_max"] == 0
        and 0 <= rep["group_segment_fixed_size_max"] <= 65536
        and rep["s_barrier"] == args.max_barriers
    )
    if args.co:
        co_rep = audit_co_elf(args.co, symbol=args.symbol)
        rep["post_link_elf"] = co_rep
        asm_ok = asm_ok and co_rep["co_passed"] and (co_rep["co_s_barrier"] == args.max_barriers)
    rep["passed"] = bool(asm_ok)
    print(json.dumps(rep, indent=2))
    if not rep["passed"] and not args.advisory:
        sys.exit(1)


if __name__ == "__main__":
    main()
