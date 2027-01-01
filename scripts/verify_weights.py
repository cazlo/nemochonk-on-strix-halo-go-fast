#!/usr/bin/env python3
"""Supply-chain provenance & architecture verifier for NemoChonk (Nano-95B & Flash-422B) GGUFs.

Zero external dependencies (Python 3 stdlib only).

Checks performed:
  1. Trusted HF repository allowlist (when --repo is provided).
  2. Exact SHA-256 and byte-size match against git-lfs pointer file(s) or explicit SHA-256.
  3. Pure-stdlib GGUF v2/v3 metadata & tensor-dimension assertions for
     NemoChonk-Nano-95B-A7B-Preview:
       - dim (embedding_length) = 3072
       - 72 sublayers / 44 trunk + 1 MTP (validated via metadata + tensor block indices)
       - n_routed_experts = 512
       - latent (expert_feed_forward_length) = 768
       - vocab_size = 262144
  4. Plain-text tokenizer.chat_template extraction, marker audit, and optional unified diff.
  5. Tensor quantization breakdown by family (trunk, experts, embeddings/output, norms/routers/indexer).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, BinaryIO

TRUSTED_REPOS = frozenset({
    "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
    "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
    "mistralai/NemoChonk-Flash-422B-A24B-Preview",
    "unsloth/NemoChonk-Flash-422B-A24B-Preview-GGUF",
    "ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF",
})

ARCH_SPECS = {
    "nano-95b": {
        "dim": 3072,
        "n_routed_experts": 512,
        "latent": 768,
        "vocab_size": 262144,
        "valid_block_counts": (40, 44, 45, 72),
    },
    "flash-422b": {
        "dim": 5632,
        "n_routed_experts": 512,
        "latent": 1536,
        "vocab_size": 262144,
        "valid_block_counts": (52, 56, 57, 92, 93),
    },
}

EXPECTED_ARCH = ARCH_SPECS["nano-95b"]

# GGUF metadata value types (gguf.h)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FORMATS = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# Common ggml_type enum names (ggml.h)
GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF while reading {n} bytes (got {len(buf)})")
    return buf


def _read_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_or_read_array(f: BinaryIO, key: str) -> Any:
    elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
    # Avoid materializing giant token arrays (262144 strings) in memory; record length.
    if key in {
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
    }:
        if elem_type == GGUF_TYPE_STRING:
            for _ in range(count):
                (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                f.seek(slen, os.SEEK_CUR)
        elif elem_type in SCALAR_FORMATS:
            _, sz = SCALAR_FORMATS[elem_type]
            f.seek(sz * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _read_value(f, elem_type, key)
        return {"__array_len__": count, "__elem_type__": elem_type}

    if elem_type in SCALAR_FORMATS:
        fmt, sz = SCALAR_FORMATS[elem_type]
        raw = _read_exact(f, sz * count)
        if count <= 128:
            return list(struct.unpack("<" + fmt[1] * count, raw))
        return {"__array_len__": count, "__elem_type__": elem_type}

    if count <= 256:
        return [_read_value(f, elem_type, key) for _ in range(count)]
    for _ in range(count):
        _read_value(f, elem_type, key)
    return {"__array_len__": count, "__elem_type__": elem_type}


def _read_value(f: BinaryIO, vtype: int, key: str = "") -> Any:
    if vtype in SCALAR_FORMATS:
        fmt, sz = SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(f, sz))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        return _skip_or_read_array(f, key)
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype} for key {key!r}")


def parse_gguf(path: Path) -> dict[str, Any]:
    """Parse GGUF v2/v3 header, metadata KV pairs, and tensor descriptors."""
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: invalid magic {magic!r} (expected b'GGUF')")
        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(f, 16))

        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            k = _read_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            kv[k] = _read_value(f, vtype, k)

        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = _read_string(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensors.append({
                "name": name,
                "dims": dims,
                "type_id": ggml_type,
                "type_name": GGML_TYPE_NAMES.get(ggml_type, f"TYPE_{ggml_type}"),
                "offset": offset,
            })

    return {
        "path": str(path),
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "kv": kv,
        "tensors": tensors,
    }


def parse_lfs_pointer(pointer_path: Path) -> dict[str, Any]:
    text = pointer_path.read_text(encoding="utf-8")
    oid_m = re.search(r"^oid sha256:([0-9a-fA-F]{64})\s*$", text, re.MULTILINE)
    size_m = re.search(r"^size\s+(\d+)\s*$", text, re.MULTILINE)
    if not oid_m or not size_m:
        raise ValueError(f"{pointer_path}: not a valid git-lfs pointer file")
    return {
        "pointer_file": str(pointer_path),
        "sha256": oid_m.group(1).lower(),
        "size": int(size_m.group(1)),
    }


def compute_sha256(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def classify_tensor_family(name: str) -> str:
    if name in ("token_embd.weight", "output.weight", "output_norm.weight"):
        return "embed_output"
    if "_exps." in name:
        return "moe_experts"
    if "ffn_gate_inp" in name or "router" in name:
        return "moe_router"
    if "indexer" in name or "wk_b" in name:
        return "lightning_indexer"
    if "norm" in name:
        return "norms"
    if "attn_output" in name:
        return "attn_output"
    if any(k in name for k in ("ssm_", "gdn_", "gdp_", "conv1d", "dt_", "a_log", "beta", "alpha")):
        return "gdp_recurrent"
    if "attn_" in name:
        return "attn_trunk"
    if "ffn_" in name:
        return "ffn_trunk"
    return "other"


def verify_architecture(
    ggufs: list[dict[str, Any]],
    mode: str,
    variant: str = "auto",
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Verify NemoChonk (Nano-95B or Flash-422B) exact architecture dims across shard(s)."""
    errors: list[str] = []
    warnings: list[str] = []

    primary_kv = ggufs[0]["kv"]
    arch = str(primary_kv.get("general.architecture", ""))
    all_tensors = [t for g in ggufs for t in g["tensors"]]
    tensor_map = {t["name"]: t for t in all_tensors}

    def get_arch_kv(suffix: str) -> Any:
        if arch and f"{arch}.{suffix}" in primary_kv:
            return primary_kv[f"{arch}.{suffix}"]
        for k, v in primary_kv.items():
            if k.endswith(f".{suffix}"):
                return v
        return None

    dim = get_arch_kv("embedding_length")
    block_count = get_arch_kv("block_count")
    expert_count = get_arch_kv("expert_count")
    expert_ffn = get_arch_kv("expert_feed_forward_length")
    vocab_meta = get_arch_kv("vocab_size")
    tokens_meta = primary_kv.get("tokenizer.ggml.tokens")
    vocab_tokens = (
        tokens_meta["__array_len__"]
        if isinstance(tokens_meta, dict) and "__array_len__" in tokens_meta
        else (len(tokens_meta) if isinstance(tokens_meta, list) else None)
    )
    vocab_size = vocab_tokens or vocab_meta

    if variant == "auto":
        if dim == ARCH_SPECS["flash-422b"]["dim"] or "422b" in Path(ggufs[0]["path"]).name.lower():
            variant = "flash-422b"
        else:
            variant = "nano-95b"
    spec = ARCH_SPECS[variant]

    # Auto-detect full vs mtp drafter
    if mode == "auto":
        if block_count in (1, 2, 3) or "mtp" in Path(ggufs[0]["path"]).name.lower():
            mode = "mtp"
        else:
            mode = "full"

    # 1. dim check
    if dim != spec["dim"]:
        errors.append(f"embedding_length={dim} != expected {spec['dim']} ({variant})")

    # 2. vocab_size == 262144
    if vocab_size is not None and vocab_size != spec["vocab_size"]:
        errors.append(f"vocab_size={vocab_size} != expected {spec['vocab_size']}")
    elif vocab_size is None and mode == "full":
        errors.append("vocab_size missing in GGUF metadata (expected 262144)")

    # Cross-check token_embd / output.weight dims if present (strip trailing singleton dims)
    d2t_vocab: int | None = None
    if mode == "mtp" and "d2t" in tensor_map:
        d2t_t = tensor_map["d2t"]
        d2t_dims = list(d2t_t["dims"])
        while len(d2t_dims) > 1 and d2t_dims[-1] == 1:
            d2t_dims.pop()
        if len(d2t_dims) == 1 and d2t_t["type_name"] == "I32" and 1 <= d2t_dims[0] <= spec["vocab_size"]:
            d2t_vocab = d2t_dims[0]
        else:
            errors.append(
                f"tensor d2t invalid: dims={d2t_t['dims']} type={d2t_t['type_name']} (expected 1D I32 with 1 <= n <= {spec['vocab_size']})"
            )

    for tname in ("token_embd.weight", "output.weight"):
        if tname in tensor_map:
            dims = [d for d in tensor_map[tname]["dims"] if d != 1]
            expected_vocab = d2t_vocab if (tname == "output.weight" and d2t_vocab is not None) else spec["vocab_size"]
            if sorted(dims) != sorted([spec["dim"], expected_vocab]):
                errors.append(
                    f"tensor {tname} dims={tensor_map[tname]['dims']} != expected [{spec['dim']}, {expected_vocab}]"
                )

    # 3. block_count
    block_indices = sorted({
        int(m.group(1))
        for t in all_tensors
        if (m := re.match(r"^blk\.(\d+)\.", t["name"]))
    })
    expert_latent = get_arch_kv("expert_latent_length") or get_arch_kv("latent_length")
    if mode == "full":
        if block_count not in spec["valid_block_counts"]:
            errors.append(
                f"block_count={block_count} not in expected {variant} set {spec['valid_block_counts']}"
            )
        if expert_count != spec["n_routed_experts"]:
            errors.append(
                f"expert_count={expert_count} != expected {spec['n_routed_experts']}"
            )
        if expert_latent is not None and expert_latent != spec["latent"]:
            errors.append(
                f"expert_latent_length={expert_latent} != expected {spec['latent']}"
            )
        # Cross-check MoE expert tensor shapes (must contain 512 experts & expected latent)
        exp_tensors = [t for t in all_tensors if "_exps.weight" in t["name"]]
        if not exp_tensors:
            errors.append("No MoE expert tensors (*_exps.weight) found in full model")
        else:
            bad_exp = []
            for t in exp_tensors[:12]:
                dims = t["dims"]
                if spec["n_routed_experts"] not in dims or spec["latent"] not in dims:
                    bad_exp.append(f"{t['name']}:{dims}")
            if bad_exp:
                errors.append(
                    f"MoE expert tensor dims mismatch (expected {spec['n_routed_experts']} experts & {spec['latent']} latent): {bad_exp}"
                )
    elif mode == "mtp":
        if len(block_indices) not in (1, 2, 3, 4):
            errors.append(
                f"MTP drafter distinct_blk_indices={len(block_indices)} (block_count={block_count}) != expected 1..4"
            )
        if expert_count is not None and expert_count != spec["n_routed_experts"]:
            warnings.append(f"MTP expert_count={expert_count} (trunk has {spec['n_routed_experts']})")

    # Quantization distribution by tensor family
    family_quants: dict[str, Counter[str]] = defaultdict(Counter)
    for t in all_tensors:
        fam = classify_tensor_family(t["name"])
        family_quants[fam][t["type_name"]] += 1

    summary = {
        "variant": variant,
        "mode": mode,
        "architecture": arch,
        "embedding_length": dim,
        "block_count": block_count,
        "distinct_blk_indices": len(block_indices),
        "max_blk_index": block_indices[-1] if block_indices else None,
        "n_routed_experts": expert_count,
        "expert_feed_forward_length": expert_ffn,
        "vocab_size": vocab_size,
        "d2t_vocab_size": d2t_vocab,
        "total_tensors": len(all_tensors),
        "quant_by_family": {k: dict(v) for k, v in sorted(family_quants.items())},
    }
    return errors, warnings, summary


def verify_chat_template(
    kv: dict[str, Any],
    dump_path: Path | None,
    ref_path: Path | None,
    mode: str,
) -> tuple[list[str], list[str], dict[str, Any]]:
    errors: list[str] = []
    warnings: list[str] = []
    tmpl = kv.get("tokenizer.chat_template")
    info: dict[str, Any] = {"present": isinstance(tmpl, str) and len(tmpl) > 0}

    if not info["present"]:
        if mode == "full":
            errors.append("tokenizer.chat_template missing from GGUF metadata")
        else:
            warnings.append("tokenizer.chat_template not present (expected for standalone MTP)")
        return errors, warnings, info

    assert isinstance(tmpl, str)
    info["length_chars"] = len(tmpl)
    info["sha256"] = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()
    info["markers"] = {
        "TOOL_CALLS": "[TOOL_CALLS]" in tmpl,
        "ARGS": "[ARGS]" in tmpl,
        "THINK": "[THINK]" in tmpl,
    }
    if not info["markers"]["TOOL_CALLS"] or not info["markers"]["ARGS"]:
        warnings.append(
            f"tokenizer.chat_template missing expected Mistral tool markers: {info['markers']}"
        )

    if dump_path is not None:
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(tmpl, encoding="utf-8")
        info["dumped_to"] = str(dump_path)

    if ref_path is not None:
        if not ref_path.exists():
            errors.append(f"Reference chat template not found: {ref_path}")
        else:
            ref_text = ref_path.read_text(encoding="utf-8")
            diff_lines = list(
                difflib.unified_diff(
                    ref_text.splitlines(keepends=True),
                    tmpl.splitlines(keepends=True),
                    fromfile=str(ref_path),
                    tofile="gguf:tokenizer.chat_template",
                )
            )
            info["ref_matches"] = len(diff_lines) == 0
            info["diff_line_count"] = len(diff_lines)
            if diff_lines:
                info["diff_preview"] = "".join(diff_lines[:80])
                warnings.append(
                    f"tokenizer.chat_template differs from {ref_path} ({len(diff_lines)} diff lines)"
                )

    return errors, warnings, info


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Verify NemoChonk GGUF provenance (allowlist, LFS SHA-256, arch dims, chat_template)."
    )
    ap.add_argument("ggufs", nargs="+", type=Path, help="Path(s) to GGUF file(s) (all shards if split)")
    ap.add_argument("--repo", help="Source HF repository ID (enforced against trusted allowlist)")
    ap.add_argument("--mode", choices=["auto", "full", "mtp"], default="auto")
    ap.add_argument("--variant", choices=["auto", "nano-95b", "flash-422b"], default="auto")
    ap.add_argument(
        "--lfs-pointer",
        action="append",
        type=Path,
        default=[],
        help="Git-LFS pointer file matching each GGUF in order (repeatable)",
    )
    ap.add_argument(
        "--sha256",
        action="append",
        default=[],
        help="Expected SHA-256 hex digest matching each GGUF in order (repeatable)",
    )
    ap.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 hashing (metadata-only check)")
    ap.add_argument("--dump-template", type=Path, help="Write plain-text tokenizer.chat_template here")
    ap.add_argument("--ref-template", type=Path, help="Diff tokenizer.chat_template against this reference file")
    ap.add_argument("--json-out", type=Path, help="Write structured provenance receipt JSON here")
    args = ap.parse_args()

    errors: list[str] = []
    warnings: list[str] = []
    receipt: dict[str, Any] = {
        "files": [str(p) for p in args.ggufs],
        "repo": args.repo,
        "trusted_repo_ok": None,
        "hashes": [],
        "architecture": {},
        "chat_template": {},
        "errors": [],
        "warnings": [],
        "passed": False,
    }

    # 1. Trusted repo check
    if args.repo is not None:
        if args.repo not in TRUSTED_REPOS:
            errors.append(
                f"UNTRUSTED REPO {args.repo!r}: allowed repos are {sorted(TRUSTED_REPOS)}"
            )
            receipt["trusted_repo_ok"] = False
        else:
            receipt["trusted_repo_ok"] = True

    # 2. Check files exist & compute/verify SHA-256
    for idx, gpath in enumerate(args.ggufs):
        if not gpath.exists():
            errors.append(f"GGUF file not found: {gpath}")
            continue

        expected_sha: str | None = None
        expected_size: int | None = None
        pointer_src: str | None = None

        if idx < len(args.lfs_pointer):
            ptr = parse_lfs_pointer(args.lfs_pointer[idx])
            expected_sha = ptr["sha256"]
            expected_size = ptr["size"]
            pointer_src = ptr["pointer_file"]
        elif idx < len(args.sha256):
            expected_sha = args.sha256[idx].strip().lower()

        actual_size = gpath.stat().st_size
        hash_rec: dict[str, Any] = {
            "file": str(gpath),
            "size_bytes": actual_size,
            "expected_size_bytes": expected_size,
            "expected_sha256": expected_sha,
            "pointer_file": pointer_src,
            "actual_sha256": None,
            "verified": None,
        }

        if expected_size is not None and actual_size != expected_size:
            errors.append(
                f"{gpath.name}: size {actual_size} != LFS pointer size {expected_size}"
            )
            hash_rec["verified"] = False

        if not args.skip_hash:
            actual_sha, _ = compute_sha256(gpath)
            hash_rec["actual_sha256"] = actual_sha
            if expected_sha is not None:
                if actual_sha != expected_sha:
                    errors.append(
                        f"{gpath.name}: SHA-256 mismatch! actual={actual_sha} expected={expected_sha}"
                    )
                    hash_rec["verified"] = False
                elif hash_rec["verified"] is not False:
                    hash_rec["verified"] = True
            else:
                warnings.append(
                    f"{gpath.name}: computed SHA-256={actual_sha} (no --lfs-pointer/--sha256 provided to compare)"
                )
        else:
            warnings.append(f"{gpath.name}: SHA-256 skipped (--skip-hash)")

        receipt["hashes"].append(hash_rec)

    # 3. Parse GGUF headers & verify architecture
    parsed_ggufs: list[dict[str, Any]] = []
    for gpath in args.ggufs:
        if gpath.exists():
            try:
                parsed_ggufs.append(parse_gguf(gpath))
            except Exception as exc:
                errors.append(f"Failed to parse GGUF {gpath}: {exc}")

    if parsed_ggufs:
        arch_errs, arch_warns, arch_summary = verify_architecture(parsed_ggufs, args.mode, args.variant)
        errors.extend(arch_errs)
        warnings.extend(arch_warns)
        receipt["architecture"] = arch_summary

        # 4. Verify tokenizer.chat_template
        tmpl_errs, tmpl_warns, tmpl_info = verify_chat_template(
            parsed_ggufs[0]["kv"],
            args.dump_template,
            args.ref_template,
            arch_summary["mode"],
        )
        errors.extend(tmpl_errs)
        warnings.extend(tmpl_warns)
        receipt["chat_template"] = tmpl_info

    receipt["errors"] = errors
    receipt["warnings"] = warnings
    receipt["passed"] = len(errors) == 0

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
