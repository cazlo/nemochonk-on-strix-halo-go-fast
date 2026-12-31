#!/usr/bin/env python3
"""Generate a local d2t-trimmed MTP draft GGUF from a verified NemoChonk MTP GGUF.

Strictly derives all weights from a trusted local MTP GGUF (zero external weights):
- Preserves all non-`output.weight` tensors (including full `token_embd.weight` and
  `blk.40.*` MoE/MQA weights) byte-for-byte.
- Slices `output.weight` rows to `vocab_size` selected target token IDs without
  re-quantizing (byte-for-byte row copy).
- Appends a 1D `GGML_TYPE_I32` tensor named `d2t` containing the absolute target
  token IDs (`0 <= d2t[draft_id] < n_vocab_full`) for `ggml_set_rows` in
  `src/models/nemochonk.cpp`.

Default token selection uses Mistral Tekken BPE ordering (tokens 0..999 are all
special/control tokens including `[TOOL_CALLS]`, `[ARGS]`, `[THINK]`, `[/THINK]`,
tokens 1000..1255 are all 256 raw byte tokens, and tokens 1256+ are ordered by
decreasing BPE merge frequency). Optionally accepts `--corpus <path>` to boost
tokens present in a target text/code corpus (tokenized via substring/byte match
or a pre-tokenized ID list).
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from collections import Counter
from typing import Dict, List, Tuple

GGUF_MAGIC = b"GGUF"
GGML_TYPE_I32 = 26

# (block_size, type_size_bytes) for GGML types relevant to GGUF tensors
GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 54),  # IQ2_XXS
    17: (256, 66),  # IQ2_XS
    18: (256, 82),  # IQ3_XXS
    19: (32, 18),   # IQ1_S -> 256, 50 (fallback)
    20: (32, 18),   # IQ4_NL
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4
}

SCALAR_FMT = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<B",  # BOOL
    10: "<Q", # UINT64
    11: "<q", # INT64
    12: "<d", # FLOAT64
}


def align_up(offset: int, alignment: int) -> int:
    return (offset + alignment - 1) // alignment * alignment


def ggml_row_size(ggml_type: int, ne0: int) -> int:
    if ggml_type not in GGML_TYPE_INFO:
        raise ValueError(f"Unsupported ggml_type={ggml_type}")
    blck, tsz = GGML_TYPE_INFO[ggml_type]
    if ne0 % blck != 0:
        raise ValueError(f"ne0={ne0} not divisible by block size {blck} for type {ggml_type}")
    return (ne0 // blck) * tsz


def ggml_tensor_nbytes(ggml_type: int, dims: Tuple[int, ...]) -> int:
    row_bytes = ggml_row_size(ggml_type, dims[0])
    nrows = 1
    for d in dims[1:]:
        nrows *= d
    return row_bytes * nrows


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def skip_or_read_val(f, vtype: int, keep: bool):
    if vtype in SCALAR_FMT:
        fmt = SCALAR_FMT[vtype]
        sz = struct.calcsize(fmt)
        if keep:
            return struct.unpack(fmt, f.read(sz))[0]
        f.seek(sz, os.SEEK_CUR)
        return None
    if vtype == 8:  # STRING
        n = struct.unpack("<Q", f.read(8))[0]
        if keep:
            return f.read(n).decode("utf-8", errors="replace")
        f.seek(n, os.SEEK_CUR)
        return None
    if vtype == 9:  # ARRAY
        atype, count = struct.unpack("<IQ", f.read(12))
        if atype in SCALAR_FMT:
            sz = struct.calcsize(SCALAR_FMT[atype])
            if keep:
                return list(struct.unpack(f"<{count}{SCALAR_FMT[atype][1]}", f.read(sz * count)))
            f.seek(sz * count, os.SEEK_CUR)
            return None
        if keep:
            return [skip_or_read_val(f, atype, True) for _ in range(count)]
        for _ in range(count):
            skip_or_read_val(f, atype, False)
        return None
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def parse_gguf(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")

        kv_start = f.tell()
        alignment = 32
        tokens: List[str] = []
        token_types: List[int] = []

        for _ in range(n_kv):
            key = read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment":
                alignment = int(skip_or_read_val(f, vtype, True))
            elif key == "tokenizer.ggml.tokens":
                tokens = skip_or_read_val(f, vtype, True)
            elif key == "tokenizer.ggml.token_type":
                token_types = skip_or_read_val(f, vtype, True)
            else:
                skip_or_read_val(f, vtype, False)

        kv_end = f.tell()

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            tensors.append({
                "name": name,
                "nd": nd,
                "dims": dims,
                "type": ggml_type,
                "offset": offset,
                "nbytes": ggml_tensor_nbytes(ggml_type, dims),
            })

        data_start = align_up(f.tell(), alignment)
        return {
            "version": version,
            "n_tensors": n_tensors,
            "n_kv": n_kv,
            "kv_start": kv_start,
            "kv_end": kv_end,
            "alignment": alignment,
            "tokens": tokens,
            "token_types": token_types,
            "tensors": tensors,
            "data_start": data_start,
        }


def select_token_ids(
    n_vocab: int,
    vocab_size: int,
    tokens: List[str],
    token_types: List[int],
    corpus_path: str | None,
) -> List[int]:
    if vocab_size <= 0 or vocab_size >= n_vocab:
        raise ValueError(f"--vocab-size ({vocab_size}) must be in (0, {n_vocab})")

    # Always keep all non-normal (special/control) tokens and the first 1256 IDs
    # (Tekken special 0..999 + 256 raw byte tokens 1000..1255).
    mandatory = set(range(min(1256, n_vocab)))
    if token_types:
        for i, tt in enumerate(token_types):
            if tt != 1:
                mandatory.add(i)

    if len(mandatory) > vocab_size:
        raise ValueError(f"vocab_size={vocab_size} < mandatory special+byte tokens ({len(mandatory)})")

    if not corpus_path:
        # Tekken BPE IDs 1256..N-1 are already ordered by decreasing training frequency.
        selected = set(mandatory)
        for tid in range(n_vocab):
            if len(selected) >= vocab_size:
                break
            selected.add(tid)
        return sorted(selected)

    # Optional corpus frequency ranking: accepts either whitespace-separated integer
    # token IDs (if first non-empty line is purely integers) or raw text/code.
    with open(corpus_path, "r", encoding="utf-8", errors="replace") as cf:
        text = cf.read()

    counts: Counter[int] = Counter()
    parts = text.split()
    if parts and all(p.isdigit() for p in parts[: min(32, len(parts))]):
        for p in parts:
            tid = int(p)
            if 0 <= tid < n_vocab:
                counts[tid] += 1
    else:
        # Map GPT-2/Tekken byte-level space marker 'Ġ' and newline 'Ċ' to plain text
        # and score tokens appearing as substrings in the corpus.
        for tid, tok in enumerate(tokens):
            if tid in mandatory:
                continue
            plain = tok.replace("Ġ", " ").replace("Ċ", "\n").replace("ĉ", "\t")
            if plain and len(plain) <= 32:
                c = text.count(plain)
                if c > 0:
                    counts[tid] = c

    selected = set(mandatory)
    for tid, _ in counts.most_common():
        if len(selected) >= vocab_size:
            break
        selected.add(tid)
    # Fill remaining slots in Tekken BPE frequency order
    for tid in range(n_vocab):
        if len(selected) >= vocab_size:
            break
        selected.add(tid)
    return sorted(selected)


def copy_range(src_f, dst_f, src_offset: int, nbytes: int, chunk_size: int = 8 * 1024 * 1024) -> None:
    src_f.seek(src_offset)
    rem = nbytes
    while rem > 0:
        buf = src_f.read(min(rem, chunk_size))
        if not buf:
            raise EOFError(f"Unexpected EOF while copying {nbytes} bytes from offset {src_offset}")
        dst_f.write(buf)
        rem -= len(buf)


def write_trimmed_gguf(inp_path: str, out_path: str, vocab_size: int, corpus_path: str | None) -> None:
    meta = parse_gguf(inp_path)
    tensors = meta["tensors"]
    alignment = meta["alignment"]

    if any(t["name"] == "d2t" for t in tensors):
        raise ValueError(f"{inp_path} already contains a 'd2t' tensor")

    out_tensor = next((t for t in tensors if t["name"] == "output.weight"), None)
    if out_tensor is None:
        raise ValueError(f"{inp_path} does not contain 'output.weight'")
    if out_tensor["nd"] < 2:
        raise ValueError(f"Unexpected output.weight dims: {out_tensor['dims']}")

    n_embd = out_tensor["dims"][0]
    n_vocab = out_tensor["dims"][1]
    if meta["tokens"] and len(meta["tokens"]) != n_vocab:
        raise ValueError(f"tokenizer vocab ({len(meta['tokens'])}) != output.weight ne[1] ({n_vocab})")

    selected_ids = select_token_ids(n_vocab, vocab_size, meta["tokens"], meta["token_types"], corpus_path)
    assert len(selected_ids) == vocab_size
    assert selected_ids[0] >= 0 and selected_ids[-1] < n_vocab

    row_bytes = ggml_row_size(out_tensor["type"], n_embd)
    out_dims_new = (n_embd, vocab_size) + tuple(out_tensor["dims"][2:])
    out_nbytes_new = row_bytes * vocab_size
    d2t_bytes = struct.pack(f"<{vocab_size}i", *selected_ids)

    # Plan output tensor table (preserve order, slice output.weight, append d2t)
    out_entries = []
    cur_off = 0
    for t in tensors:
        cur_off = align_up(cur_off, alignment)
        if t["name"] == "output.weight":
            out_entries.append({
                "name": "output.weight",
                "nd": t["nd"],
                "dims": out_dims_new,
                "type": t["type"],
                "new_offset": cur_off,
                "new_nbytes": out_nbytes_new,
                "src": t,
                "kind": "slice_output",
            })
            cur_off += out_nbytes_new
        else:
            out_entries.append({
                "name": t["name"],
                "nd": t["nd"],
                "dims": t["dims"],
                "type": t["type"],
                "new_offset": cur_off,
                "new_nbytes": t["nbytes"],
                "src": t,
                "kind": "copy",
            })
            cur_off += t["nbytes"]

    cur_off = align_up(cur_off, alignment)
    out_entries.append({
        "name": "d2t",
        "nd": 1,
        "dims": (vocab_size,),
        "type": GGML_TYPE_I32,
        "new_offset": cur_off,
        "new_nbytes": len(d2t_bytes),
        "src": None,
        "kind": "d2t",
    })

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"

    with open(inp_path, "rb") as src_f, open(tmp_path, "wb") as dst_f:
        # 1. Header
        dst_f.write(GGUF_MAGIC)
        dst_f.write(struct.pack("<IQQ", meta["version"], len(out_entries), meta["n_kv"]))

        # 2. Raw metadata KV section (byte-for-byte identical)
        copy_range(src_f, dst_f, meta["kv_start"], meta["kv_end"] - meta["kv_start"])

        # 3. Tensor info table
        for e in out_entries:
            name_b = e["name"].encode("utf-8")
            dst_f.write(struct.pack("<Q", len(name_b)))
            dst_f.write(name_b)
            dst_f.write(struct.pack("<I", e["nd"]))
            dst_f.write(struct.pack(f"<{e['nd']}Q", *e["dims"]))
            dst_f.write(struct.pack("<IQ", e["type"], e["new_offset"]))

        # 4. Pad to data_start
        header_end = dst_f.tell()
        new_data_start = align_up(header_end, alignment)
        if new_data_start > header_end:
            dst_f.write(b"\x00" * (new_data_start - header_end))

        # 5. Tensor payloads
        for e in out_entries:
            target_pos = new_data_start + e["new_offset"]
            cur_pos = dst_f.tell()
            if target_pos > cur_pos:
                dst_f.write(b"\x00" * (target_pos - cur_pos))
            assert dst_f.tell() == target_pos

            if e["kind"] == "copy":
                copy_range(src_f, dst_f, meta["data_start"] + e["src"]["offset"], e["new_nbytes"])
            elif e["kind"] == "slice_output":
                src_base = meta["data_start"] + e["src"]["offset"]
                # Batch contiguous ID runs for fast I/O (default Tekken prefix is 1 contiguous copy!)
                i = 0
                n = len(selected_ids)
                while i < n:
                    start_id = selected_ids[i]
                    j = i + 1
                    while j < n and selected_ids[j] == selected_ids[j - 1] + 1:
                        j += 1
                    run_len = j - i
                    copy_range(src_f, dst_f, src_base + start_id * row_bytes, run_len * row_bytes)
                    i = j
            elif e["kind"] == "d2t":
                dst_f.write(d2t_bytes)

    os.replace(tmp_path, out_path)

    # Verify written GGUF header
    check = parse_gguf(out_path)
    chk_out = next(t for t in check["tensors"] if t["name"] == "output.weight")
    chk_d2t = next(t for t in check["tensors"] if t["name"] == "d2t")
    assert chk_out["dims"][:2] == (n_embd, vocab_size), f"Bad output.weight dims: {chk_out['dims']}"
    assert chk_d2t["dims"] == (vocab_size,) and chk_d2t["type"] == GGML_TYPE_I32
    assert len(check["tensors"]) == meta["n_tensors"] + 1

    in_mb = os.path.getsize(inp_path) / (1024 * 1024)
    out_mb = os.path.getsize(out_path) / (1024 * 1024)
    old_head_mb = out_tensor["nbytes"] / (1024 * 1024)
    new_head_mb = out_nbytes_new / (1024 * 1024)
    print(
        f"[OK] {out_path}: vocab={vocab_size}/{n_vocab}, "
        f"output.weight {old_head_mb:.1f} MiB -> {new_head_mb:.1f} MiB, "
        f"total {in_mb:.1f} MiB -> {out_mb:.1f} MiB"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Trim NemoChonk MTP draft GGUF output.weight with d2t mapping.")
    ap.add_argument("-i", "--input", required=True, help="Path to verified full MTP GGUF (e.g. mtp-...-Q8_0.gguf)")
    ap.add_argument("-o", "--output", required=True, help="Output trimmed GGUF path (e.g. mtp-d2t-32k.gguf)")
    ap.add_argument(
        "--vocab-size",
        type=int,
        default=32768,
        help="Draft vocabulary size (e.g. 16384, 32768, 65536; default: 32768)",
    )
    ap.add_argument(
        "--corpus",
        default=None,
        help="Optional corpus text or whitespace-separated token ID file to prioritize tokens",
    )
    args = ap.parse_args()
    write_trimmed_gguf(args.input, args.output, args.vocab_size, args.corpus)
    return 0


if __name__ == "__main__":
    sys.exit(main())
