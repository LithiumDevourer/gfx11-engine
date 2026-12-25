#!/usr/bin/env python3
"""Minimal GGUF tokenizer: greedy longest-match over the byte-level vocab.

usage: tok.py <shard.gguf> "text to encode"
Prints space-separated token ids.
"""
import struct
import sys


def read_kv(path, want):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise SystemExit("not a gguf: %r" % magic)
        struct.unpack("<I", f.read(4))[0]
        struct.unpack("<Q", f.read(8))[0]   # n_tensors
        nkv = struct.unpack("<Q", f.read(8))[0]

        def rd_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        sizes = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

        def rd_val(t):
            if t == 8:
                return rd_str()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                return [rd_val(et) for _ in range(n)]
            s = sizes[t]
            return struct.unpack(s, f.read(struct.calcsize(s)))[0]

        for _ in range(nkv):
            k = rd_str()
            t = struct.unpack("<I", f.read(4))[0]
            v = rd_val(t)
            if k == want:
                return v
    return None


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + \
        list(range(0xA1, 0xAC)) + list(range(0xAE, 0xFF))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    toks = read_kv(sys.argv[1], "tokenizer.ggml.tokens")
    if not toks:
        raise SystemExit("no tokenizer.ggml.tokens")
    if sys.argv[2] == "--show":
        for a in sys.argv[3:]:
            print(a, repr(toks[int(a)]))
        return
    if sys.argv[2] == "--len":
        print("vocab", len(toks), "max-len", max(len(t) for t in toks))
        return
    dec = byte_decoder()
    table = {}
    for i, t in enumerate(toks):
        try:
            b = bytes(dec[c] for c in t)
        except KeyError:
            continue
        table.setdefault(b, i)
    maxlen = max(len(k) for k in table)

    dbg = len(sys.argv) > 3 and sys.argv[3] == "--dbg"
    if sys.argv[2] == "--file":
        text = open(sys.argv[3], "r", encoding="utf-8").read().rstrip("\n")
    else:
        text = sys.argv[2]
    data = text.encode("utf-8")
    ids, i = [], 0
    while i < len(data):
        hit = None
        for ln in range(min(maxlen, len(data) - i), 0, -1):
            t = table.get(data[i:i + ln])
            if t is not None:
                hit = (t, ln)
                break
        if hit is None:
            raise SystemExit("no token for byte %r at %d" % (data[i:i + 1], i))
        if dbg: print("step", i, "id", hit[0], "len", hit[1], repr(data[i:i+hit[1]]))
        ids.append(hit[0])
        i += hit[1]
    print(" ".join(str(t) for t in ids))


if __name__ == "__main__":
    main()
