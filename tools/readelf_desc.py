#!/usr/bin/env python3
"""tools/readelf_desc.py - exact AMDHSA kernel descriptor reader (45.7g).

The `.note` AMDGPU record payload is a MessagePack map. MessagePack multi-byte
integers, lengths and floats are BIG-ENDIAN - the 45.7f version unpacked them
little-endian, which crashed on real maps and, in the offset-scan fallback,
turned `max_flat_workgroup_size` 1024 (0x0400) into 4 and 256 (0x0100) into 1.
This version decodes the map properly and reads the fields the compiler emits.

Usage: python3 tools/readelf_desc.py build/test_tp2_fast [substr ...]
"""
import os
import struct
import subprocess
import sys
import tempfile

def _find_llvm_bin():
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    for sub in ("lib/llvm/bin", "llvm/bin"):
        cand = os.path.join(rocm, sub)
        if os.path.isfile(os.path.join(cand, "llvm-objdump")):
            return cand
    raise SystemExit(
        f"error: llvm-objdump not found under ROCM_PATH={rocm!r} "
        f"(checked lib/llvm/bin and llvm/bin)"
    )


LLVM = _find_llvm_bin()
OBJDUMP = os.path.join(LLVM, "llvm-objdump")
OBJCOPY = os.path.join(LLVM, "llvm-objcopy")


def log(m):
    sys.stderr.write(m + "\n")


def offload_objects(path):
    out = subprocess.run([OBJDUMP, "--offloading", path], capture_output=True, text=True)
    r = []
    for line in out.stdout.splitlines():
        if "Extracting offload bundle" in line:
            tok = line.split(":", 1)[1].strip()
            if tok and os.path.exists(tok):
                r.append(tok)
    return r


def find_gg(path):
    objs = offload_objects(path)
    for arch in ("gfx1100", "gfx1101", "gfx1102"):
        c = [o for o in objs if arch in o]
        if c:
            return c[-1]
    return path


def dump_note(path):
    fd, tmp = tempfile.mkstemp(suffix=".note")
    os.close(fd)
    try:
        subprocess.run([OBJCOPY, "--dump-section=.note=" + tmp, path],
                       capture_output=True, check=True)
        with open(tmp, "rb") as f:
            return f.read()
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def elf_notes(blob):
    off, n = 0, len(blob)
    while off + 12 <= n:
        namesz, descsz, ntype = struct.unpack_from("<III", blob, off)   # ELF note header: LE
        off += 12
        name = blob[off:off + namesz].rstrip(b"\0").decode("ascii", "replace")
        off += (namesz + 3) & ~3
        desc = blob[off:off + descsz]
        off += (descsz + 3) & ~3
        yield name, desc, ntype


class MP(object):
    """MessagePack decoder - ALL multi-byte values are big-endian."""

    def __init__(self, b):
        self.b = b
        self.i = 0

    def take(self, n):
        s = self.b[self.i:self.i + n]
        if len(s) != n:
            raise ValueError("truncated msgpack at %d" % self.i)
        self.i += n
        return s

    def u(self, n):
        return int.from_bytes(self.take(n), "big")

    def val(self):
        c = self.u(1)
        if c <= 0x7f:
            return c
        if c >= 0xe0:
            return c - 256
        if 0x80 <= c <= 0x8f:
            return {self.val(): self.val() for _ in range(c & 0x0f)}
        if 0x90 <= c <= 0x9f:
            return [self.val() for _ in range(c & 0x0f)]
        if 0xa0 <= c <= 0xbf:
            return self.take(c & 0x1f).decode("latin-1")
        if c == 0xc0:
            return None
        if c == 0xc2:
            return False
        if c == 0xc3:
            return True
        if c == 0xc4:
            return self.take(self.u(1))
        if c == 0xc5:
            return self.take(self.u(2))
        if c == 0xc6:
            return self.take(self.u(4))
        if c == 0xca:
            return struct.unpack(">f", self.take(4))[0]
        if c == 0xcb:
            return struct.unpack(">d", self.take(8))[0]
        if c == 0xcc:
            return self.u(1)
        if c == 0xcd:
            return self.u(2)
        if c == 0xce:
            return self.u(4)
        if c == 0xcf:
            return self.u(8)
        if c == 0xd0:
            return int.from_bytes(self.take(1), "big", signed=True)
        if c == 0xd1:
            return int.from_bytes(self.take(2), "big", signed=True)
        if c == 0xd2:
            return int.from_bytes(self.take(4), "big", signed=True)
        if c == 0xd3:
            return int.from_bytes(self.take(8), "big", signed=True)
        if c == 0xd9:
            return self.take(self.u(1)).decode("latin-1")
        if c == 0xda:
            return self.take(self.u(2)).decode("latin-1")
        if c == 0xdb:
            return self.take(self.u(4)).decode("latin-1")
        if c == 0xdc:
            return [self.val() for _ in range(self.u(2))]
        if c == 0xdd:
            return [self.val() for _ in range(self.u(4))]
        if c == 0xde:
            return {self.val(): self.val() for _ in range(self.u(2))}
        if c == 0xdf:
            return {self.val(): self.val() for _ in range(self.u(4))}
        raise ValueError("msgpack tag 0x%02x at %d" % (c, self.i - 1))


FIELDS = [(".vgpr_count", "vgpr"), (".sgpr_count", "sgpr"),
          (".group_segment_fixed_size", "lds"), (".vgpr_spill_count", "spill"),
          (".private_segment_fixed_size", "priv"),
          (".max_flat_workgroup_size", "maxwg"), (".agpr_count", "agpr")]


def main(argv):
    a = argv[1:]
    if not a:
        log(__doc__)
        return 2
    obj = a[1] if a[0] == "--object" else find_gg(a[0])
    a = a[2:] if a[0] == "--object" else a[1:]
    log("object: " + obj)
    try:
        blob = dump_note(obj)
    except subprocess.CalledProcessError:
        log("no .note in " + obj)
        return 1
    doc = None
    for owner, desc, _t in elf_notes(blob):
        if owner.strip() != "AMDGPU":
            continue
        try:
            cand = MP(desc).val()
        except Exception as e:
            log("msgpack decode failed: %s" % e)
            continue
        if isinstance(cand, dict) and "amdhsa.kernels" in cand:
            doc = cand
            break
    if doc is None:
        log("no amdhsa.kernels map in the AMDGPU note")
        return 1
    seen, rows = set(), []
    for k in doc["amdhsa.kernels"]:
        if not isinstance(k, dict):
            continue
        n = k.get(".name")
        if not n:
            continue
        base = n[:-3] if n.endswith(".kd") else n
        if base in seen:
            continue
        if a and not any(s in base for s in a):
            continue
        seen.add(base)
        rows.append([base] + [(k.get(key) if k.get(key) is not None else 0) for key, _ in FIELDS])
    if not rows:
        log("no kernel matched")
        return 1
    print("%-62s %5s %5s %7s %6s %6s %6s %5s" %
          ("kernel", "vgpr", "sgpr", "lds", "spill", "priv", "maxwg", "agpr"))
    for r in rows:
        print("%-62s %5d %5d %7d %6d %6d %6d %5d" % tuple(r))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))