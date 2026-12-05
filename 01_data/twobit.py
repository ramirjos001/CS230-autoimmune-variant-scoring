"""Minimal reader for UCSC .2bit genome files (random access to subsequences)."""
import struct

import numpy as np

_BASES = np.array(list("TCAG"))


class TwoBit:
    def __init__(self, path):
        self.f = open(path, "rb")
        sig, version, n, _ = struct.unpack("<IIII", self.f.read(16))
        assert sig == 0x1A412743 and version == 0, "unsupported 2bit file"
        self.offsets = {}
        for _ in range(n):
            ln = self.f.read(1)[0]
            name = self.f.read(ln).decode()
            self.offsets[name] = struct.unpack("<I", self.f.read(4))[0]
        self.cache = {}

    def _header(self, chrom):
        if chrom not in self.cache:
            self.f.seek(self.offsets[chrom])
            size, nn = struct.unpack("<II", self.f.read(8))
            n_starts = np.frombuffer(self.f.read(4 * nn), dtype="<u4")
            n_sizes = np.frombuffer(self.f.read(4 * nn), dtype="<u4")
            nm = struct.unpack("<I", self.f.read(4))[0]
            self.f.seek(8 * nm + 4, 1)                  # skip soft-mask blocks + reserved
            self.cache[chrom] = (size, n_starts, n_sizes, self.f.tell())
        return self.cache[chrom]

    def fetch(self, chrom, start, end):
        """Uppercase sequence of chrom[start:end] (0-based, end-exclusive); N for gaps."""
        size, n_starts, n_sizes, dna = self._header(chrom)
        if start < 0 or end > size:
            return None
        b0, b1 = start // 4, (end + 3) // 4
        self.f.seek(dna + b0)
        raw = np.frombuffer(self.f.read(b1 - b0), dtype=np.uint8)
        codes = np.stack([(raw >> s) & 3 for s in (6, 4, 2, 0)], axis=1).ravel()
        seq = _BASES[codes[start - 4 * b0: end - 4 * b0]]
        for s, l in zip(n_starts, n_sizes):
            lo, hi = max(start, s), min(end, s + l)
            if lo < hi:
                seq[lo - start:hi - start] = "N"
        return "".join(seq)
