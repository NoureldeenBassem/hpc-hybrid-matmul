"""check_numpy.py - independent correctness check with NumPy.

Rebuilds A and B in Python from the same splitmix64 generator as
src/common.h, computes C = A @ B with NumPy (OpenBLAS / MKL, code that has
nothing to do with this project) and compares it with the rows that each
program wrote with --dump.

    python scripts/check_numpy.py results/npcheck/*.bin

A program passes if every sampled entry is within the rounding-error bound
(N + 2) * u * sum_k |a_ik * b_kj| of the NumPy result (u = 2^-53 for double).
"""
import struct
import sys

import numpy as np

SEED = 2026
NUM_SAMPLE_ROWS = 64
M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def splitmix64(x):
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def gen_matrix(which, n):
    i = np.arange(n, dtype=np.uint64)[:, None]
    j = np.arange(n, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        base = np.uint64(SEED) * np.uint64(0x100000001B3)
    key = base ^ (np.uint64(which) << np.uint64(62)) ^ (i << np.uint64(31)) ^ j
    h = splitmix64(key)
    return (h >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 * 2.0 - 1.0


def read_dump(path):
    with open(path, "rb") as f:
        n, size = struct.unpack("ii", f.read(8))
        tag = f.read(32).split(b"\0")[0].decode()
        rows = np.frombuffer(f.read(), dtype=np.float64).reshape(NUM_SAMPLE_ROWS, n)
    return n, size, tag, rows


def main(paths):
    cache = {}
    all_ok = True
    for p in paths:
        n, size, tag, rows = read_dump(p)
        if n not in cache:
            A, B = gen_matrix(0, n), gen_matrix(1, n)
            idx = [(k * (n - 1)) // (NUM_SAMPLE_ROWS - 1) for k in range(NUM_SAMPLE_ROWS)]
            ref = A[idx] @ B
            bound_sum = np.abs(A[idx]) @ np.abs(B)
            cache[n] = (ref, bound_sum)
        ref, bound_sum = cache[n]
        u = 2.0 ** -53 if size == 8 else 2.0 ** -24
        bound = (n + 2) * u * bound_sum
        err = np.abs(rows - ref)
        ok = bool(np.all(err <= bound))
        all_ok &= ok
        print(f"{tag:16s} N={n:5d}  max|C-C_numpy|={err.max():.3e}  "
              f"max err/bound={np.max(err / bound):.3e}  "
              f"rel.Frobenius={np.linalg.norm(rows - ref) / np.linalg.norm(ref):.3e}  "
              f"{'PASSED' if ok else 'FAILED'}")
    print("ALL PASSED" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
