"""Compare paired --eddy builds on Linux or macOS, including file I/O and peak RSS.

Example: python test/bench_cli.py dwi bin/sucor build/fast/sucor
Only compare builds expected to give identical results. Compression can differ.
"""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import data


def digest(path):
    h = hashlib.sha256()
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.digest()


def measure(exe, inputs, threads):
    with tempfile.TemporaryDirectory() as folder:
        cmd = [exe, *inputs, "--eddy", "--num_threads", str(threads), "--out_dir", folder]
        start = time.perf_counter()
        pid = os.posix_spawnp(exe, cmd, os.environ)
        _, status, usage = os.wait4(pid, 0)
        elapsed = time.perf_counter() - start
        if status:
            raise SystemExit(f"{exe} failed with wait status {status}")
        mib = usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
        hashes = {p.name: digest(p) for p in Path(folder).iterdir()}
        return elapsed, mib, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["quick", "dwi"])
    parser.add_argument("builds", nargs="+")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if len(set(args.builds)) != len(args.builds):
        parser.error("specify each executable only once")
    inputs = [str(f) + ".nii.gz" for f in data.files(args.dataset)]
    results = {exe: [] for exe in args.builds}
    reference = None
    for i in range(args.runs):
        order = args.builds if i % 2 == 0 else reversed(args.builds)
        for exe in order:
            elapsed, mib, hashes = measure(exe, inputs, args.threads)
            if reference is None:
                reference = hashes
            if not hashes or hashes != reference:
                diff = sorted(k for k in hashes.keys() | reference.keys() if hashes.get(k) != reference.get(k))
                raise SystemExit(f"{exe} missing or different outputs {diff}")
            results[exe].append((elapsed, mib))
            print(f"{exe}  {elapsed:.3f} s  {mib:.1f} MiB", flush=True)
    for exe, runs in results.items():
        times, peaks = zip(*runs)
        print(f"{exe}  median {statistics.median(times):.3f} s  peak {max(peaks):.1f} MiB")


if __name__ == "__main__":
    main()
