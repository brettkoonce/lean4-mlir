#!/usr/bin/env python3
"""core_split.py N — split this process's allowed CPUs into the trainer's and the loaders'.

Prints two `taskset -c` lists on one line: the first N physical cores (every hyperthread of each)
for the verified trainer, and the rest for the shim producers. Only CPUs in the caller's affinity
mask are used, so a lane or a container quota is respected. Exits 1 when the split would leave
either side empty. Used by scripts/supervise.sh for a conf that sets CORE_SPLIT.
"""
import os, sys

def core_of(cpu):
    base = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
    try:
        return (int(open(base + "physical_package_id").read()), int(open(base + "core_id").read()))
    except OSError:
        return (0, cpu)   # no topology exposed: every CPU is its own core

def ranges(cpus):
    out, cpus = [], sorted(cpus)
    i = 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)

def split(n, allowed, core=core_of):
    by_core = {}
    for c in sorted(allowed):
        by_core.setdefault(core(c), []).append(c)
    order = sorted(by_core, key=lambda k: min(by_core[k]))   # cores in CPU-number order
    if n < 1 or n >= len(order):
        return None
    trainer = [c for k in order[:n] for c in by_core[k]]
    shim = [c for k in order[n:] for c in by_core[k]]
    return ranges(trainer), ranges(shim)

if __name__ == "__main__":
    try:
        n = int(sys.argv[1])
    except (IndexError, ValueError):
        sys.exit("usage: core_split.py <physical cores for the trainer>")
    r = split(n, os.sched_getaffinity(0))
    if r is None:
        sys.exit(f"core_split: cannot reserve {n} of {len(set(map(core_of, os.sched_getaffinity(0))))} physical cores")
    print(*r)
