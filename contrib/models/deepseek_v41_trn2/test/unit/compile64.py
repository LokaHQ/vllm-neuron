# SPDX-License-Identifier: Apache-2.0
"""Compile one layer kernel for a TP=64 rank without running it.

    python compile64.py --arch c2 --phase decode --T 6 --start 1100

Builds `bench_layer.py`'s TP=64 per-rank inputs with the collective groups of the
real deployment (8-rank attention groups, the 64-rank world) and compiles the kernel
through lite's `compile_nki` on meta tensors (`kharness.compile_only`): no device, no
other ranks. A kernel that compiles here has the shapes and collectives of rank 0
on a trn2.48xlarge. `--world 1` compiles the one-rank variant `bench_layer.py` runs.
`--draft B` compiles the drafter for B sequences instead (`bench_draft.py`'s inputs).
"""

import argparse
import inspect
import sys
import time

from kharness import compile_only
from deepseek_v41.config import DeepseekV41Config
from deepseek_v41.kernels import layer_kernel
from deepseek_v41 import mk_host
from bench_layer import build_inputs
import bench_draft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="c2", choices=sorted(layer_kernel.ARCH))
    ap.add_argument("--phase", default="decode", choices=("decode", "prefill"))
    ap.add_argument("--T", type=int, default=6)
    ap.add_argument("--spans", type=int, default=1)
    ap.add_argument("--start", type=int, default=1100)
    ap.add_argument("--hot", type=int, default=-1)
    ap.add_argument("--stage", type=int, default=9)
    ap.add_argument("--world", type=int, default=64, choices=(1, 64))
    ap.add_argument("--shared-split", type=int, choices=(0, 1), default=1)
    ap.add_argument("--moe", default="ep64", choices=("ep64", "tp8"))
    ap.add_argument("--draft", type=int, default=0, help="B > 0: the drafter for B sequences, not a layer")
    ap.add_argument("--L", type=int, default=6, help="--draft: main rows a sequence")
    args = ap.parse_args()

    if args.draft:
        args.B = args.draft
        named, kernel = bench_draft.build_inputs(args, DeepseekV41Config())
    else:
        named, _ = build_inputs(args, DeepseekV41Config())
        kernel = layer_kernel.KERNELS[(args.arch, args.phase)]
    if args.world == 64:
        named["groups_attn"] = mk_host.replica_groups(64, 8)
        named["groups_world"] = mk_host.replica_groups(64, 64)
    func = kernel.func if hasattr(kernel, "func") else kernel
    names = list(inspect.signature(func).parameters)
    t0 = time.perf_counter()
    res = compile_only(kernel, *[named[n] for n in names], grid=2)
    what = f"draft B={args.draft}" if args.draft else f"{args.arch}/{args.phase} T={args.T}"
    print(f"COMPILED {what} moe={args.moe} world={args.world} module={func.__module__} "
          f"in {time.perf_counter() - t0:.1f}s -> {type(res).__name__}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
