# SPDX-License-Identifier: Apache-2.0
"""Compare what two kernels produced from the same inputs (`bench_layer.py --save-out`).

    python diff_outputs.py base.pt new.pt [--tol 1e-3] [--json out.json]

The before/after check for a kernel change: run the old and the new kernel on the same
seeded inputs and compare every output and every cache the kernel writes, element by
element. Unlike the CPU reference (`test_layer.py`), this has no bf16-against-fp32
near-ties: the same kernel gives the same bits.

Verdict:
  * IDENTICAL: every tensor is bit-identical.
  * CLOSE: every float tensor is within `--tol` relative L2 of the old one and every
    integer tensor (top-k picks) is identical. Expected from a change that reorders
    arithmetic; check it against the CPU reference too.
  * DIFFERENT: anything else, or a shape/dtype change.
  * INPUTS_DIFFER: the two runs did not see the same inputs, so nothing was compared.
"""

import argparse
import json
import sys

import torch


def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    if a.shape != b.shape or a.dtype != b.dtype:
        return dict(status="shape", detail=f"{tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}")
    ab = a.contiguous().reshape(-1).view(torch.uint8)
    bb = b.contiguous().reshape(-1).view(torch.uint8)
    if torch.equal(ab, bb):
        return dict(status="identical", numel=a.numel())
    diff = int((a != b).sum()) if a.numel() else 0
    if not a.is_floating_point():
        return dict(status="int_diff", numel=a.numel(), n_diff=diff)
    af, bf = a.float(), b.float()
    err = (bf - af)
    nan = bool(torch.isnan(bf).any() or torch.isnan(af).any())
    rel = float(err.norm()) / max(float(af.norm()), 1e-30)
    return dict(status="float_diff", numel=a.numel(), n_diff=diff, max_abs=float(err.abs().max()),
                rel_l2=rel, nan=nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=1e-3, help="relative L2 a float tensor may move for CLOSE")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    A = torch.load(args.base, weights_only=False)
    B = torch.load(args.new, weights_only=False)
    rep = dict(base=args.base, new=args.new, tol=args.tol, base_module=A["kernel_module"],
               new_module=B["kernel_module"], tensors={})
    if A["inputs_sha256"] != B["inputs_sha256"]:
        rep["verdict"] = "INPUTS_DIFFER"
    else:
        pairs = [(f"output[{i}]", a, b) for i, (a, b) in enumerate(zip(A["outputs"], B["outputs"]))]
        pairs += [(f"cache[{n}]", A["caches"][n], B["caches"].get(n)) for n in A["caches"]]
        if len(A["outputs"]) != len(B["outputs"]) or set(A["caches"]) != set(B["caches"]):
            rep["tensors"]["layout"] = dict(status="shape", detail=f"{len(A['outputs'])} outputs / "
                                            f"{sorted(A['caches'])} vs {len(B['outputs'])} / {sorted(B['caches'])}")
        for name, a, b in pairs:
            if b is not None:
                rep["tensors"][name] = compare(a, b)
        st = [t["status"] for t in rep["tensors"].values()]
        if all(s == "identical" for s in st):
            rep["verdict"] = "IDENTICAL"
        elif all(s == "identical" or (s == "float_diff" and t["rel_l2"] <= args.tol and not t["nan"])
                 for s, t in zip(st, rep["tensors"].values())):
            rep["verdict"] = "CLOSE"
        else:
            rep["verdict"] = "DIFFERENT"
    for name, t in rep["tensors"].items():
        extra = "" if t["status"] == "identical" else " " + " ".join(
            f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}" for k, v in t.items() if k != "status")
        print(f"{name:24} {t['status']}{extra}")
    print(f"VERDICT {rep['verdict']} ({rep['base_module']} -> {rep['new_module']})")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rep, fh, indent=2)
    return 0 if rep["verdict"] in ("IDENTICAL", "CLOSE") else 1


if __name__ == "__main__":
    sys.exit(main())
