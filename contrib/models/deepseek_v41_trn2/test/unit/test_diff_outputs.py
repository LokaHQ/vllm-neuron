# SPDX-License-Identifier: Apache-2.0
"""`diff_outputs.py`'s verdicts on hand-made save files (CPU only, no device).

    python test_diff_outputs.py
"""

import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def save(path, outputs, caches, digest="d0"):
    torch.save(dict(inputs_sha256=digest, arch="c2", phase="decode", kernel_module="m",
                    outputs=outputs, caches=caches), path)


def verdict(a, b):
    r = subprocess.run([sys.executable, os.path.join(HERE, "diff_outputs.py"), a, b],
                       capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("VERDICT ")][0]
    return line.split()[1], r.returncode


def main():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 4, 5120, generator=g).to(torch.bfloat16)
    pick = torch.randint(0, 512, (6, 512), generator=g, dtype=torch.int32)
    cache = torch.randn(2048, 512, generator=g).to(torch.bfloat16)
    # one bf16 step (2^-7 relative, rounded) on every 200th element: rel_l2 ~5e-4
    near = x.clone().reshape(-1)
    near[::200] = (near[::200].float() * (1 + 2 ** -7)).to(torch.bfloat16)
    near = near.reshape(x.shape)
    cases = {
        "same": ([x.clone(), pick.clone()], {"window_kv_cache": cache.clone()}, "d0"),
        "close": ([near, pick.clone()], {"window_kv_cache": cache.clone()}, "d0"),
        "far": ([(x.float() * 1.1).to(torch.bfloat16), pick.clone()], {"window_kv_cache": cache.clone()}, "d0"),
        "pick": ([x.clone(), torch.where(pick == pick[0, 0], pick + 1, pick)], {"window_kv_cache": cache.clone()}, "d0"),
        "cache": ([x.clone(), pick.clone()], {"window_kv_cache": cache * 2}, "d0"),
        "shape": ([x[:5].clone(), pick.clone()], {"window_kv_cache": cache.clone()}, "d0"),
        "inputs": ([x.clone(), pick.clone()], {"window_kv_cache": cache.clone()}, "d1"),
    }
    want = {"same": "IDENTICAL", "close": "CLOSE", "far": "DIFFERENT", "pick": "DIFFERENT",
            "cache": "DIFFERENT", "shape": "DIFFERENT", "inputs": "INPUTS_DIFFER"}
    ok = True
    with tempfile.TemporaryDirectory() as d:
        base = os.path.join(d, "base.pt")
        save(base, [x, pick], {"window_kv_cache": cache})
        for name, (outs, caches, digest) in cases.items():
            p = os.path.join(d, f"{name}.pt")
            save(p, outs, caches, digest)
            got, rc = verdict(base, p)
            good = got == want[name] and (rc == 0) == (got in ("IDENTICAL", "CLOSE"))
            ok &= good
            print(f"{name:7} {got:14} exit {rc}  {'ok' if good else 'WRONG, want ' + want[name]}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
