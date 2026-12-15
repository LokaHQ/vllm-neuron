# SPDX-License-Identifier: Apache-2.0
"""`mk_model.kernel_version()`, the key the serving path folds into every kernel's `flags`,
follows the environment switches the kernel sources read (CPU only, no device).

    python test_kernel_key.py          # or: python -m pytest test_kernel_key.py

The NKI compile caches key a kernel on its own function source and its arguments, so a
switch a kernel module reads at import (`DEEPSEEK_V41_SPAN_ATTN`) changes the kernel
without changing either: unless the switch is in the key, a cache built at one setting
serves the other's NEFF.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.join(HERE, "..") not in sys.path:
    sys.path.insert(0, os.path.join(HERE, ".."))

from deepseek_v41 import mk_model  # noqa: E402

#: A setting of each switch, and another that builds different kernels.
SETTINGS = {
    "DEEPSEEK_V41_SPAN_ATTN": ("1", "0"),
    "DEEPSEEK_V41_MK_TUNED": ("1", "0"),
    "NEURON_LOGICAL_NC_CONFIG": ("2", "1"),
}
#: `os.environ` reads; `NAMED` takes the variable's name when it is a literal.
READS = re.compile(r"\bos\.(?:environ|getenv)\b")
NAMED = re.compile(r"""\bos\.(?:environ(?:\.get|\.setdefault)?|getenv)\s*[(\[]\s*["']([A-Za-z0-9_]+)["']""")


def keys(env):
    """`(kernel_version(), kernel_key(c2 decode))` with `env` set (None: unset), then the
    environment and both caches as they were."""
    saved = {name: os.environ.get(name) for name in env}

    def put(values):
        for name, value in values.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        mk_model.kernel_version.cache_clear()
        mk_model.kernel_key.cache_clear()

    put(env)
    try:
        kernel = mk_model.layer_kernel.KERNELS[("c2", "decode")]
        return mk_model.kernel_version(), mk_model.kernel_key(kernel)
    finally:
        put(saved)


def test_key_follows_kernel_env():
    """Each pair builds different kernels, so it must key apart; the same environment
    twice keys the same."""
    assert set(SETTINGS) == set(mk_model.KERNEL_ENV), f"KERNEL_ENV is {mk_model.KERNEL_ENV}"
    base = {name: a for name, (a, _) in SETTINGS.items()}
    assert keys(base) == keys(base), "the same environment gave two keys"
    pairs = {f"{name} {a} / {b}": (base, {**base, name: b}) for name, (a, b) in SETTINGS.items()}
    # unset is on, empty is off (`os.environ.get(..., "1") not in ("", "0")`)
    span = "DEEPSEEK_V41_SPAN_ATTN"
    pairs[f"{span} unset / empty"] = ({**base, span: None}, {**base, span: ""})
    for case, (env_a, env_b) in pairs.items():
        a, b = keys(env_a), keys(env_b)
        print(f"  {case:38} version {a[0]:10d} / {b[0]:10d}  c2 decode key {a[1]:10d} / {b[1]:10d}")
        assert a[0] != b[0] and a[1] != b[1], f"{case}: one key for two kernels"


def test_kernel_env_lists_every_switch():
    """Every environment variable a hashed kernel source reads is in `KERNEL_ENV`, and
    every read names its variable, so a new kernel switch cannot miss the key."""
    found = {}
    for path in mk_model.kernel_sources():
        with open(path) as fh:
            src = fh.read()
        names = NAMED.findall(src)
        rel = os.path.relpath(path, os.path.dirname(mk_model.__file__))
        assert len(names) == len(READS.findall(src)), f"{rel} reads the environment by a non-literal name"
        for name in names:
            found.setdefault(name, []).append(rel)
    for name, files in sorted(found.items()):
        print(f"  {name:32} {', '.join(sorted(set(files)))}")
    missing = sorted(set(found) - set(mk_model.KERNEL_ENV))
    assert not missing, f"kernel sources read {missing}, not in KERNEL_ENV"


def main():
    ok = True
    for test in (test_key_follows_kernel_env, test_kernel_env_lists_every_switch):
        print(test.__name__)
        try:
            test()
            print("  ok")
        except AssertionError as e:
            ok = False
            print(f"  WRONG: {e}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
