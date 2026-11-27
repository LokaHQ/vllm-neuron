# SPDX-License-Identifier: Apache-2.0
"""Weigh `bench_layer.py` results into a 40-layer step and set them beside the
October 25 profile (`test/performance/PROFILE_REPORT.md`, commit 3442695).

    python bench_summary.py bench.jsonl

For each (kernels, phase, T, spans) group of results: the time per archetype, the
40-layer sum weighted by how many layers each archetype serves, and -- where the
profile captured that cell -- the profile's mean device latency per archetype and the
part of it outside collectives (latency x (1 - CC %)). The profile ran the shared
kernels (`DEEPSEEK_V41_MK_TUNED=0`) at TP=64, so only those rows are like-for-like
with it, and a one-rank bench has no collective waits at all.
"""

import collections
import json
import os
import re
import sys

#: Layers per archetype (`config.compress_ratios`, `kv_source_layer_ids`,
#: `index_source_layer_ids`, the engram and tap layers): 40 in all.
LAYERS = {"c2": 15, "c1": 12, "c1_index": 4, "c1_tap": 3, "c2_source": 2, "window": 1,
          "window_engram": 1, "c2_source_engram": 1, "c1_source": 1}
assert sum(LAYERS.values()) == 40

REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "performance", "PROFILE_REPORT.md")
#: (phase, T, spans) of a bench group -> the profile section whose per-block roofline
#: table is the same cell.
SECTIONS = {("prefill", 1024, 1): "### 2.1", ("decode", 6, 1): "### 2.2", ("decode", 60, 10): "### 3.2"}


def report_tables():
    """{section heading prefix: {arch: [(latency ms, cc %), ...]}} from the profile's
    'Roofline per block' tables."""
    out, sec, in_table, seen = {}, None, False, False
    for line in open(REPORT):
        if line.startswith("### "):
            sec, in_table = line[:7], False
        elif line.startswith("**Roofline per block**"):
            in_table, seen = True, False
        elif in_table and line.startswith("|"):
            seen = True
            cols = [c.strip() for c in line.strip().strip("|").split("|")]
            if re.fullmatch(r"L\d\d", cols[0]):
                out.setdefault(sec, collections.defaultdict(list))[cols[1]].append((float(cols[2]), float(cols[14])))
        elif in_table and seen and line.strip() == "":
            in_table = False
    return out


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    groups = collections.defaultdict(dict)
    for r in rows:
        key = (r["mk_tuned"], r.get("shared_split", 0), r["phase"], r["T"], r["spans"], r["start"], r["hot"])
        groups[key][r["arch"]] = r  # the last result of an archetype wins
    ref = report_tables()
    for key in sorted(groups):
        tuned, split, phase, T, spans, start, hot = key
        g = groups[key]
        sec = ref.get(SECTIONS.get((phase, T, spans)))
        print(f"\n## MK_TUNED={tuned} shared_split={split} {phase} T={T} spans={spans} start={start} hot={hot}")
        hdr = f"{'archetype':18} {'layers':>6} {'bench ms':>9} {'synced ms':>9}"
        if sec:
            hdr += f" {'profile ms':>10} {'non-CC ms':>9} {'bench/nonCC':>11}"
        print(hdr)
        tot = tot_ref = tot_ref_ncc = 0.0
        complete = True
        for arch, n in LAYERS.items():
            r = g.get(arch)
            if r is None:
                complete = False
                print(f"{arch:18} {n:6d} {'-':>9}")
                continue
            ms = r["pipelined_ms"]
            syn = sorted(r["synced_ms"])[len(r["synced_ms"]) // 2]
            tot += n * ms
            line = f"{arch:18} {n:6d} {ms:9.3f} {syn:9.3f}"
            if sec and arch in sec:
                lat = sum(l for l, _ in sec[arch]) / len(sec[arch])
                ncc = sum(l * (1 - c / 100) for l, c in sec[arch]) / len(sec[arch])
                tot_ref += n * lat
                tot_ref_ncc += n * ncc
                line += f" {lat:10.3f} {ncc:9.3f} {ms / ncc:11.2f}"
            print(line)
        label = "40-layer sum" if complete else "partial sum"
        line = f"{label:18} {'':6} {tot:9.2f} {'':9}"
        if sec and complete:
            line += f" {tot_ref:10.2f} {tot_ref_ncc:9.2f} {tot / tot_ref_ncc:11.2f}"
        print(line)


if __name__ == "__main__":
    main(sys.argv[1])
