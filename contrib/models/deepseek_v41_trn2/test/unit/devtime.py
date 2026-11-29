# SPDX-License-Identifier: Apache-2.0
"""On-chip time per kernel launch, from the system profile `neuron-explorer inspect` wrote.

    neuron-explorer inspect -o prof python kharness_mp.py 1 bench_layer.py \\
        --arch c2 --phase decode --T 6 --start 1100 --warmup 2 --iters 40 --rounds 1 --synced 1
    python devtime.py prof --skip 3

Converts the profile with `neuron-explorer view --output-format json` (into
<profile dir>/view.json), then takes the `nc_exec_running` events: one per physical core
per launch. A launch lasts until its slower core stops, so a launch's time is the max of
its events. The first --skip launches (compile + first run, default 1) are dropped.
Prints one JSON line prefixed `DEVTIME `: launches, median / min / max ms, and the
median `cc_running` time a launch spends in collectives. Unlike `bench_layer.py`'s wall
clock it leaves out host issue time and is steadier: the same kernel on the same core in
two processes lands within ~1%.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prof")
    ap.add_argument("--skip", type=int, default=1)
    args = ap.parse_args()
    out = os.path.join(args.prof, "view.json")
    subprocess.run(["neuron-explorer", "view", "-d", args.prof, "--output-format", "json",
                    "--output-file", out], check=True, capture_output=True)
    ev = json.load(open(out))["trace_event"]
    launches, cc = {}, {}
    for e in ev:
        key = e.get("exec_id")
        if key is None:
            continue
        if e["name"] == "nc_exec_running":
            launches.setdefault(key, []).append((e["nc_start_timestamp_ns"], e["duration"]))
        elif e["name"] == "cc_running":
            cc[key] = cc.get(key, 0) + e["duration"]
    order = sorted(launches, key=lambda k: min(s for s, _ in launches[k]))[args.skip:]
    if not order:
        print("DEVTIME " + json.dumps(dict(launches=0)))
        return 1
    per = [max(d for _, d in launches[k]) / 1e6 for k in order]
    ccs = [cc.get(k, 0) / 1e6 for k in order]
    print("DEVTIME " + json.dumps(dict(
        launches=len(per), device_ms_median=round(statistics.median(per), 4),
        device_ms_min=round(min(per), 4), device_ms_max=round(max(per), 4),
        cc_ms_median=round(statistics.median(ccs), 4),
        events_without_exec_id=sum(1 for e in ev if e["name"] == "nc_exec_running" and e.get("exec_id") is None))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
