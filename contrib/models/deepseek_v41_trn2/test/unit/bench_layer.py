# SPDX-License-Identifier: Apache-2.0
"""Time one layer kernel at the per-rank shapes of TP=64, on one logical core.

    python kharness_mp.py 1 bench_layer.py --arch c2 --phase decode --T 6 --start 1100
    python kharness_mp.py 1 bench_layer.py --arch c2 --phase prefill --T 1024 --start 0

`test_layer.py` checks a kernel on N ranks, each holding 1/N of the attention heads,
so on the four logical cores of a trn2.3xlarge a rank holds twice the heads it holds
at TP=64. This script pins the TP=64 shapes instead (8 heads, 1 o_group, 4 index
heads, 6 local experts), builds the same inputs as `test_layer.py` without its CPU
reference, keeps every input on the device and times the kernel:

  * `pipelined_ms`: `--iters` launches back to back with at most `--in-flight`
    outstanding, as the model launches them (the larger of host issue time and
    device time a launch); with `--rounds N`, the median of N such rounds (each
    round in `pipelined_rounds_ms`).
  * `issue_ms`: the host time inside each of those launch calls. When it is well
    below `pipelined_ms`, the loop waits on the device and `pipelined_ms` is the
    device time; when it is close, the host sets the pace.
  * `synced_ms`: one launch and a sync, `--synced` times (host issue + device + sync).

The world is this one rank, so the kernel's all-reduces are over one rank: the
times leave out the collective waits a TP=64 step has. MoE work depends on routing
(the one value-dependent cost): `--hot E` routes every row to E of this rank's
experts (`--hot 0`: none), the default keeps `test_layer.py`'s random routing.

Prints one JSON line prefixed `BENCH `; `--json PATH` appends it to a file.
`--save-out PATH` saves what the first launch produced (every output and every cache
the kernel writes) with a digest of its inputs, for `diff_outputs.py`.
"""

import argparse
import hashlib
import json
import os
import sys
import time

if __name__ == "__main__":
    from kharness_mp import init_rank

    rank, world = init_rank()
    assert world == 1, "bench_layer.py times one rank; launch it with kharness_mp.py 1"

import torch  # noqa: E402

from kharness import _entry, to_dev  # noqa: E402
from deepseek_v41.config import DeepseekV41Config  # noqa: E402
from deepseek_v41.kernels import layer_kernel  # noqa: E402
from deepseek_v41 import mk_host, model as M  # noqa: E402
from test_layer import kb16, kmajor4, make_params  # noqa: E402

#: Per-rank shapes at TP=64: attention is 8-way (8 groups of 8 ranks), the MoE 64-way.
TP64_HEADS, TP64_OGROUPS, TP64_NLOCAL = 8, 1, 6
#: `make_params` derives the index heads from the attention world: 8 gives 32 // 8 = 4.
TP64_ATTN_WORLD = 8


def build_inputs(args, cfg):
    """`test_layer.py`'s inputs for one TP=64 rank (rank 0), without the reference."""
    dim, hc, hd = cfg.hidden_size, cfg.hc_mult, cfg.head_dim
    ratio, _src, idx_src, _engram, _tap = layer_kernel.ARCH[args.arch]
    win, block_size = cfg.sliding_window, 32
    T, B = args.T, args.spans
    L = T // B
    max_pos = max(4096, args.start + 37 * B + L + 64)
    p = make_params(cfg, 0, TP64_ATTN_WORLD, TP64_HEADS, TP64_OGROUPS, TP64_NLOCAL, max_pos)
    if args.hot >= 0:
        lo = int(p["expert_lo"])
        p["gate_b"][lo : lo + TP64_NLOCAL] = -100.0
        p["gate_b"][lo : lo + args.hot] = 100.0

    g0 = torch.Generator().manual_seed(0)
    x = (torch.randn(T, hc, dim, generator=g0) * 1.5).to(torch.bfloat16)
    pre_mix = torch.softmax(torch.randn(T, hc, generator=g0), -1)
    nblk = max(16, -(-(args.start + 37 * (B - 1) + L) // block_size))
    num_slots = max(64, B * nblk) * block_size
    cache = M.act_quant_dequant((torch.randn(num_slots, hd, generator=g0) * 0.3).to(torch.bfloat16), 32)
    spans, tables, slots = [], [], []
    for b in range(B):
        start = args.start + 37 * b
        spans.append((b * L, L, start))
        table = torch.arange(b * nblk, (b + 1) * nblk)
        tables.append(table)
        slots.append(mk_host.slots_of(table, torch.arange(start, start + L), block_size))
    slot_mapping = torch.cat(slots)
    read_len = 0
    if ratio:
        compress_len = (args.start + 37 * (B - 1) + L) // ratio
        read_len = max(128, -(-compress_len // 128) * 128)
    idx = mk_host.build_attn_indices(spans, tables, slot_mapping, block_size, win, read_len, ratio)
    idx.window_cols = win
    topk_k = torch.zeros(T, 1, dtype=torch.int32)
    ccache = M.fp4_quant_dequant((torch.randn(num_slots, hd, generator=g0) * 0.3).to(torch.bfloat16), 16, scale_e4m3=True)
    if ratio:
        topk = torch.full((T, cfg.index_topk), -1, dtype=torch.int64)
        for t in range(T):
            b = t // L
            clen = (spans[b][2] + t - b * L + 1) // ratio
            k = min(cfg.index_topk, clen)
            if k > 0:
                topk[t, :k] = torch.randperm(clen, generator=g0)[:k]
        topk_k = topk.to(torch.int32).contiguous()
    erow_width = 4096
    etable = (torch.randn(erow_width, 256, generator=torch.Generator().manual_seed(500)) * 0.5).to(torch.bfloat16)
    erow_start = torch.tensor([[0]], dtype=torch.int32)
    hash_ids = torch.randint(0, TP64_ATTN_WORLD * erow_width, (T, 24), generator=g0).to(torch.int32)
    kcache = M.fp4_quant_dequant((torch.randn(num_slots, 128, generator=g0) * 0.3).to(torch.bfloat16), 32)
    pool_kv = torch.randn(num_slots, hd, generator=g0)
    pool_score = torch.randn(num_slots, hd, generator=g0)
    if idx_src:
        topk_k = torch.zeros(T, cfg.index_topk, dtype=torch.int32)

    groups = mk_host.replica_groups(1, 1)
    named = dict(
        stream=x, pre_mix=pre_mix,
        hca_fn_t=p["hca_fn"].t().contiguous(), hca_base=p["hca_base"].reshape(1, -1),
        hca_scale=p["hca_scale"].reshape(1, 3), attn_norm_w=p["attn_norm_w"].reshape(1, -1),
        hcf_fn_t=p["hcf_fn"].t().contiguous(), hcf_base=p["hcf_base"].reshape(1, -1),
        hcf_scale=p["hcf_scale"].reshape(1, 3), ffn_norm_w=p["ffn_norm_w"].reshape(1, -1),
        wq_a=kb16(p["wq_a"], p["wq_a_s"]), q_norm_w=p["q_norm_w"].reshape(1, -1),
        wq_b=kb16(p["wq_b"], p["wq_b_s"]), wkv=kb16(p["wkv"], p["wkv_s"]),
        kv_norm_w=p["kv_norm_w"].reshape(1, -1),
        wo_a=kb16(p["wo_a"], p["wo_a_s"]), wo_b=kb16(p["wo_b"], p["wo_b_s"]),
        attn_sink=p["attn_sink"].reshape(-1, 1), freqs=p["freqs"],
        row_pos=idx.row_pos, write_slots=idx.write_slots, win_slots=idx.win_slots,
        twin=idx.twin, wv=idx.wv, window_kv_cache=cache,
        cmp_slots=idx.cmp_slots, cbase=idx.cbase, topk_in=topk_k, compress_kv_cache=ccache,
        pool_kv=pool_kv, pool_score=pool_score,
        cm_wkv=p["cm_wkv"].t().contiguous(), cm_wkv_t=p["cm_wkv"].t().float().contiguous(),
        cm_wgate_t=p["cm_wgate"].t().float().contiguous(), cm_norm_w=p["cm_norm_w"].reshape(1, -1),
        grp_pos=idx.grp_pos, grp_mslots=idx.grp_mslots, grp_wslots=idx.grp_wslots,
        ix_wk=p["ix_wk"].t().contiguous(), ix_knorm_w=p["ix_knorm_w"].reshape(1, -1),
        index_k_cache=kcache, ix_wq_b=kb16(p["ix_wq_b"], p["ix_wq_b_s"]),
        ix_wproj_t=p["ix_wproj"].t().float().contiguous(), clen=idx.clen,
        hash_ids=hash_ids, etable=etable, erow_start=erow_start,
        e_wkv=kb16(p["e_wkv"], p["e_wkv_s"]), e_qk=p["e_qk"].reshape(1, -1),
        gate_w_t=p["gate_w"].t().float().contiguous(), gate_b=p["gate_b"].reshape(1, -1),
        expert_lo=torch.tensor([[float(p["expert_lo"])]]), live=torch.tensor([[float(T)]]),
        w1=kmajor4(p["w1"]), s1=kmajor4(p["s1"]), w3=kmajor4(p["w3"]), s3=kmajor4(p["s3"]),
        w2=kmajor4(p["w2"]), s2=kmajor4(p["s2"]),
        sh_w1=kb16(p["sh_w1"], p["sh_s1"]), sh_w3=kb16(p["sh_w3"], p["sh_s3"]),
        sh_w2=kb16(p["sh_w2"], p["sh_s2"]),
        groups_attn=groups, groups_world=groups, flags=(B, win, 9, 0),
    )
    if getattr(args, "shared_split", 0):
        # A TP=64 rank reads member 0's slice of its 8-rank attention group's shared
        # expert (`mk_model._build_shared_split`), 1/6 of the whole weights.
        from deepseek_v41 import mk_model

        named.update(mk_model.shared_slices(named["sh_w1"], named["sh_w3"], named["sh_w2"], 8, 0))
    if getattr(args, "engram_tp", 0):
        # Rank 0's 1/8 slice of e_wkv `[6144, 3200]` (39.3 MB vs 314.6 MB).
        w = named["e_wkv"]
        named["e_wkv"] = w[:, : w.shape[1] // TP64_ATTN_WORLD].contiguous()
    if getattr(args, "moe", "ep64") == "tp8":
        # The TP8EP8 decode MoE a TP=64 rank runs at <= DEEPSEEK_V41_MOE_TP8_MAX_SEQS
        # sequences (`mk_tp8.build`): rank 0's 54 chunk records -- chunk 0 of each of its
        # group's 48 experts, then the 9th chunk of its own 6 -- and each chunk's expert id.
        # Every member's experts reuse this rank's 6 (timing only: the bytes and the
        # routing set the cost, not the values; at one rank the output is a partial sum).
        from deepseek_v41 import mk_tp8
        from deepseek_v41.kernels import moe_tp8

        assert args.phase == "decode", "the TP8EP8 MoE is a decode path"
        st = {k: named[k] for k in ("w1", "s1", "w3", "s3", "w2", "s2")}
        experts, _cols, _owners = moe_tp8.chunk_layout(TP64_NLOCAL, 0, list(range(moe_tp8.TP)))
        chunks = [mk_tp8._chunk(st, c % TP64_NLOCAL, 0) for c in range(moe_tp8.TP * TP64_NLOCAL)]
        chunks += [mk_tp8._chunk(st, e, moe_tp8.CHUNKS - 1) for e in range(TP64_NLOCAL)]
        named.update(mk_tp8.pack_records(chunks))
        named["expert_lo"] = torch.tensor([[float(e) for e in experts] + [-1.0]], dtype=torch.float32)
    return named, read_len


#: The kernel arguments a layer writes in place (KV, compressed, index and pool caches).
CACHES = ("window_kv_cache", "compress_kv_cache", "index_k_cache", "pool_kv", "pool_score")


def inputs_digest(names, named):
    """SHA-256 over every kernel argument in order (tensor bytes, other values' repr), so
    two `--save-out` files can only be compared when the kernel saw the same inputs."""
    h = hashlib.sha256()
    for n in names:
        v = named[n]
        h.update(n.encode())
        if isinstance(v, torch.Tensor):
            h.update(str((tuple(v.shape), v.dtype)).encode())
            h.update(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="c2", choices=sorted(layer_kernel.ARCH))
    ap.add_argument("--phase", default="decode", choices=("decode", "prefill"))
    ap.add_argument("--T", type=int, default=6)
    ap.add_argument("--spans", type=int, default=1)
    ap.add_argument("--start", type=int, default=1100, help="start_pos of the (first) span")
    ap.add_argument("--hot", type=int, default=-1, help="route every row to this many local experts (-1: random)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--synced", type=int, default=5)
    ap.add_argument("--in-flight", type=int, default=4, help="launches outstanding at most")
    ap.add_argument("--rounds", type=int, default=5,
                    help="timed rounds of --iters launches; pipelined_ms is their median "
                         "(100 x 5 kept 21 processes within 4%% on c2 decode; "
                         "single 30-launch rounds ranged 0.57-0.85 ms)")
    ap.add_argument("--shared-split", type=int, choices=(0, 1), default=None,
                    help="pass the rank's shared-expert slice (default: 1 with the tuned "
                         "kernels, which the deployment runs that way; 0 with "
                         "DEEPSEEK_V41_MK_TUNED=0, as the 2026-10-25 profile ran)")
    ap.add_argument("--engram-tp", type=int, choices=(0, 1), default=0,
                    help="shard e_wkv 8 ways (314.6 MB -> 39.3 MB, `DEEPSEEK_V41_ENGRAM_TP=1`)")
    ap.add_argument("--moe", default="ep64", choices=("ep64", "tp8"),
                    help="decode MoE layout: ep64 (6 whole experts a rank; > 4 sequences) or "
                         "tp8 (TP8EP8 chunk records, what <= 4 sequences run, `kernels/moe_tp8`)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--save-out", default=None,
                    help="save the first launch's outputs and written caches (torch.save) "
                         "for diff_outputs.py")
    args = ap.parse_args()
    assert -1 <= args.hot <= TP64_NLOCAL
    if args.shared_split is None:
        args.shared_split = int(os.environ.get("DEEPSEEK_V41_MK_TUNED", "1") != "0")

    import inspect

    cfg = DeepseekV41Config()
    named, read_len = build_inputs(args, cfg)
    kernel = layer_kernel.KERNELS[(args.arch, args.phase)]
    func = kernel.func if hasattr(kernel, "func") else kernel
    names = list(inspect.signature(func).parameters)
    inputs_sha256 = inputs_digest(names, named)
    dev = [to_dev(named[n]) if isinstance(named[n], torch.Tensor) else named[n] for n in names]
    entry = _entry(kernel, 2)

    t0 = time.perf_counter()
    out = entry(*dev)
    first = out[0].cpu()
    compile_s = time.perf_counter() - t0
    assert not torch.isnan(first.float()).any(), "kernel output has NaNs"
    if args.save_out:
        # what the first launch produced, for `diff_outputs.py`: every output and every
        # cache the kernel writes in place
        outs = out if isinstance(out, (tuple, list)) else (out,)
        torch.save(dict(
            inputs_sha256=inputs_sha256, arch=args.arch, phase=args.phase,
            kernel_module=func.__module__,
            outputs=[o.cpu() for o in outs],
            caches={n: dev[names.index(n)].cpu() for n in CACHES if n in names},
        ), args.save_out)

    rec = dict(
        arch=args.arch, phase=args.phase, T=args.T, spans=args.spans, start=args.start,
        hot=args.hot, shared_split=args.shared_split, moe=args.moe, read_len=read_len,
        kernel_module=func.__module__,
        mk_tuned=os.environ.get("DEEPSEEK_V41_MK_TUNED", "1"),
        heads=TP64_HEADS, ogroups=TP64_OGROUPS, n_local=TP64_NLOCAL,
        iters=args.iters, rounds=args.rounds, in_flight=args.in_flight,
    )
    rec.update(time_launches(entry, dev, args))
    rec.update(compile_s=round(compile_s, 1))
    report(rec, args.json)
    return 0


def time_launches(entry, dev, args):
    """`pipelined_ms`, its rounds, `issue_ms`, `synced_ms` and `copy_ms` (see the module
    docstring) of `entry(*dev)`, with `args`' `--warmup`, `--iters`, `--rounds`, `--synced`
    and `--in-flight`. Output 1 of a launch must be small (it is read back to wait)."""
    # The runtime queues a few executions only (`Execution Queue Full` past it), so keep
    # at most `--in-flight` outstanding the way `mk_model._throttle` does: read back the
    # oldest launch's small output, which waits for it and every earlier one.
    pending, issue = [], []

    def launch():
        t = time.perf_counter()
        o = entry(*dev)
        issue.append(time.perf_counter() - t)
        pending.append(o[1])
        while len(pending) > args.in_flight:
            pending.pop(0).cpu()

    def drain():
        while pending:
            pending.pop(0).cpu()

    for _ in range(args.warmup):
        launch()
    drain()
    small = entry(*dev)[1]
    small.cpu()
    t0 = time.perf_counter()
    small.cpu()
    copy_s = time.perf_counter() - t0

    issue.clear()
    rounds = []
    for _ in range(args.rounds):
        t0 = time.perf_counter()
        for _ in range(args.iters):
            launch()
        drain()
        rounds.append((time.perf_counter() - t0) / args.iters * 1e3)
    pipelined_ms = sorted(rounds)[len(rounds) // 2]
    issue_ms = sum(issue) / len(issue) * 1e3

    synced = []
    for _ in range(args.synced):
        t0 = time.perf_counter()
        entry(*dev)[1].cpu()
        synced.append((time.perf_counter() - t0 - copy_s) * 1e3)
    return dict(
        pipelined_ms=round(pipelined_ms, 4), pipelined_rounds_ms=[round(r, 4) for r in rounds],
        issue_ms=round(issue_ms, 4),
        synced_ms=[round(s, 4) for s in synced], copy_ms=round(copy_s * 1e3, 4),
    )


def report(rec, path):
    """Print `rec` as the `BENCH ` line; append it to `path` when given."""
    line = json.dumps(rec)
    print("BENCH " + line, flush=True)
    if path:
        with open(path, "a") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    sys.exit(main())
