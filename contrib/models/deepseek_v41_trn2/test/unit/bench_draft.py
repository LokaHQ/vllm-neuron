# SPDX-License-Identifier: Apache-2.0
"""Time the DSpark drafter kernel at the per-rank shapes of TP=64, on one logical core.

    python kharness_mp.py 1 bench_draft.py --B 1     # draft_kernel.draft_decode
    python kharness_mp.py 1 bench_draft.py --B 10    # draft_batched.draft_decode_batched

Every decode step drafts after the 40 layers: one `draft_decode` launch for one sequence,
one `draft_decode_batched` launch for B > 1 (`mk_model.DRAFT_BATCHED`, the default). This
builds `test_draft_batched.py`'s inputs for one TP=64 rank instead of N small ones: 8
heads and 1 o_group (an 8-rank attention group), 2 of the drafter's 128 routed experts,
rank 0's 1/64 shard of the real vocabulary (no padded columns), and rank 0's slice of
each stage's shared expert (`mk_model._build_shared_split`, which slices the drafter's
too). No CPU reference. Timing as `bench_layer.py` (`time_launches`): the world is this
one rank, so the times leave out the collective waits of a TP=64 step.

Sequence b starts at `--start + 37 b` with `--L` main rows (the K + 1 rows a speculative
step verifies), its own block table, seed and tap. Routing is value-dependent, as in
`bench_layer.py`: `--hot E` routes every row to E of this rank's experts.

Prints one JSON line prefixed `BENCH `; `--json PATH` appends it to a file. `--save-out
PATH` saves the first launch's outputs and the three window caches it writes, with a
digest of its inputs, for `diff_outputs.py`.
"""

import argparse
import inspect
import sys
import time

if __name__ == "__main__":
    from kharness_mp import init_rank

    rank, world = init_rank()
    assert world == 1, "bench_draft.py times one rank; launch it with kharness_mp.py 1"

import torch  # noqa: E402

from kharness import _entry, to_dev  # noqa: E402
from deepseek_v41.config import DeepseekV41Config  # noqa: E402
from deepseek_v41.kernels import draft_batched, draft_kernel  # noqa: E402
from deepseek_v41 import mk_host, mk_model, model as M  # noqa: E402
from bench_layer import TP64_ATTN_WORLD, TP64_HEADS, TP64_OGROUPS, inputs_digest, report, time_launches  # noqa: E402
from packs import fp8_pack  # noqa: E402
from test_layer import kb16, kmajor4, make_params  # noqa: E402

#: The TP=64 world (the vocabulary and the drafter's routed experts are split 64 ways).
TP64_WORLD = 64
#: The window caches the drafter writes in place.
CACHES = ("cache0", "cache1", "cache2")


def build_inputs(args, cfg):
    """`test_draft_batched.py`'s inputs for one TP=64 rank (rank 0) and `args.B` sequences."""
    dim, hd = cfg.hidden_size, cfg.head_dim
    B, L = args.B, args.L
    K = int(cfg.dspark_block_size)
    n_local = cfg.dspark_n_routed_experts // TP64_WORLD
    win, block_size = cfg.sliding_window, 32
    vocab = int(cfg.vocab_size)
    part = M.vocab_shard_width(vocab, TP64_WORLD)
    mrank = cfg.dspark_markov_rank
    nblk = max(16, -(-(args.start + 37 * (B - 1) + L) // block_size))
    max_pos = max(4096, args.start + 37 * B + L + 64)

    ps = []
    for s in range(3):
        p = make_params(cfg, 100 * s, TP64_ATTN_WORLD, TP64_HEADS, TP64_OGROUPS, n_local, max_pos)
        g = torch.Generator().manual_seed(7000 + 100 * s)
        p["gate_w"] = (torch.randn(cfg.dspark_n_routed_experts, dim, generator=g) * 0.02).to(torch.bfloat16)
        p["gate_b"] = torch.randn(cfg.dspark_n_routed_experts, generator=g) * 0.1
        if args.hot >= 0:
            p["gate_b"][0:n_local] = -100.0
            p["gate_b"][0 : args.hot] = 100.0
        ps.append(p)
    g = torch.Generator().manual_seed(9000)
    rn = lambda *s, sd=1.0: (torch.randn(*s, generator=g) * sd)  # noqa: E731
    main_proj, main_proj_s = fp8_pack(rn(dim, 3 * dim, sd=0.02).to(torch.bfloat16))

    g0 = torch.Generator().manual_seed(0)
    num_slots = B * nblk * block_size
    caches = [M.act_quant_dequant((torch.randn(num_slots, hd, generator=g0) * 0.3).to(torch.bfloat16), 32)
              for _ in range(3)]
    seqs = []
    for b in range(B):
        start = args.start + 37 * b
        table = torch.arange(nblk) + b * nblk
        row_pos = torch.arange(start, start + L)
        seqs.append(dict(start=start, tap=(b * 3) % L, seed=100 + 997 * b, table=table, row_pos=row_pos,
                         write_slots=mk_host.slots_of(table, row_pos, block_size),
                         main_hidden=torch.randn(L, 3 * dim, generator=g0) * 1.5))
    i32 = lambda x: x.to(torch.int32).reshape(-1, 1).contiguous()  # noqa: E731

    groups = mk_host.replica_groups(1, 1)
    stack = lambda key: torch.stack([p[key] for p in ps]).contiguous()  # noqa: E731
    stack8 = lambda w, s_: torch.stack([kb16(p[w], p[s_]) for p in ps]).contiguous()  # noqa: E731
    stack4 = lambda key: torch.stack([kmajor4(p[key]) for p in ps]).contiguous()  # noqa: E731
    named = dict(
        main_proj=kb16(main_proj, main_proj_s), main_norm_w=(1 + 0.1 * rn(dim)).to(torch.bfloat16).reshape(1, -1),
        embed_w=rn(part, dim, sd=0.5).to(torch.bfloat16), vocab_start=torch.tensor([[0]], dtype=torch.int32),
        hca_base=stack("hca_base"), hca_scale=stack("hca_scale"), attn_norm_w=stack("attn_norm_w"),
        hcf_base=stack("hcf_base"), hcf_scale=stack("hcf_scale"), ffn_norm_w=stack("ffn_norm_w"),
        wq_a=stack8("wq_a", "wq_a_s"), q_norm_w=stack("q_norm_w"), wq_b=stack8("wq_b", "wq_b_s"),
        wkv=stack8("wkv", "wkv_s"), kv_norm_w=stack("kv_norm_w"), wo_a=stack8("wo_a", "wo_a_s"),
        wo_b=stack8("wo_b", "wo_b_s"), attn_sink=stack("attn_sink").reshape(3, TP64_HEADS, 1),
        freqs=ps[0]["freqs"], gate_b=stack("gate_b"), expert_lo=torch.tensor([[0.0]]),
        w1=stack4("w1"), s1=stack4("s1"), w3=stack4("w3"), s3=stack4("s3"), w2=stack4("w2"), s2=stack4("s2"),
        sh_w1=stack8("sh_w1", "sh_s1"), sh_w3=stack8("sh_w3", "sh_s3"), sh_w2=stack8("sh_w2", "sh_s2"),
        fnorm_w=(1 + 0.1 * rn(dim)).to(torch.bfloat16).reshape(1, -1),
        head_w=rn(part, dim, sd=0.02).to(torch.bfloat16).t().contiguous(),
        mk_embed_w=rn(part, mrank, sd=0.5).to(torch.bfloat16), mk_head_w=rn(part, mrank, sd=0.05).to(torch.bfloat16),
        conf_w=rn(1, dim + mrank, sd=0.02).to(torch.bfloat16), groups_attn=groups, groups_world=groups,
        flags=(K, win, 9, 0, int(cfg.dspark_noise_token_id), vocab, int(cfg.dspark_num_experts_per_tok),
               block_size),
        cache0=caches[0], cache1=caches[1], cache2=caches[2],
    )
    for i in range(3):
        named[f"hca_fn_t{i}"] = ps[i]["hca_fn"].t().contiguous()
        named[f"hcf_fn_t{i}"] = ps[i]["hcf_fn"].t().contiguous()
        named[f"gate_w_t{i}"] = ps[i]["gate_w"].t().float().contiguous()
    if args.shared_split:
        # rank 0's slice of each stage's shared expert, as `mk_model._build_shared_split`
        sl = [mk_model.shared_slices(named["sh_w1"][i], named["sh_w3"][i], named["sh_w2"][i], 8, 0)
              for i in range(3)]
        named.update({k: torch.stack([x[k] for x in sl]).contiguous() for k in ("sh_w1", "sh_w3", "sh_w2")})

    if B == 1:
        sq = seqs[0]
        named.update(meta=torch.tensor([[sq["seed"], sq["tap"], sq["start"]]], dtype=torch.int32),
                     main_hidden=sq["main_hidden"], row_pos=i32(sq["row_pos"]),
                     write_slots=i32(sq["write_slots"]), block_table=i32(sq["table"]),
                     live=torch.tensor([[float(K)]]))
        return named, draft_kernel.draft_decode
    ntab_p = -(-(win + K) // 128) * 128
    named.update(
        meta=torch.tensor([[sq["seed"], sq["tap"], sq["start"]] for sq in seqs], dtype=torch.int32),
        rows_c=torch.tensor([[b, i, b * ntab_p, 0] for b in range(B) for i in range(K)], dtype=torch.int32),
        main_hidden=torch.cat([sq["main_hidden"] for sq in seqs]),
        row_pos=i32(torch.cat([sq["row_pos"] for sq in seqs])),
        write_slots=i32(torch.cat([sq["write_slots"] for sq in seqs])),
        block_table=i32(torch.cat([sq["table"] for sq in seqs])), live=torch.tensor([[float(B * K)]]))
    return named, draft_batched.draft_decode_batched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1, help="sequences (1: draft_decode, >1: draft_decode_batched)")
    ap.add_argument("--L", type=int, default=6, help="main rows a sequence (K + 1)")
    ap.add_argument("--start", type=int, default=1100, help="start_pos of the first sequence")
    ap.add_argument("--hot", type=int, default=-1, help="route every row to this many local experts (-1: random)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--synced", type=int, default=5)
    ap.add_argument("--in-flight", type=int, default=4, help="launches outstanding at most")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--shared-split", type=int, choices=(0, 1), default=1,
                    help="pass rank 0's slice of each stage's shared expert, as the deployment does")
    ap.add_argument("--json", default=None)
    ap.add_argument("--save-out", default=None,
                    help="save the first launch's outputs and written caches for diff_outputs.py")
    args = ap.parse_args()
    cfg = DeepseekV41Config()
    assert args.B * int(cfg.dspark_block_size) <= 128, "the batched drafter's rows are one 128-row tile"

    named, kernel = build_inputs(args, cfg)
    func = kernel.func if hasattr(kernel, "func") else kernel
    names = list(inspect.signature(func).parameters)
    inputs_sha256 = inputs_digest(names, named)
    dev = [to_dev(named[n]) if isinstance(named[n], torch.Tensor) else named[n] for n in names]
    entry = _entry(kernel, 2)

    t0 = time.perf_counter()
    out = entry(*dev)
    ids = out[0].cpu()
    compile_s = time.perf_counter() - t0
    if args.save_out:
        torch.save(dict(
            inputs_sha256=inputs_sha256, arch="draft", phase="decode", kernel_module=func.__module__,
            outputs=[o.cpu() for o in out],
            caches={n: dev[names.index(n)].cpu() for n in CACHES},
        ), args.save_out)

    rec = dict(
        arch="draft", phase="decode", B=args.B, L=args.L, start=args.start, hot=args.hot,
        shared_split=args.shared_split, kernel=f"{func.__module__}.{func.__name__}",
        heads=TP64_HEADS, ogroups=TP64_OGROUPS, n_local=cfg.dspark_n_routed_experts // TP64_WORLD,
        vocab_part=M.vocab_shard_width(int(cfg.vocab_size), TP64_WORLD), ids=ids.reshape(-1).tolist()[:12],
        iters=args.iters, rounds=args.rounds, in_flight=args.in_flight,
    )
    rec.update(time_launches(entry, dev, args))
    rec.update(compile_s=round(compile_s, 1))
    report(rec, args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
