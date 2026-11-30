# DeepSeek-V4.1-Flash on Trainium2: layer-kernel changes, measured one kernel at a time

*2026-11-28. Every kernel ran on one logical core of a `trn2.3xlarge` at the shapes one rank of
the TP=64 deployment runs. Neuron SDK 2.33.1 vLLM container
`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.1-ubuntu26.04`
(image `sha256:7e44e4f610c37bd0db785154d9ce44d78deafcadd0cd3a04e3dd6ca8b6eb8a88`): Python 3.14.6,
torch 2.13.0, vllm 0.29.0, vllm-neuron 0.29.0.1.2.0, libtorch-neuronx-lite 2.13.0.1.0.4089,
neuronx-cc 2.28.7631.0, nki 0.7.0; host aws-neuronx-runtime-lib 2.35.33.0, aws-neuronx-collectives
2.35.49.0, aws-neuronx-dkms 2.31.8.0. Weights and inputs are seeded random tensors in the
checkpoint's formats. The 64-rank step (collectives, rank skew, host time), end-to-end accuracy
and serving throughput are not measured here.*

## Summary

Each change was checked against its parent commit on the same seeded inputs. All four give
**bit-identical** outputs and written caches.

| Change | Commit | Outputs | Measured |
|---|---|---|---|
| Every decode archetype served from the `c2_decode` package | `e918a74` | bit-identical | 40-layer decode step, device time: bs1 1.22×, bs4 1.10×, bs10 1.02×, bs21 1.00× |
| Indexer scores 128 // nh tokens a matmul | `d2b6aa9` | bit-identical | `c1_index` prefill 2048@6144: 2.25× |
| Indexer top-k layout from 32-byte DMA runs + a PE transpose | `ca362ab` | bit-identical | same cell, on top: 1.95× (both: 4.41×) |
| Drafter GEMMs through the tuned `c2_decode` `mk_gemm` | `8b90a90` | bit-identical | `draft_decode` B=1 1.13×, `draft_decode_batched` B=10 1.06× |

With both indexer changes, the layers that run the indexer no longer slow down as the context
grows: an 8k prompt's 40 layer kernels take **2147 ms instead of 3262 ms (1.52×)**, and a 1k
prompt's 304.5 ms instead of 359.8 ms (1.18×).

## 1. How this was measured

**Shapes.** `bench_layer.py` builds `test_layer.py`'s seeded inputs for one TP=64 rank: 8 attention
heads, 1 o-group, 4 index heads, 6 local routed experts and the rank's slice of the shared expert.
Decode cells start at position 1100 (an in1024 request's decode). Prefill cells are a 1024-token
prompt, or the four 2048-token chunks of an 8k prompt (start 0, 2048, 4096, 6144). The world is one
rank, so the kernels' all-reduces have nothing to wait for.

**Two clocks.**
- *Device time* (the per-kernel before/after numbers): 40 launches under `neuron-explorer inspect`;
  `devtime.py` takes each launch's `nc_exec_running` time (the slower of the two physical cores)
  and reports the median after the first three. The same kernel on the same core in two processes
  lands within ~1%.
- *Pipelined time* (the 40-layer prefill totals): `bench_layer.py`'s default, the median of 5 rounds
  of 100 launches with at most 4 in flight, one archetype per logical core, four at once. Host
  issue time stays under half of it, so it is the device's pace. The same kernel in 21 processes
  (alone, one per core, all four cores busy) lands within 4%: treat differences under ~5% as noise.

**Before/after check.** `bench_layer.py --save-out` (or `bench_draft.py --save-out`) on the old and the
new commit saves every output and every cache the kernel writes, with a SHA-256 of the inputs.
`diff_outputs.py` compares the two files element by element: IDENTICAL (bit for bit), CLOSE (floats
within 1e-3 relative L2, integer top-k picks identical) or DIFFERENT. As a self-test, scaling the
tuned `c2_decode` attention softmax by 1.001 came out DIFFERENT (`stream_out` relative L2 2.0e-2),
while the CPU reference passed the perturbed kernel on all 4 ranks.

**CPU reference.** `test_layer.py --tp64-shapes` on 4 ranks, reported but not a gate: at long-context
prefill cells it fails its top-k agreement threshold (bf16 against fp32 near-ties) on the unchanged
kernels too, with identical metrics.

**Compile check.** `compile64.py` compiles each kernel for the deployment's 8-rank attention groups
and 64-rank world: all 49 kernels (9 archetypes × decode bs1, bs4 and bs10 and prefill 1k and
2048@6144, plus the drafter at B = 1, 4, 10 and 21).

**40-layer totals** weight each archetype by its layer count (`bench_summary.py`): `c2` 15, `c1` 12,
`c1_index` 4, `c1_tap` 3, `c2_source` 2, and one each of `window`, `window_engram`,
`c2_source_engram` and `c1_source`.

**Calibration.** The untuned kernels (`DEEPSEEK_V41_MK_TUNED=0`) measured this way match the
[October 25 profile](PROFILE_REPORT.md)'s per-block latency minus its collective share: bs1 decode
67.53 against 67.72 ms, 1k prefill 941.8 against 897.9 ms.

### Commands

From `contrib/models/deepseek_v41_trn2/test/unit`, with the repository root on `PYTHONPATH`:

```bash
# one cell: timing and the saved outputs, then the same from a checkout of the old commit
python kharness_mp.py 1 bench_layer.py --arch c1_index --phase prefill --T 2048 --start 6144 \
    --save-out new.pt --json bench.jsonl
python diff_outputs.py old.pt new.pt

# device time
neuron-explorer inspect -o prof python kharness_mp.py 1 bench_layer.py --arch c1_index \
    --phase prefill --T 2048 --start 6144 --warmup 2 --iters 40 --rounds 1 --synced 1
python devtime.py prof --skip 3

# CPU reference and the TP=64 compile
python kharness_mp.py 4 test_layer.py --arch c1_index --phase prefill --T 2048 --start 6144 --tp64-shapes
python compile64.py --arch c1_index --phase prefill --T 2048 --start 6144

# 40-layer totals: bench_layer.py --json for each of the 9 archetypes at one cell, then
python bench_summary.py bench.jsonl
```

Decode cells: bs1 `--T 6 --spans 1 --moe tp8`, bs4 `--T 24 --spans 4 --moe tp8`, bs10
`--T 60 --spans 10`, bs21 `--T 126 --spans 21`, all with `--start 1100`. The drafter:
`bench_draft.py --B 1` or `--B 10` (with `--save-out` likewise), and
`python kharness_mp.py 4 test_draft.py --L 1024 --start 0` against its CPU reference.

## 2. Results

### 2.1 Decode: every archetype on `c2_decode` (`e918a74`)

Six archetypes were routed to the `c1_decode` package. `c2_decode` gives bit-identical outputs on
all of them and is faster now that the shared expert is split over the attention group. The two
routes were compared on one commit (`DEEPSEEK_V41_MK_TUNED=<arch>_decode=c1_decode` against
`=c2_decode`, with `--shared-split 1`), all 9 archetypes per cell, device time:

| Cell | Previous routes | All `c2_decode` | Speedup |
|---|---:|---:|---:|
| bs1, TP8EP8 MoE | 36.63 ms | 30.11 ms | 1.22× |
| bs4, TP8EP8 | 62.65 | 57.08 | 1.10× |
| bs10, EP64 | 85.37 | 83.40 | 1.02× |
| bs21, EP64 | 130.10 | 130.62 | 1.00× |

All 36 archetype × cell pairs are bit-identical. At other positions: start 600, bs1 36.49 → 30.10
(1.21×) and bs4 61.62 → 55.87 (1.10×); start 8200, bs1 38.97 → 33.84 (1.15×) and bs4 71.22 → 69.11
(1.03×), all 36 pairs bit-identical again. Per kernel at bs1 TP8EP8 the moved archetypes gain
1.22-1.42×; `c2` itself, whose route did not change, measures 1.000×.

### 2.2 Prefill indexer (`d2b6aa9`, `ca362ab`)

Before these changes, the 8 layers that run the indexer (`c1_index` ×4, `c1_source`, `c2_source` ×2,
`c2_source_engram`) grew with the context: 285 ms of an 8k prompt's first 2048-token chunk, 559 ms
of its last, while the other 32 layers stayed at ~392 ms a chunk.

- **Index scores** (`index_scores_tokens`): one token an iteration filled 4 of the 128 stationary
  columns of the matmul. Now 128 // nh tokens go at once, the head sum is one matmul against a
  block-diagonal weight matrix (the other tokens' rows add exact zeros, so every score is the same
  products summed in the same order), and the rows are stored in one DMA.
- **Top-k layout** (`index_topk_rows`): laying each token's scores out for the top-k moved one 2-byte
  score per DMA element, ~16.7M elements for a 2048-token chunk at read_len 8192. In an instruction
  trace the kernel's DMA was active 29.7 of its 34.3 ms, the hardware DGE busy 24.5 ms. Now each group
  of 8 rows loads in 32-byte runs and one PE transpose a 128-column block puts the values in the same
  positions: 16× fewer DMA elements.

Device time, one kernel:

| Cell | Before | Scores only | Both | Speedup |
|---|---:|---:|---:|---:|
| `c1_index` prefill 2048@0 | 36.71 ms | 19.61 | | 1.87× (scores) |
| `c1_index` prefill 2048@2048 | 50.82 | 24.54 | 16.56 | 3.07× |
| `c1_index` prefill 2048@4096 | 65.36 | | 17.48 | 3.74× |
| `c1_index` prefill 2048@6144 | 79.27 | 35.22 | 17.99 | 4.41× |
| `c1_source` prefill 2048@6144 | 79.69 | | 18.27 | 4.36× |
| `c1_index` prefill 1024@0 | 16.18 | | 8.76 | 1.85× |

40 layers, pipelined, the same sweep before and after:

| Prompt | Before | After | Speedup |
|---|---:|---:|---:|
| 8k, chunk by chunk | 681.7 / 766.9 / 860.8 / 952.5 ms | 530.8 / 533.8 / 539.5 / 542.5 ms | |
| 8k, whole prompt | 3261.9 ms | 2146.7 ms | 1.52× |
| 1k | 359.8 ms | 304.5 ms | 1.18× |

All 8 indexer layers gained; the other archetypes moved by under 1.5%.

### 2.3 Drafter GEMMs (`8b90a90`)

`draft_decode` and `draft_decode_batched` run their projections through `tuned/c2_decode/mk_gemm`
(one hardware-DGE DMA a weight group) instead of the untuned `mk_gemm` (one software-DGE DMA a
128-row tile). The routed experts stay on the untuned `mk_moe`.

| Kernel | Before | After | Speedup |
|---|---:|---:|---:|
| `draft_decode` B=1 | 5.18 ms | 4.60 ms | 1.13× |
| `draft_decode_batched` B=10 | 7.42 ms | 6.98 ms | 1.06× |

Both bit-identical. `test_draft_batched.py` (B=4, 4 ranks) passes. `test_draft.py` with
`draft_prefill` at L=1024 and L=2048 passes on 4 ranks, and its printed results (drafted ids and
every error metric) match the unchanged drafter's line for line.

### 2.4 Tried, no gain

- A larger index-score chunk (`IDX_CHUNK` 1024 or 2048 instead of 512): 1.003× and 1.006×.
- Prefill GEMM weights loaded through the hardware DGE: 1.00× on `c2` 1k and `c1_index` 2048@6144.
- An 8k prompt in two 4096-token chunks instead of four of 2048: 3295 against 3262 ms.

### 2.5 Known issue, not from these changes

`test_draft.py` with `draft_decode` over a 2048-token chunk at start 1024 drafts 2 of 5 ids
differently from the CPU reference (the 3rd and 4th drafted tokens), identically on all 4 ranks and
before and after these changes. Serving runs this path for a long
prompt's later prefill chunks. The expected effect is lower draft acceptance after a long prefill,
not wrong output, since the target model verifies every token. Not traced yet.

### 2.6 Where decode time goes now

An instruction trace by source line, every archetype on `c2_decode`: at bs10 and bs21 the per-token
attention body (`tuned/c2_decode/mk_common.py`, `attn_token_body`) is 38-51% of summed instruction
time. Each of a sequence's 6 rows gathers its own ~640 keys and transposes them on the PE, although
the 6 rows share nearly all of them. At bs1 it is 6%, and the GEMM weight path leads (`mk_gemm`
17.5%).

## Limits

- Random weights at the real shapes: the before/after check shows a change kept the old outputs, not
  that the model's output is right. MoE time depends on routing, which random gate weights spread
  evenly.
- One rank: collectives, rank skew and host time are left out, and they dilute every number above in
  a TP=64 step (the October 25 profile has collectives at 23-27% of a decode step).
- Not yet measured on a trn2.48xlarge: the accuracy test and `run_bench.py` on these commits ([the plan](TRN2_48XLARGE_PLAN.md)).
