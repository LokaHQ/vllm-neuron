# Plan: validating the kernel changes on one trn2.48xlarge in a 24-hour block

*Written 2026-11-30, before the run. It checks the kernel changes in
[`KERNEL_REPORT.md`](KERNEL_REPORT.md), measured so far on one core with random weights, against
the real checkpoint at TP=64. Steps marked "not yet run on a trn2.48xlarge" were only dry-run on a
trn2.3xlarge, or not at all. Results will go into the README's results section and the PRs, not
into this file.*

## The instance

| Item | Fact |
|---|---|
| Instance | trn2.48xlarge: 16 Trainium2 devices, 64 logical cores at LNC=2, 192 vCPU, 2 TiB RAM, 4 × 1900 GB NVMe instance store |
| Capacity | A 24-hour Capacity Block, 11:30 UTC to 11:30 UTC. On an earlier trn2.3xlarge block the instance was terminated about 24 minutes before the block's end, so every result must be copied off the instance store at least 30 minutes before it |
| Image | *Deep Learning AMI Neuron PyTorch Inference vLLM 0.29.0.1.2.0 (Ubuntu 24.04) SDK 2.33.1*. The README's accuracy test passed on its vLLM 0.29.0.1.2.0 venv; that the AMI carries that exact venv is checked on boot |
| Runtime | First choice: the container `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.29.0.1.2.0-neuronx-py314-sdk2.33.1-ubuntu26.04`, which every single-core measurement used. Fallback: the AMI's venv, if the accuracy test fails in a way the environment could explain |
| Checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash` at revision `314113f8a7dadb388215396ba5fbee2c610a04d6`: public, not gated, 475.3 GiB in 48 shards. It must sit on the instance-store NVMe; gp3 reads at 33-58 MB/s (README), hours for 64 ranks |
| Host | `vm.overcommit_memory` stays 0 (README) |

## Setup, about 30 minutes

Not yet run on a trn2.48xlarge. A dry run on a trn2.3xlarge, where the disks were already mounted
and the container and checkout already existed, exercised the checks of steps 1-4 but not the RAID,
the container start or the clone, and skipped the checkpoint.

1. **Instance store:** RAID 0 over the NVMe instance-store disks, ext4, mounted with `noatime` at
   `/mnt/nvme` (checkout, checkpoint, compile cache, results).
2. **Host checks:** `vm.overcommit_memory` is 0; `neuron-ls` shows 16 devices and 64 logical cores;
   note the driver, runtime, collectives and tools versions.
3. **Runtime:** the container with every `/dev/neuron*` device, `--cap-add IPC_LOCK
   --ulimit memlock=-1 --network host --ipc host --shm-size 64g` and `/mnt/nvme` mounted. Install
   `pytest-timeout` (the container lacks it; the accuracy test uses `--timeout`).
4. **Code:** clone `LokaHQ/vllm-neuron` and fetch the branches below. Each run uses its own clean
   checkout, with the plugin-core patch applied there
   (`plugin-core/apply_plugin_core.sh --check`, apply, `--check` again).
5. **Checkpoint:** inside the runtime, without upgrading its `huggingface_hub`:
   `HF_XET_HIGH_PERFORMANCE=1 hf download deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8a7dadb388215396ba5fbee2c610a04d6 --local-dir /mnt/nvme/hf`.
   A 101.5 GB shard downloaded at 661 MB/s on a trn2.3xlarge in another region, so the whole
   checkpoint should take about 13 minutes (inferred). Check for 48 shards and ~475 GiB.
6. **Compile cache:** every run sets `NEURON_COMPILE_CACHE_URL=/mnt/nvme/neuron_cache`, so later
   runs reuse what earlier ones compiled.

## Runs, in order

Branches: `feat/deepseek_v41_flash` (the base), `petar/dsf-monday` (the bit-identical kernel
changes, with the report) and `petar/attn-blocks` (blocked prefill attention, not bit-identical).
Times are estimates.

| # | Branch | Run | What it settles | Time |
|---|---|---|---|---|
| 1 | `petar/dsf-monday` | Accuracy test: `DEEPSEEK_V41_CHECKPOINT=/mnt/nvme/hf python -m pytest test/integration/test_model.py -v -s --timeout=14400` | The changes serve correct output with real weights. Nothing after counts unless this passes | ~15 min cold (README: 810 s) |
| 2 | `petar/dsf-monday` | `DEEPSEEK_V41_MAX_NUM_SEQS=10 run_bench.py --input-lens 1024 --batch-sizes 1,10 --no-prose-probe` | 1k TTFT, TPOT and throughput at bs1 and bs10 | 40-60 min |
| 3 | `feat/deepseek_v41_flash` | Run 2's benchmark | The like-for-like comparison for run 2 | 40-60 min |
| 4 | `petar/dsf-monday` | Profiles: 1k decode at bs1 and at bs10, one 1k prefill | How a TP=64 step splits into layer kernels, collectives, drafter and host time | ~30 min each |
| 5 | `petar/attn-blocks` | Run 1's accuracy test, then run 2's benchmark | Blocked prefill attention is adopted only if its accuracy test passes | 1-1.5 h |
| 6 | the better of 2 and 5 | `DEEPSEEK_V41_MAX_NUM_SEQS=21 run_bench.py --input-lens 1024 --batch-sizes 4,16,21` | Throughput past bs10 | ~1 h |
| 7 | that stack, then `feat/deepseek_v41_flash` | The README matrix: `run_bench.py --input-lens 512,1024,8192` with no `--batch-sizes` | Full before/after tables for the README | hours each |
| 8 | | Stop at the latest 30 minutes before the block ends and copy every result off the instance | Nothing lost when the instance goes | 30 min |

Paths in the commands are under `contrib/models/deepseek_v41_trn2/`; `--model /mnt/nvme/hf` and a
`--report` path go on every `run_bench.py` call.

## Decision rules

- **Accuracy first.** A branch's benchmarks count only after its accuracy test passes on the same
  instance and runtime.
- **Like for like.** Comparisons use the same harness, cells, runtime and compile settings; anything
  else is labelled.
- **No `--batch-sizes` with 8192.** `run_bench.py` runs 8192 at batches 1 and 4 only when the flag is
  left at its default; passed explicitly, it would try 8192 at batch 10, which does not fit in HBM
  (README) and costs about half an hour.
- **Batches above 10.** 21 is the most a decode step fits: the decode kernels take at most 128 rows,
  and a sequence uses 6. The KV cache is replicated on every rank, ~0.12 GiB a sequence at a
  1280-token context, so 21 sequences need ~2.5 GiB a rank (inferred). Collectives, the drafter and
  host time also grow with the batch, so the gain is measured, not assumed.

## Profiling

The serve-time profiler, with the capture limits of [`PROFILE_REPORT.md`](PROFILE_REPORT.md) §7:
- A decode window opens only once every sequence has its first token (the TTFT count in `/metrics`),
  because `max_iterations` also counts prefill steps. A prefill window is one request with one
  output token, stopped explicitly.
- At bs > 1 the capture is the system profile only: the device profiler's ~2.5 GB of rank-0 HBM
  crashed the bs10 engine. `NEURON_RT_INSPECT_SYSTEM_PROFILE=0` and
  `NEURON_RT_INSPECT_DEVICE_PROFILE=0` keep the runtime's own trace from starting at init.
- `DEEPSEEK_V41_HOST_PROF=1` and `DEEPSEEK_V41_HOST_PROF_WAIT=1` record the host side of each step,
  including how long a forward waits on the previous one's output.

## Known risks

- **Untested combination.** Nobody has served the full model in the container; the README's passing
  accuracy test used the AMI's venv. If run 1 fails in a way the environment could explain, rerun it
  in the venv before suspecting the kernels.
- **Drafter on long prefills.** `test_draft.py` shows `draft_decode` over a 2048-token chunk at start
  1024 drafting 2 of 5 ids differently from its CPU reference, on the base branch too. Serving runs
  that path for a long prompt's later chunks; the expected effect is lower acceptance after an 8k
  prefill, not wrong output.
- **Single-core numbers.** The kernel report's gains leave out collectives, rank skew and host time,
  so the step-level gains will be smaller.
