# Trainium2 plugin-core patch

This patch reproduces the three plugin-core files changed by the
[pinned Trainium2 source](https://github.com/OswaldHe/vllm-neuron/tree/251127d6aee10384c9e5be8c6a1461346a9c10e6).
It includes the proposer registry and the runner's opt-in `sampling_hint`
for the model's device-side greedy decode path.

## When you need this

Apply it for the SDK 2.33 benchmark baseline. Check first:

```bash
./apply_plugin_core.sh --check
```

The helper checks whether this patch applies cleanly or is already present.
Use a clean checkout or revert the Trn3 patch before applying the Trn2 patch.

## What the change is, and why it is not in `src/`

`contrib/README.md` requires a contributed model to stay inside its own folder,
and this model does: nothing under `src/` touches the plugin. The one thing it
cannot do from inside its folder is make `NeuronModelRunner` build its draft
proposer.

The runner's speculative path is wired to the proposers that ship with the
plugin — the method string is matched against `"eagle3"` and `"dflash"`, the
drafter is asserted to be one of those classes, and the draft path assumes a
*separate* draft model with its own weights and KV caches. DeepSeek-V4.1-Flash's
DSpark MTP stages are **layers of the target**: they share its weights, their KV
caches are already named by the target's `get_kv_spec`, and the draft is produced
inside the target forward. There is no draft checkpoint to load, and no hook to
register through.

So the patch adds a proposer registry — `register_proposer`, `resolve_proposer`,
`attach_speculative_config`, a small vLLM-side patch so `SpeculativeConfig`
validation accepts a method that names no draft model, and the runner
generalisation. The later sampling hint adds three host-side flags so the
model can select its greedy path without a device read. The built-in eagle3 and
dflash paths are unchanged, and a build with no registered proposer behaves
exactly as before.

## Without it

The model still **serves correctly**. `src/__init__.py` guards both imports, so a
plugin without the registry produces:

```
deepseek_v41: DSpark proposer not registered (cannot import name
  'register_proposer' from 'vllm_neuron.vllm.spec_decode'). Speculative
  decoding through the mtp.* stages is unavailable; everything else is
  unaffected.
```

and decode falls back to one token per step. Accuracy is unchanged — the
integration test passes either way — but you lose the ~49% draft acceptance at 5
draft tokens a step that the benchmark numbers in the model README were measured
with.

## Usage

```bash
cd contrib/models/deepseek_v41_trn2/plugin-core

./apply_plugin_core.sh --check     # would it apply? is it already there?
./apply_plugin_core.sh             # apply it
./apply_plugin_core.sh --revert    # undo it
```

The script runs from anywhere, resolves the repository root itself, and is safe
to run twice. It refuses to act on a half-patched tree rather than compounding
the problem.

Then confirm:

```bash
python -c "from vllm_neuron.vllm.spec_decode import register_proposer; print('ok')"
```

## Caveats

- The patch was generated against **`fe7bf43`** (`vllm-neuron` 0.29.0.1.2.0).
  If the plugin has moved, the
  script falls back to a three-way merge and tells you; if that leaves
  conflicts it stops and says so rather than leaving a broken tree.
- The helper changes `vllm_neuron/` in the current checkout. Run the model from
  the repo root with that checkout on `PYTHONPATH` so the workers import it.
- The earlier SDK 2.32 runs used the 0.24 stack. This patch targets 0.29.
