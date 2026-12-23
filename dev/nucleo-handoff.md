# Nucleo handoff for contributors

We are building a quick, repeatable answer to two questions for
[CUDA PR 47](https://github.com/sokrypton/colabfold-cuda/pull/47).
Can a PyTorch-free native run reproduce the original Nucleo FP32 draws
and ranking? How close are those predictions to the five models Nucleo
actually submitted for each CASP17 target?

The [evaluation kit](https://github.com/jonathan6620/nucleo/tree/colabfold-cuda-47/optimization/upstream/nucleo-parity/casp17)
has a portable scorer, a positive control and a prepared Dell run. For
agents with access to the shared machine the default takes about 20 seconds.

```bash
ssh dell-xps 'bash ~/code/colabfold-cuda-nucleo-20261223/parity/casp1/check.sh'
```

Append `--binary /absolute/path/to/cf-af3` inside the quotes to test a
candidate. Use the script's lock and memory checks. Keep weights, inputs
and predictions local. Share the code revision, binary digest, settings,
elapsed time, per-target failures and score deltas in your Git handoff.

## How to interpret a pass

- R2454 and R2452, seed 101, five draws each, post-CASP checkpoint, FP32.
  The patched build passed the ten original v1.0.4 comparisons. Use this
  to catch changes in sampling, scores or ranks. The longer
  [validation cases](https://github.com/jonathan6620/nucleo/blob/colabfold-cuda-47/optimization/upstream/nucleo-parity/VALIDATION.md)
  exercise different lengths, seeds and chain counts.
- Append `--require-submission server` to test the separate historical
  goal. **This still fails on both targets.** The original release shows
  the same gap on bare inputs. Submitted models measure reproducibility.
  Experimental accuracy requires experimental references.
- For work on the campaign gap, start with a recorded recipe and vary
  one available input, checkpoint or selection step at a time. The
  evaluation work is expanding to more public records. Keep the two
  quick cases fixed so changes stay comparable.

## Source boundaries

This fork carries the native sampler and offline converter at
[`c036ae5`](https://github.com/jonathan6620/colabfold-cuda/commit/c036ae5904f48a0ba602f37ad349c9c541ec10ea).
It still needs [C++ PR 24](https://github.com/sokrypton/colabfold-cpp/pull/24)
at `4f98b39`. The main-only submodule check fails until that dependency
is integrated. The default Dell binary also includes newer changes from
both upstream main branches. Follow the
[pinned assembly instructions](https://github.com/jonathan6620/nucleo/blob/colabfold-cuda-47/optimization/upstream/nucleo-parity/RUNBOOK.md#apply-the-tested-upstream-updates)
to reproduce that combination. For a smaller standalone contribution,
the [seed regression test](https://github.com/jonathan6620/nucleo/tree/colabfold-cuda-47/optimization/upstream/nucleo-parity/contribution)
runs on CPU without weights.
