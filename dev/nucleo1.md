# Nucleo RNA precision mode on a GeForce RTX 5090

Use this path to compare diffusion kernels with the same BF16 trunk, TF32 denoiser, confidence calculation
and random streams. The standard `nucleo1` path is faster and uses different arithmetic. The comparison
below tests preservation of the opt-in path's files. Equivalence to the original Nucleo Python runner is open.

The implementation lives in [af3/src/nucleo](../af3/src/nucleo). It uses the pinned C++ featuriser,
a converted [post-CASP checkpoint](https://huggingface.co/RNA-Structure-AI-HHMI/nucleo/blob/eba79155dbc6ba2e9923ac7112e42dfaeeaf1d2b/nucleo_post_casp.pt)
and the same `cf-af3` binary. The standard build omits the extra CUDA units and dependencies. The alternative path
accepts 1–512 canonical RNA tokens. Upstream's usual C++ input restrictions still apply.

## Build

Start at the repository root on Linux x86-64 with the C++ submodule checked out, CUDA 12.9, a compatible
host compiler and Python 3.12. The checks used CUDA 12.9.86 and cuBLAS 12.9.2.
Set `CUDA_HOME` to the toolkit and `WORK` to an empty directory outside the checkout. The example uses uv to install two pinned wheels into a private directory. You can instead point the
builder at an existing unpacked copy of those wheels, including the Triton metadata. The builder runs
offline and checks the attention library, header and generated normalization kernels by SHA-256.

```bash
set -euo pipefail
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
export TRITON_PTXAS_BLACKWELL_PATH="$CUDA_HOME/bin/ptxas"
uv pip install --python python3.12 --target "$WORK/packages" --no-deps \
  triton==3.4.0 cuequivariance-ops-cu12==0.9.1
python3.12 -IBS af3/build_nucleo_backend.py "$WORK/packages" "$WORK/backend" --arch=120
NUCLEO_BF16_PATH="$WORK/backend" bash build.sh --archs=120 af3
bash af3/test_nucleo_cli.sh "$PWD/cf-af3"
```

Keep the backend directory in place. The binary links to `libcue_ops.so` there and loads two normalization
kernels by absolute path. A normal rebuild with `NUCLEO_BF16_PATH` unset removes this dependency.
Inference requires neither Python nor PyTorch.

For weights, the [pinned converter](https://github.com/jonathan6620/colabfold-cuda/blob/774815927990e5f524ffc59415bbe90e11a22b7e/af3/prepare_nucleo.py)
and [layout](https://github.com/jonathan6620/colabfold-cuda/blob/774815927990e5f524ffc59415bbe90e11a22b7e/af3/nucleo_layout.json)
can be placed together in `$WORK`. With the released checkpoint and `zstd` installed, run
`python3.12 -IBS "$WORK/prepare_nucleo.py" "$WORK/nucleo_post_casp.pt" "$WORK/weights"`.
It verifies both the input checkpoint and the uncompressed output. Leave space for the decoded weight
cache on first use.

## Make an example input

If you already have an RNA job, skip this section. With `NUCLEO` pointing to the
[public v1.0.4 checkout](https://github.com/RNA-Structure-AI-HHMI/nucleo/tree/c48a9cb3f3f8977841b53160efa7352deb462c3e/casp17),
the example below reads only the released sequence and alignment. It leaves out templates and constraints.

```bash
export JOB="$WORK/R2350.json"
python3.12 -IBS - "$NUCLEO" "$JOB" <<'PY'
import json
from pathlib import Path
import sys

name, seed = "R2350", 303
inputs = Path(sys.argv[1]) / "casp17" / name / "inputs"
record = json.loads((inputs / "bare_input.json").read_text())[0]
seq = record["sequences"][0]["rnaSequence"]["sequence"]
msa = inputs / ("msa/A.a3m" if name == "R2429" else name + "_A.a3m")
rna = dict(id="A", sequence=seq, unpairedMsa=msa.read_text())
job = dict(name=name, dialect="alphafold3", version=2, modelSeeds=[seed], sequences=[dict(rna=rna)])
with Path(sys.argv[2]).open("x") as out:
    out.write(json.dumps(job, indent=2) + "\n")
PY
```

For a three-batch case use R2429 with seed 303 and 15 samples. For R2353 use seed 202 and five samples.
Change the job filename, `name`, `seed`, `--seed` and `--samples` together.

## Compare

Set `JOB` to a self-contained AlphaFold 3 JSON job with one canonical RNA chain, a 32-bit seed, and
321–512 tokens. Keep recycles fixed. The explicit RNG block count reproduces a fixed stream partition
across cards. The sampler uses Euler updates on the Karras schedule in groups of up to five draws.
Summary scores retain extra digits in this mode to distinguish close rankings.
Omit `--f32`, `--approx`, `--fp8`, sampler overrides and loaded embeddings. Use one GPU in a standalone
or batch job. This mode does not add template, contact or server support. Use a fresh output directory each time.

```bash
set -euo pipefail
unset NVIDIA_TF32_OVERRIDE CUBLAS_WORKSPACE_CONFIG
args=(--model=nucleo1 --weights="$WORK/weights" --job="$JOB" --defaults --seed=303
      --samples=5 --steps=200 --recycles=3 --nucleo-bf16 --nucleo-rng-blocks=1024)
mkdir "$WORK/one" "$WORK/wide"
./cf-af3 "${args[@]}" --out="$WORK/one/fold.cif"
./cf-af3 "${args[@]}" --nucleo-diffusion=wide --out="$WORK/wide/fold.cif" >"$WORK/wide.log" 2>&1
grep -F 'wide token projections 3072' "$WORK/wide.log"
test -s "$WORK/one/fold.cif"
diff -qr "$WORK/one" "$WORK/wide"
# Check both summary writers on the R2350 fixture, even if both directories match.
if [[ "$JOB" == "$WORK/R2350.json" ]]; then
  for summary in "$WORK/wide"/fold{,_sample0}_summary_confidences.json; do
    grep -Eq '"ptm_rna": [0-9]+[.][0-9]{3,}' "$summary"
  done
fi
```

Omitting `--nucleo-diffusion` computes each level as needed. `--nucleo-diffusion=window`
prepares five consecutive noise levels at once, adapting [the scheduling idea in #490](https://github.com/sokrypton/colabfold-cuda/pull/490)
to five draws. Each step updates the coordinates from its predecessor. `--nucleo-diffusion=wide` also groups the
query, key, value and gate projections and combines both halves of the transition projection. The random
draw order and TF32 precision stay fixed. For timing, warm both modes, alternate their order, and compare
the diffusion and total times from the fold lines separately from process startup.

The grouped path requires a five-draw batch, 321–512 tokens, SM 12.0 with 170 SMs, cuBLAS 12.9.2,
at least five steps and 4 GiB free beyond the conditioning allocation. It also requires both environment
overrides above to be unset. An ineligible batch reports `conditioning window unavailable` and uses
the one-level path. A trailing partial window computes its remaining levels individually. A different
GEMM shape can change rounding, so expanding this range requires new comparisons.

## Checks without weights

```bash
c++ -O2 -std=c++17 -ffp-contract=off af3/test_nucleo_rng.cpp -o "$WORK/rng"
nvcc -std=c++17 -arch=sm_120 af3/test_nucleo_draw.cu af3/src/nucleo/nucleo_draw.cu -o "$WORK/draw"
nvcc -O1 -std=c++17 -arch=sm_120 --default-stream per-thread -DNUCLEO_BF16_CC=120 \
  af3/test_nucleo_wide.cu -lcublas -lcublasLt -o "$WORK/wide-check"
"$WORK/rng"
"$WORK/draw"
"$WORK/wide-check"
```

The last check compares five distinct levels at every eligible length. It requires 960 finite,
bitwise-matching token blocks and rejects an unsupported four-draw layout.
