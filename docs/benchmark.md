# 910C SP2 inference benchmark

The reference is the optimized December 14, 2026 single-file 910C evaluation.
Its inference source came from the December 13 archive and the AscendC kernels
from `open-complex-hw` at `b711ca7`. The reference used `57aca48` for
Short100 and `189638a` for the split SP2 Medium15 schedule.
The candidate uses [the packaged model](flagos.md) and the same checkpoint,
JSON, A3M, ground truth and per-target seeds. Reference outputs and timings
are read offline. No reference implementation is imported by the runner.

## Measured results

On December 15, 2026, we ran [the Torch-FL implementation](https://github.com/ocx-lab/OpenComplex2-FlagOS/commit/a5064444b291be6b4f8de5ca90706d99eb05115c)
with FlagGems enabled on Ascend 910C. Each split used one 16-die node and
four SP2 groups. The reference columns use the archived SP2 runs described
above. The last column counts byte-identical raw PDBs.

| Split | Reference s | Torch-FL s | Reference samples/h | Torch-FL samples/h | Throughput gain | Matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short100 | 1655.19 | 1423.92 | 217.50 | 252.82 | 16.24% | 100/100 |
| Medium15 | 2249.84 | 2184.32 | 24.00 | 24.72 | 3.00% | 15/15 |
| Combined | 3905.03 | 3608.24 | 106.02 | 114.74 | 8.23% | 115/115 |

Each split has one measured run. The combined row sums the two node times.
Results include all targets and samples in the evaluation. The two runs for
each split have identical checkpoint, input and ground-truth hashes, sample
indices, seeds and device assignments. All 115 raw PDBs matched before
postprocessing. Per-sample lDDT-CA, Cα RMSD and TM-score matched after scoring.

- Short100 has [paired timings, scores and SHA-256 hashes](results/short-sp2.csv)
  and [timing windows, rank counts and kernel launches](results/short-sp2.json).
- Medium15 has [paired timings, scores and SHA-256 hashes](results/medium-sp2.csv)
  and [timing windows, rank counts and kernel launches](results/medium-sp2.json).

The benchmark verified all 460 timed rank records and 104 warmup records.
The leaders of the four groups reported FlagGems native launches during
warmup. The JSON files list each kernel and the groups that executed it.

In both runs, all 16 workers used the CPU build of PyTorch with Torch-FL
and FlagCX. An external process check found no reference device plugin on
the Python import path before initialization. At exit it found no file-backed
Python modules or mapped shared libraries from that plugin. Torch-FL provided
in-memory compatibility aliases to FlagGems. The `rank_audit` section
summarizes these checks.

The [installation checks](flagos.md#check-the-installation) passed with
148 offline tests and a separate four-process SP2 check of the installed
wheel. On the short test schedule, the CLI, iterator and indexed API agreed
for both samples, including requests in reverse index order.

## Workload

| Split | Targets | Tokens | Formal predictions | SP2 warmups |
| --- | ---: | ---: | ---: | ---: |
| Short100 | 20 | 134–368 | 100 | 20 |
| Medium15 | 3 | 793–1023 | 15 | 6 |

One eight-card Ascend 910C node supplies 16 logical devices for each run.
SP2 runs four independent 2 × 2 grids simultaneously. Each group keeps one model
per rank resident throughout warmup and timed inference. All cases use five samples, static spread (code 0),
stride 500 across the 10,000-step schedule and five self-conditioning passes.
There are 21 noise levels, 105 denoiser passes and 3,360 native attention calls
per rank per prediction.

Warmup records the FlagGems kernels launched by the leader of each group in
`group_*.flaggems.json`. A group with no recorded launches fails before timing.
The audit exports the kernel names by group to `flaggems.csv`.

The evaluation runner preserves the single-file reference's continuous random
stream per target. The public API follows the upstream independent-index
contract so callers can reproduce sample 4 without computing samples 0–3.
Use the runner for comparisons with the archived predictions.

Each Short100 target stays on the SP2 group with the lowest accumulated sum
of squared token counts at assignment. For Medium15 the fourth group takes
prefixes of two targets. This schedule is fixed before timing.

| SP2 dies | Medium15 sample indices, inclusive |
| --- | --- |
| 0–3 | 1bjt 0–4 |
| 4–7 | 3czj 2–4 |
| 8–11 | 6hp8 1–4 |
| 12–15 | 3czj 0–1 and 6hp8 0 |

Suffix workers run the needed prefix during warmup, retain the Python, NumPy,
CPU, ligand and per-rank CANN stream states, and resume them after release.
All other workers reset each target's stream after its extra warmup sample.
The timed predictions cover every index exactly once.

## Reproduce

Prepare the [Torch-FL environment](flagos.md) and set `OC2` to the unpacked
evaluation directory. It must contain `oc2_params.pt`, `data/short_bench`
and `data/medium_bench`. Each split has a `manifest.csv` and per-target
directories with `input.json`, local A3Ms and `gt.npz`. Use a fresh output
directory on the compute node. Run one combination per node at a time.

```bash
set -e
source /usr/local/Ascend/cann/set_env.sh
source tools/ascend/activate.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OC2=/path/to/oc2
echo "6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3  $OC2/oc2_params.pt" | sha256sum -c -

sp=2
for split in short_bench medium_bench; do
    data="$OC2/data/$split"
    raw="runs/raw/sp$sp/$split"
    result="runs/results/sp$sp/$split"
    schedule=()
    copies=()
    if [[ "$split" == medium_bench ]]; then schedule+=(--split-samples); fi
    if [[ "$split" == short_bench ]]; then copies+=(--assembly-copies 7qr4-assembly1=2); fi
    python tools/benchmark/run.py --data "$data" --ckpt "$OC2/oc2_params.pt" \
      --sp-size "$sp" --samples 5 --out "$raw" "${schedule[@]}"
    python tools/benchmark/postprocess.py --data "$data" --pred "$raw" \
      --out "$result" "${copies[@]}"
    python tools/benchmark/metrics.py --data "$data" --pred "$result" \
      --exact --require-samples 5 --check-ascend-opt
    python tools/benchmark/audit.py --data "$data" --ckpt "$OC2/oc2_params.pt" \
      --raw "$raw" --results "$result"
done
```

The same `tools/benchmark/run.py` accepts `--targets 7uyk-assembly1 --samples 2` for a
targeted check. Use the full splits for the published throughput and audit.
To compare a completed split with its archived reference, supply the matching
raw and scored directories.

```bash
python tools/benchmark/compare.py \
  --reference "$REFERENCE_RESULTS" --reference-raw "$REFERENCE_RAW" \
  --candidate "$result" --candidate-raw "$raw" --pairs "$result/pairs.csv" --require-identical
```

## Interpretation

- Wall time starts after all groups have warmed every assigned shape and ends
  at the last synchronized raw PDB write. It includes feature preparation,
  diffusion, solving, PDB formatting, file I/O and group imbalance. It excludes
  startup, weight loading, warmup, split-result collection, scoring and offline
  postprocessing. Throughput equals 3,600 times the formal count divided by
  wall seconds. Combined throughput uses the sum of both wall times.
- `execution.csv` records per-rank intervals, candidate counts, geometric
  gradients, attention calls and packed collective counts. `stages.csv`
  separates diffusion, solver and export times. `checksums.csv` records one
  row per target for the inputs, ground truth and weights.
- The evaluator compares the raw PDB bytes before applying any connectivity
  prior. The archived scoring protocol uses exact whole-chain assignment
  and the same offline multi-copy repair for both runs. It keeps the
  approximate 7o6t conversion and the already expanded 7qr4 input.
- Compare like grids only. Noise tiles change when the grid width changes.
  In the comparison JSON, the first value of each pair is the reference and
  the second is Torch-FL. A throughput ratio above 1 means faster inference.
