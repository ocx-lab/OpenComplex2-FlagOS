# OpenComplex2 SP2 inference on H100 and Ascend 910C

## Measured results

The [README throughput table](../README.md#sp2-inference-performance) uses
one warmed run per workload and implementation. Each run used one eight-card
node. Elapsed time covers all groups from the common start signal through
the final synchronized PDB write. The total adds the two wall times.

| Implementation | SP2 groups | Short100 (s) | Medium15 (s) | Total (min) | Predictions/h |
| --- | ---: | ---: | ---: | ---: | ---: |
| H100 · original CUDA eager | 2 | 1411.96 | 4154.01 | 92.77 | 74.38 |
| H100 · CUDA `torch.compile` | 2 | 1315.39 | 2799.40 | 68.58 | 100.61 |
| 910C · FlagOS team optimized torch-npu | 4 | 1655.19 | 2249.84 | 65.08 | 106.02 |
| 910C · Torch-FL with FlagGems | 4 | 1423.92 | 2184.32 | 60.14 | 114.74 |

Torch-FL finished **8.44 minutes** ahead of compiled H100, **32.63 minutes**
ahead of eager H100 and **4.95 minutes** ahead of optimized torch-npu.
Compiled H100 finished Short100 first. For Medium15 the two H100 groups
handled 10 and 5 predictions in eager mode and 9 and 6 in compiled mode.
The four 910C groups handled 5, 3, 4 and 3. This comparison includes the
effect of scheduling as well as compilation.

### Latency and prediction quality

These are means over all timed samples, including the first prediction after
warmup. Latency measures one prediction on one SP2 group. H100 had lower
mean latency on both splits.

| Workload | Implementation | Latency (s) | lDDT-CA ↑ | Cα RMSD (Å) ↓ | TM-score ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Short100 | H100 CUDA eager | 28.16 | 0.81734 | 6.75495 | 0.75949 |
| Short100 | H100 CUDA `torch.compile` | 25.70 | 0.81645 | 6.83733 | 0.75659 |
| Short100 | 910C torch-npu | 61.22 | 0.81449 | 6.93246 | 0.74752 |
| Short100 | 910C Torch-FL | 54.07 | 0.81449 | 6.93246 | 0.74752 |
| Medium15 | H100 CUDA eager | 510.06 | 0.76157 | 17.68921 | 0.65016 |
| Medium15 | H100 CUDA `torch.compile` | 372.26 | 0.76157 | 17.63702 | 0.65111 |
| Medium15 | 910C torch-npu | 577.50 | 0.74419 | 21.33186 | 0.64680 |
| Medium15 | 910C Torch-FL | 558.85 | 0.74419 | 21.33186 | 0.64680 |

All four runs used matching checkpoint, JSON, A3M and ground-truth hashes,
target IDs, sample indices, token counts, symmetries and seeds. The 910C
runs also used identical device assignments. All 115 raw PDB files and
all three per-sample scores matched between the two 910C implementations.
CUDA and Ascend use different random number generators and solver stopping
rules. The byte-level check applies only to the two 910C runs.

### Baselines and archived measurements

- **H100 eager, December 14, 2026.** The original single-file model's CUDA path
  ran in eager mode with NCCL and `--no-compile`. The batch harness added
  timing and warmup around the original algorithm. The archived inference
  and launcher files match revision `f8a7135` of the single-file evaluation.
  The CUDA path used the PyTorch
  L-BFGS solver with ten outer steps and assigned whole targets to groups.
  See the [H100 sample records](results/h100-sp2.csv)
  and [batch windows and source hashes](results/h100-sp2.json).
- **H100 compiled, December 15, 2026.** The table uses the faster of two
  complete runs, with PyTorch 2.10.0+cu128 and CUDA 12.8 (100.61 predictions/h
  combined, compared with 100.09 on CUDA 13.1). Runner `42a1de9` compiled
  `pivotal_attention_chunk` with `fullgraph=True`. Across eight ranks,
  warmup compiled 16 graphs for Short100 and 32 for Medium15. No new graphs
  appeared during timing with `fail_on_recompile` enabled. See the
  [sample records](results/h100-compile-sp2.csv) and
  [batch windows and source hashes](results/h100-compile-sp2.json).
- **910C torch-npu, December 14, 2026.** The FlagOS team optimized the
  December 13 single-file implementation using AscendC kernels from
  `open-complex-hw` at `b711ca7`. The evaluation used torch-npu
  2.10.0.post2 with CANN 9.0.0, revision `57aca48` for Short100 and
  `189638a` for the split Medium15 schedule. This is the `reference`
  column in the paired archives.
- **910C Torch-FL, December 15, 2026.** We ran [the packaged implementation](https://github.com/ocx-lab/OpenComplex2-FlagOS/commit/a5064444b291be6b4f8de5ca90706d99eb05115c)
  with FlagGems enabled. Both 910C implementations used the optimized WAVE
  solver with up to three outer steps and a plateau tolerance of `1e-6`.

Run `python tools/benchmark/throughput.py` from the repository root to
validate the archived CSV checksums, sample assignments and timing windows
and print the README table. The script needs only the Python standard
library. It reads all baselines offline. The H100 input digest covers the
sorted, comma-separated rows of `checksums.csv`, excluding the header and
joined with a single newline between rows.

- Short100 has [paired timings, scores and SHA-256 hashes](results/short-sp2.csv)
  and [timing windows, rank counts and kernel launches](results/short-sp2.json).
- Medium15 has [paired timings, scores and SHA-256 hashes](results/medium-sp2.csv)
  and [timing windows, rank counts and kernel launches](results/medium-sp2.json).

### Torch-FL execution checks

The benchmark verified all 460 timed rank records and 104 warmup records.
The leaders of the four groups reported FlagGems native launches during
warmup. The JSON files list each kernel and the groups that executed it.

In both Torch-FL runs, all 16 workers used the CPU build of PyTorch with
Torch-FL and FlagCX. An external process check found no torch-npu package on
the Python import path before initialization. At exit it found no file-backed
Python modules or mapped shared libraries from that plugin. Torch-FL provided
in-memory compatibility aliases to FlagGems. The `rank_audit` section
summarizes these checks.

At the measured revision, the [installation checks](flagos.md#check-the-installation)
passed with 148 offline tests and a separate four-process SP2 check of the installed
wheel. On the short test schedule, the CLI, iterator and indexed API agreed
for both samples, including requests in reverse index order.

## Workload

| Split | Targets | Tokens | Timed predictions | H100 warmups (eager / compiled) | 910C warmups |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short100 | 20 | 134–368 | 100 | 20 / 20 | 20 |
| Medium15 | 3 | 793–1023 | 15 | 3 / 4 | 6 |

SP2 uses a 2 × 2 grid of four logical devices per group. One H100 node
has eight GPUs. One 910C node has 16 dies. Each group keeps one model
per rank resident throughout warmup and timed inference. All cases use five
samples, static spread (code 0),
stride 500 across the 10,000-step schedule and five self-conditioning passes.
There are 21 noise levels, 105 denoiser passes and 3,360 native attention calls
per rank per prediction on the optimized 910C paths.

Warmup records the FlagGems kernels launched by the leader of each group in
`group_*.flaggems.json`. A group with no recorded launches fails before timing.
The audit exports the kernel names by group to `flaggems.csv`.

The evaluation runner preserves the single-file reference's continuous random
stream per target. The public API follows the upstream independent-index
contract so callers can reproduce sample 4 without computing samples 0–3.
Use the runner for comparisons with the archived predictions.

Each Short100 target stays on the SP2 group with the lowest accumulated sum
of squared token counts at assignment. For Medium15 the eager H100 groups handle
`1bjt` plus `6hp8`, and `3czj`, respectively. In the compiled run, the
second group also handles sample 0 of `1bjt`, so both groups warm up that
target. On 910C the fourth group takes
prefixes of two targets. The assignments are fixed before timing.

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
