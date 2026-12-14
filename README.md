<p align="center">
  <a href="https://github.com/ocx-lab/OpenComplex2">
    <img src="img/logo.png" alt="OpenComplex" width="48%" align="middle">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://flagos.io/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="img/flagos-dark.svg">
      <img src="img/flagos-light.svg" alt="FlagOS" width="24%" align="middle">
    </picture>
  </a>
</p>

# OpenComplex2 on FlagOS

Run OpenComplex2 inference on **Ascend 910C** with Torch-FL, FlagGems,
FlagCX and AscendC kernels. The FlagOS implementation runs without installing
torch-npu and keeps the upstream Python API and CLI.

[Install on 910C](docs/flagos.md) · [Run SP2 inference](docs/flagos.md#predict) · [Reproduce the benchmark](docs/benchmark.md#reproduce)

## SP2 inference performance

Torch-FL with FlagGems completed all 115 predictions in **60.14 minutes**.
Combined throughput was **54.26% higher than the original H100 CUDA eager
path** and **8.23% higher than the FlagOS team's optimized torch-npu
implementation** on 910C.

Throughput is measured in **predictions per hour per eight-card node** after
warmup. We timed each workload once and added the two wall times for the
combined result. The last two columns show the change with Torch-FL.

| Workload | H100 CUDA eager | 910C torch-npu | 910C Torch-FL | vs H100 | vs torch-npu |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short100 | 254.97 | 217.50 | **252.82** | -0.84% | +16.24% |
| Medium15 | 13.00 | 24.00 | **24.72** | +90.17% | +3.00% |
| Combined | 74.38 | 106.02 | **114.74** | +54.26% | +8.23% |

H100 led by a small margin on Short100. The combined gain came from
Medium15, where Torch-FL delivered **1.90×** the H100 throughput. H100 used
two SP2 groups and assigned whole targets. Both 910C runs used four SP2
groups across 16 dies and split Medium15 samples across groups. These
figures include scheduling effects. H100 had lower mean latency per prediction
on both workloads.

All **115 raw PDB files** matched the optimized torch-npu run byte for byte.
See the [timings, accuracy scores and benchmark conditions](docs/benchmark.md)
for all three implementations. Run `python tools/benchmark/throughput.py`
to rebuild the table from the archived measurements.

## About OpenComplex2

OpenComplex2 ([OC2](https://www.biorxiv.org/content/10.1101/2025.05.01.651643v2)) is a generative foundation model that bridges static structure prediction and dynamic ensemble modeling of biomolecular systems. Unlike traditional structure prediction methods that focus solely on a single conformation, OC2 can efficiently sample thermodynamically relevant conformational ensembles, providing insights into molecular function that static structures alone cannot capture.

![overview](img/oc2_overview.png)

## Key Features
📊 Equilibrium Ensemble Sampling
* NMR-Validated Distributions: Accurately reproduces experimentally determined conformational ensembles
* MD-Comparable Sampling: Achieves sampling quality comparable to millisecond-scale molecular dynamics simulations at a fraction of the computational cost

🧬 High-Accuracy Structure Prediction
* State-of-the-Art Accuracy: Competitive with specialized structure prediction tools on standard benchmarks
* Ultra-Large Assemblies: Efficiently models assemblies exceeding 15,000 residues through symmetry-aware optimizations
* Precise Small Molecule Modeling: Accurate stereochemical modeling of ligands and identification of multiple binding modes

## Run a prediction

You need a local copy of `oc2_params.pt`. The checkpoint is distributed separately.
This development version has no public download link yet. The package never downloads
weights or submits sequences to a service. You can opt in to local MSA search.

### Ascend 910C

After [building the kernels and installing the package](docs/flagos.md#install-on-the-compute-node),
run one SP2 group from the repository root with four visible devices.

```bash
source /usr/local/Ascend/cann/set_env.sh
source tools/ascend/activate.sh
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 torchrun --master-addr=127.0.0.1 --nproc-per-node=4 \
    -m opencomplex2 --device flagos --sp-size 2 --ckpt oc2_params.pt \
    --protein ACDEFGHIK:examples/protein.a3m --out-dir outputs/sp2
```

For Python, pass `device="flagos", sp_size=2` to `oc2.load_model` on each
rank. The [SP2 example](docs/flagos.md#predict) shows how to save the output
on rank zero. The [batch runner](tools/benchmark/run.py) runs four groups
concurrently on a full node.

### Install for CPU or CUDA

Create a virtual environment with Python 3.10 or newer from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
```

Install PyTorch 2.10 or newer for your device in this environment. Use a CUDA
build for GPU inference. CPU inference works for small examples and can be slow.
Then install OC2 and check the command-line entry point.

```sh
python -m pip install .
oc2 --help
```

For ligands, install with `python -m pip install '.[ligands]'` to include RDKit.
Place the checkpoint in the working directory for the examples below. To verify your
copy, run `shasum -a 256 oc2_params.pt` or `sha256sum oc2_params.pt`. The expected
SHA-256 is `6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3`.
Verification is manual. Loading checks all model keys and shapes.

### Python

Run [examples/predict.py](examples/predict.py) from the repository root, or paste
the following into Python. The [small synthetic alignment](examples/protein.a3m)
exercises A3M parsing. Its rows are illustrative.

```python
import opencomplex2 as oc2

model = oc2.load_model("oc2_params.pt")
protein = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
result = model.predict(protein)
result.save_mmcif("prediction.cif")
print(result.summary())
```

The default device is CUDA. The first call may take longer while PyTorch compiles
attention. On CPU, use `oc2.load_model("oc2_params.pt", device="cpu", compile=False)`.

The example prints a summary and writes 70 atoms to `prediction.cif` in mmCIF
format. To replace an existing file, pass `overwrite=True` to `save_mmcif`.
For the same text in memory, read `result.mmcif`.

### Command line

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK:examples/protein.a3m
```

On CPU append `--device cpu --no-compile`. The CLI prints a summary and writes
one mmCIF file per sample, starting with `outputs/sample_0000.cif`. Repeating
the command replaces the same file. Use `--out-dir` and `--prefix` to separate runs.

### Search for missing alignments

Install the optional tools with `python -m pip install '.[msa]'`. Supply a local
FASTA database and a writable cache directory. For this small example, use
`msa_db/uniref90_hits.fasta` as the database. A short query may yield no hits.

```python
import opencomplex2 as oc2

target = oc2.Protein("ACDEFGHIK")
search = oc2.MSASearch(msa_path="msa_db", cache_dir="msa_cache")
completed = search.complete(target)
print(completed.a3m)
model = oc2.load_model("oc2_params.pt")
result = model.predict(completed)
```

These commands run the same request with local search enabled and then with
only the cached A3M. The second command needs no search tools or database.

```sh
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK --msa-enabled --msa-path msa_db \
    --msa-cache-dir msa_cache --out-dir searched
oc2 --ckpt oc2_params.pt --protein ACDEFGHIK --msa-cache-dir msa_cache --out-dir offline
```

Supplied alignments take priority. Missing per-chain alignments use the cache
before running HMMER. See [local search](docs/inference.md#local-msa-search)
for database names, cache reuse, RNA and optional species pairing.

### Sample an ensemble and recompute one structure

Reuse the loaded model. The iterator computes one structure each time it advances.

```python
for frame in model.sample(protein, num_samples=4, seed=7, spread="idp"):
    print(frame.sample_index, frame.spread, frame.metrics.ca_rg)

third = model.predict(protein, seed=7, sample_index=2, spread="idp")
```

Keep the original seed and zero-based index to recompute a sample directly.
No earlier samples or log files are required. Keep the inputs, alignment rows,
weights, settings and execution environment fixed, including the parallel grid.
Bitwise equality is not guaranteed.

`result.coordinates` contains unrounded coordinates in Å, in the same order as
`result.atoms` and the mmCIF `_atom_site` rows. The file rounds coordinates to
three decimal places. The metrics describe reconstruction. The B-factor field
`_atom_site.B_iso_or_equiv` is fixed at 1.00 and carries no confidence estimate.

See the [inference guide](docs/inference.md) for complexes, A3Ms, sampling controls,
diagnostics and parallel runs. [Contributor checks](CONTRIBUTING.md) run offline
without the checkpoint.

## Citation
If you find our open-sourced code & models helpful to your research, please also consider star🌟 and cite📑 this repo. Thank you for your support!

```
@article{opencomplex2025towards,
  title={Towards Unraveling Biomolecular Conformational Landscapes with a Generative Foundation Model},
  author={OpenComplex Team},
  journal={bioRxiv},
  pages={2025--05},
  year={2025},
  publisher={Cold Spring Harbor Laboratory}
}
```

## Contact Information
For help or issues using the repos, please submit a GitHub issue.

For other communications, please contact Qiwei Ye (qwye@baai.ac.cn).
