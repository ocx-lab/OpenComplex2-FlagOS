# OpenComplex2 inference on Ascend 910C

This port starts at [OpenComplex2 dev 8a02bde](https://github.com/ocx-lab/OpenComplex2/tree/8a02bded6c9d77f49813acc5f86f8ea385a02ca0).
It keeps the indexed sampling API, input preparation, local MSA search and mmCIF
export. The 910C implementation uses the forward kernels and reconstruction
algorithm from the December 14 single-file evaluation. The package includes
the AscendC sources and their [license](../src/opencomplex2/ascend/LICENSE).

## Install on the compute node

Use a clean AArch64 Python environment with the 910C driver, CANN toolkit
and compiler, CMake and a C++17 compiler. The following stack was tested.

| Component | Version or build |
| --- | --- |
| SoC | Ascend910_9382, 64 GiB per die |
| CANN | 9.0.0 |
| Python | 3.11 |
| PyTorch | 2.10.0+cpu |
| Torch-FL | 2.10.0+cann9.0.0, FlagGems and CANN, Native Host enabled |
| FlagCX | 0.14.0+cann9.torchfl.b2f4c7e, Ascend adaptor and flagos PyTorch backend |
| FlagGems and FlagTree | 5.4.0 and 0.7.0+ascend3.5 |
| NumPy, SciPy, greenlet | 2.4.2, 1.17.1, 3.5.6 |

Install CPU PyTorch and a matching FlagCX wheel for the Ascend adaptor
and the **flagos** PyTorch backend. A FlagCX source build uses
`FLAGCX_ADAPTOR=ascend` and `FLAGCX_TORCH_BACKEND=flagos`.
The tested build exposes `flagcx.api.FLAGCXLibrary`.

Use the Torch-FL Ascend wheel built with FlagGems and Native Host support.
The build selects `FLAGOS_ACCELERATOR=ascend`, `FLAGOS_BUILD_FLAGGEMS=1`,
`FLAGOS_BUILD_VENDOR=1` and `FLAGOS_BUILD_NATIVE_HOST=1`. Use the base
FlagGems wheel. Its optional device extras install a second PyTorch plugin.

The following SHA-256 checksums identify the tested wheels.

| Wheel | SHA-256 |
| --- | --- |
| Torch-FL | `ce9b718d8da943a41ba28a80607059c27154689ec8beada722ca02c6182631eb` |
| FlagCX | `00ada25e17c39f3ee1638e309f23bfd9597df410bc79404712ebd9716fd742b2` |
| FlagGems | `09cb175e29f4fdfc78b87df46c4500d5a9b451e12cd64dda9a7d669f522bf5e5` |
| FlagTree | `bf3e8d213359ea03426a503b293db576480ca564c3b673eec9d6c1a476060915` |

The Torch-FL wheel metadata pins a different FlagCX build
(`0.14.0+cann9.0.0`). For this wheel set, install the dependencies first
and use `--no-deps` for Torch-FL to preserve the FlagCX backend. With CPU
PyTorch already installed, point each variable below to its local wheel.

```bash
python -m pip install 'packaging>=26' 'greenlet>=3.2' "$FLAGTREE_WHL" "$FLAGGEMS_WHL" "$FLAGCX_WHL"
python -m pip install --no-deps "$TORCH_FL_WHL"
site_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
export LD_LIBRARY_PATH="$site_dir/flagcx/lib:$site_dir/torch_fl/lib:${LD_LIBRARY_PATH:-}"
```

`pip check` will report the FlagCX build mismatch with this combination.
The benchmark environment also had PyYAML 6.0.3 while FlagGems specifies
6.0.1. Keep the declared dependencies when installing from scratch.

Torch-FL provides in-memory compatibility names for FlagGems and the
Ascend Triton driver. All device allocations, native handles and communication
in this package use the flagos device. No separate PyTorch accelerator
plugin is needed. Install only one PyTorch device plugin in this environment.

From the OpenComplex2-FlagOS checkout, build the kernels **before** installing a non-editable
wheel. The build writes nine libraries to `src/opencomplex2/ascend/lib/`.
Rebuild after changing CANN, the SoC or kernel sources. The wheel is platform
specific when libraries are present.

```bash
source /usr/local/Ascend/cann/set_env.sh
source tools/ascend/activate.sh
python tools/ascend/build.py --soc Ascend910_9382 --jobs 8
python -m pip install .
```

For a development install, use `python -m pip install -e '.[dev]'`.
Add the `ligands` and `msa` extras for SMILES and local database searches.
Keep the two `source` commands in each new shell. The second sets the
FlagCX backend and the measured Torch-FL operator routes before PyTorch is
imported. It leaves device visibility to the caller.

```bash
python - <<'PY'
import torch
from opencomplex2.ascend import register
from torch_fl import _build_config
assert "flaggems" in _build_config.KERNELS and _build_config.NATIVE_HOSTS
register()
print(torch.accelerator.current_accelerator(check_available=True))
print(torch.distributed.get_default_backend_for_device(torch.device("flagos")))
PY
```

Both lines should report `flagos`. If your wheels use external library
directories, expose those through the loader search path as documented by
the wheel provider. The kernel launchers use Torch-FL's active ACL stream.

## Predict

[Download the BF16 checkpoint](../README.md#download-the-weights) and set
`OC2_CHECKPOINT` to the local path of `oc2_params.pt`.
The checkpoint used for evaluation has SHA-256
`6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3`.
Run the following commands from the checkout. Relative A3M paths in chain
JSON files are resolved against the process working directory.

```bash
export OC2_CHECKPOINT=/path/to/oc2_params.pt
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
torchrun --master-addr=127.0.0.1 --master-port=29501 --nproc-per-node=4 \
    -m opencomplex2 --device flagos --sp-size 2 \
    --protein ACDEFGHIK:examples/protein.a3m --seed 42 --num-samples 5 \
    --spread static --out-dir outputs/sp2
```

SP2 uses a square grid of four logical devices. An eight-card 910C node
has 16 dies and can run four independent SP2 groups at once.
Use [the batch runner](benchmark.md) for parallel groups. Give the container
enough shared memory for all worker processes. The full-node runs used
at least 64 GiB of shared memory. To run the Python API on the same four
devices, save the following as `predict_sp2.py` and launch it with
`torchrun --master-addr=127.0.0.1 --master-port=29501 --nproc-per-node=4 predict_sp2.py`.

```python
import torch.distributed as dist
import opencomplex2 as oc2

try:
    model = oc2.load_model(device="flagos", sp_size=2)
    target = oc2.Protein("ACDEFGHIK", a3m="examples/protein.a3m")
    prediction = model.predict(target, seed=42, sample_index=0, spread="static")
    if model.is_master:
        prediction.save_mmcif("prediction.cif", overwrite=True)
finally:
    if dist.is_initialized():
        dist.destroy_process_group()
```

Use the [standard Python and CLI documentation](inference.md) for inputs,
sampling and output formats. Each call isolates the random stream and restores
the caller's float32 precision setting. All ranks must advance the same
requests and use the stream that loaded the model. Only rank zero exports
structures. Close a process group your application created after the final request.

## Execution details

- The loader strictly assigns the 647 checkpoint tensors. It packs five
  BF16 projection weights per block and gathers K and V together on each
  grid axis. FlagCX runs tensor collectives directly on the Torch-FL stream.
- The 16-head, 64-channel AscendC attention kernels accept a local tile
  width up to 1024 and a full pivot length up to 4096. They guard the
  input domain and mask padding. Actual capacity also depends on alignment
  depth, symmetry, the SP grid and available HBM.
- The optimized path requires `compile=False` and `online_qkv=False`,
  both selected by default for FlagOS. Chunking still applies to other
  network stages. Missing kernels or unsupported inputs raise an error.
- Each sample embeds its MSA once and reuses the initial pair embedding
  within each noise level. Long tiles use strided device copies and omit
  the last MSA track update after its last consumer.
- A per-rank CANN Philox stream supplies FP32 diffusion noise and solver
  starts. Time embedding computes the phase in FP32 before rounding to BF16.
- The fused geometry objective and rolling WAVE scheduler batch up to two
  active candidates per reduction. The evaluations and the packed gradient
  reduction share one stream, preserving the same line-search decisions
  across ranks. The solver uses three starts per compatible point group,
  three outer steps, at most 1000 iterations per step and plateau tolerance
  `1e-6`.

## Check the installation

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python tests/verify_checkpoint.py "$OC2_CHECKPOINT" --device flagos --sp-size 2
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q
```

The first command compares the installed CLI, iterator and out-of-order
indexed predictions with real weights and a shortened smoke-test schedule.
The second runs the offline tests. Install the development extras, RDKit,
Gemmi and local search dependencies for complete test coverage. See
[the benchmark protocol](benchmark.md) for full-schedule measurements.
