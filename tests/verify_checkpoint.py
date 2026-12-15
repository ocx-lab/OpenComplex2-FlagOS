"""Opt-in comparison of the installed CLI, sampling iterator and indexed predictions."""

import argparse
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch.distributed as dist

import opencomplex2 as oc2

ALIGNMENT = Path(__file__).resolve().parents[1] / "examples" / "protein.a3m"
TARGET = oc2.Protein("ACDEFGHIK", a3m=ALIGNMENT)
OPTIONS = oc2.InferenceOptions(step_stride=10_000, self_cond_iters=1)


def verify(checkpoint: Path, device: str, output: Path, sp_size: int = 1) -> None:
    launch = [sys.executable]
    if sp_size > 1:
        # A container's hostname need not resolve on a single-node job.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        launch += [
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            f"--nproc-per-node={sp_size**2}",
        ]
    common = ["--device", device, "--sp-size", str(sp_size)]
    subprocess.run(
        [
            *launch,
            "-m",
            "opencomplex2",
            *common,
            "--no-compile",
            "--ckpt",
            str(checkpoint),
            "--protein",
            f"{TARGET.sequence}:{ALIGNMENT}",
            "--step-stride",
            str(OPTIONS.step_stride),
            "--self-cond-iters",
            str(OPTIONS.self_cond_iters),
            "--spread",
            "idp",
            "--num-samples",
            "2",
            "--out-dir",
            str(output),
        ],
        check=True,
    )
    if sp_size > 1:
        subprocess.run(
            [*launch, __file__, str(checkpoint), *common, "--check-output", str(output)],
            check=True,
        )
    else:
        check_output(checkpoint, device, output, sp_size)


def check_output(checkpoint: Path, device: str, output: Path, sp_size: int) -> None:
    model = oc2.load_model(checkpoint, device=device, compile=False, sp_size=sp_size)
    samples = list(model.sample(TARGET, num_samples=2, spread="idp", options=OPTIONS))
    for i in (1, 0):
        direct = model.predict(TARGET, sample_index=i, spread="idp", options=OPTIONS)
        sample = samples[i]
        if not model.is_master:
            if sample is not None or direct is not None:
                raise RuntimeError("Worker materialized a prediction.")
            continue
        if sample is None or direct is None:
            raise RuntimeError(f"Missing prediction at index {i}.")
        if sample.sample_index != i or sample.spread != (37, 41)[i]:
            raise RuntimeError(f"Unexpected sample metadata at index {i}.")
        if sample.atoms != direct.atoms or sample.summary() != direct.summary():
            raise RuntimeError(f"Atom order or diagnostics differ at index {i}.")
        np.testing.assert_array_equal(sample.coordinates, direct.coordinates)
        if sample.mmcif != (output / f"sample_{i:04d}.cif").read_text(encoding="ascii"):
            raise RuntimeError(f"CLI output differs at index {i}.")
        print(f"Exact match at index {i} for {len(sample.atoms)} atoms.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sp-size", type=int, default=1)
    parser.add_argument("--check-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_output:
        try:
            check_output(args.checkpoint, args.device, args.check_output, args.sp_size)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    else:
        with TemporaryDirectory() as directory:
            verify(args.checkpoint, args.device, Path(directory), args.sp_size)
