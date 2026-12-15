"""Run the archived 910C sampling schedule through the opencomplex2 package."""

import argparse
import csv
import json
import random
import string
import time
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from opencomplex2 import Complex, InferenceOptions, Prediction, load_model
from opencomplex2.ascend.rng import CANNRandomStream, use_stream
from opencomplex2.diffusion import sample_geometry
from opencomplex2.features import prepare_features
from opencomplex2.msa import load_alignments
from opencomplex2.solver import reconstruct


def format_pdb(prediction: Prediction) -> str:
    """Use the same 80-column PDB records as the reference evaluation."""
    ids = string.ascii_uppercase + string.ascii_lowercase + string.digits
    lines, conect = [], []
    serial = 1
    atoms = zip(prediction.atoms, prediction.coordinates, strict=True)
    for i, (_, chain) in enumerate(groupby(atoms, key=lambda row: row[0].chain_id)):
        info = prediction._chains[i]
        start = end = 0
        for atom, pos in chain:
            r, name, elem = atom.res_id, atom.atom_name, atom.element
            if info.cyclic:
                if r == 1 and name == "N":
                    start = serial
                elif r == len(info.residues) and name == "C":
                    end = serial
            rec = "HETATM" if atom.hetero else "ATOM"
            aligned = (
                name if len(name) == 4 else (f" {name:<3}" if len(elem) == 1 else f"{name:<4}")
            )
            lines.append(
                f"{rec:<6}{serial:>5} {aligned} {atom.res_name:>3} {ids[i]}{r:>4}    "
                f"{pos[0]:>8.3f}{pos[1]:>8.3f}{pos[2]:>8.3f}  1.00  1.00          {elem:>2}  ".ljust(
                    80
                )
            )
            serial += 1
        if start and end:
            conect.extend(
                (f"CONECT{start:>5}{end:>5}".ljust(80), f"CONECT{end:>5}{start:>5}".ljust(80))
            )
        lines.append(f"TER   {serial:>5}      {atom.res_name:>3} {ids[i]}{r:>4}".ljust(80))
        serial += 1
    return "\n".join([*lines, *conect, "END".ljust(80)]) + "\n"


def timestamp():
    torch.accelerator.synchronize()
    if dist.is_initialized():
        dist.barrier()
    return time.monotonic_ns()


def sample(model, target, alignments, ligand_rng, case, index, warmup):
    rank, device, network = model._rank, model._device, model._network
    name = case["target"]
    folder = Path(case["dest"])
    op = network.ascend_pivotal
    before = op.calls
    evidence = {}
    start = timestamp()
    features = prepare_features(
        target,
        alignments=alignments,
        compress_target=None,
        device=device,
        smiles_rng=ligand_rng,
        mesh=model._mesh,
    )
    if features["n_tokens"] != int(case["tokens"]):
        raise ValueError(f"{name} token length differs from manifest")
    features["evidence"] = evidence
    ready = timestamp()
    options = InferenceOptions(step_stride=500, self_cond_iters=5)
    geometry = sample_geometry(network, features, spread=0, options=options)
    sampled = timestamp()
    if not rank:
        print(f"[OC2] AscendC attention calls={op.calls} rescaled={op.rescaled}", flush=True)
    prediction = reconstruct(
        geometry,
        features,
        request_seed=int(case["seed"]),
        sample_index=index,
        sp_size=model._sp_size,
        spread=0,
        sampling_options=options,
    )
    del geometry
    if not rank:
        pdb = format_pdb(prediction)
    solved = timestamp()
    evidence.update(
        target=name,
        rank=rank,
        sample=index,
        phase="warmup" if warmup else "timed",
        start_ns=start,
        end_ns=solved,
        attention_calls=op.calls - before,
    )
    if (
        evidence["attention_calls"] != 3360
        or evidence["geometry_gradients"] < 1
        or evidence["valid_candidates"] != evidence["candidates"]
        or evidence["multi_candidate_batches"] < 1
    ):
        raise RuntimeError(f"Incomplete inference {evidence}")
    if warmup:
        if not rank:
            print(f"[OC2] Warmup complete tokens={features['n_tokens']}", flush=True)
        return evidence
    filename = f"sample_{index:04d}.pdb"
    if not rank:
        (folder / filename).write_text(pdb, encoding="ascii")
    end = timestamp()
    evidence["end_ns"] = end
    if not rank:
        first = case["first"]
        with (folder / "timing.csv").open("w" if index == first else "a", newline="") as file:
            writer = csv.writer(file)
            if index == first:
                writer.writerow(
                    [
                        "sample",
                        "elapsed_s",
                        "includes_startup",
                        "prepare_s",
                        "diffusion_s",
                        "reconstruction_s",
                        "warmup_samples",
                        "start_ns",
                        "end_ns",
                        "solver_s",
                        "export_s",
                    ]
                )
            writer.writerow(
                [
                    filename,
                    (end - start) / 1e9,
                    0,
                    (ready - start) / 1e9,
                    (sampled - ready) / 1e9,
                    (end - sampled) / 1e9,
                    max(1, first),
                    start,
                    end,
                    (solved - sampled) / 1e9,
                    (end - solved) / 1e9,
                ]
            )
        metrics = prediction.metrics
        print(
            f"{filename} | tokens={features['n_tokens']} spread=0 loss={metrics.solve_loss:.6f} "
            f"valid_bonds={metrics.valid_bonds_ratio:.12g} sym={metrics.symmetry}",
            flush=True,
        )
    return evidence


def run_case(model, case, warmup, states, records):
    folder = Path(case["src"])
    target = Complex.from_json(
        folder / "input.json",
        sym=int(case["sym"]),
        paired_a3m=folder / "paired.a3m" if case["paired"] == "1" else None,
    )
    chains = [
        replace(c, a3m=folder / c.a3m) if getattr(c, "a3m", None) else c for c in target.chains
    ]
    target = Complex(chains, sym=target.sym, paired_a3m=target.paired_a3m)
    seed = int(case["seed"])
    first = case["first"]
    name = case["target"]
    # The 910C evaluation used one continuous stream per target, unlike
    # the independent sample indices of Model.predict and Model.sample.
    if first and not warmup:
        py, np_state, cpu, stream, ligand_rng = states.pop(name)
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.default_generator.manual_seed(seed + model._rank)
        stream = CANNRandomStream(seed + model._rank)
        ligand_rng = random.Random(seed)
    indices = range(max(1, first)) if warmup else range(first, case["stop"])
    op = model._network.ascend_pivotal
    op.calls = op.rescaled = 0
    with use_stream(stream):
        alignments = load_alignments(target)
        for index in indices:
            records.append(sample(model, target, alignments, ligand_rng, case, index, warmup))
    if first and warmup:
        states[name] = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            stream,
            ligand_rng,
        )


def run(args):
    model = load_model(args.ckpt, device="flagos", sp_size=args.sp_size)
    rank = model._rank
    plan = json.loads(args.batch_plan.read_text())
    control = Path(plan["control"])
    states, records = {}, []
    for warmup in (True, False):
        if not warmup:
            # Check actual launches before releasing the timed pass. A build
            # that merely lists FlagGems in its metadata is insufficient.
            if rank == 0:
                from torch_fl.native_host import audit

                names = sorted(audit()["launched_kernels"])
                if not names:
                    raise RuntimeError("Warmup launched no FlagGems kernels")
                args.batch_plan.with_suffix(".flaggems.json").write_text(
                    json.dumps(names, indent=2) + "\n"
                )
            timestamp()
            if not rank:
                (control / plan["ready"]).touch()
            while not (control / "start").exists():
                time.sleep(0.005)
            timestamp()
        for case in plan["cases"]:
            path = Path(case["dest"]) / ("warmup.log" if warmup else "infer.log")
            with path.open("w") if not rank else nullcontext() as log:
                with redirect_stdout(log) if not rank else nullcontext():
                    if not rank:
                        print(
                            f"[OC2] {case['target']} seed={case['seed']} sym={case['sym']} "
                            f"warmup={warmup} group={plan['devices']}",
                            flush=True,
                        )
                    run_case(model, case, warmup, states, records)
        phase = "warm" if warmup else "full"
        args.batch_plan.with_suffix(f".{phase}.rank{rank}.json").write_text(json.dumps(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--batch-plan", type=Path, required=True)
    parser.add_argument("--sp-size", type=int, required=True)
    try:
        run(parser.parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
