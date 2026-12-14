"""Run a manifest on independent S x S Torch-FL groups on Ascend."""

import argparse
import csv
import json
import math
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VISIBLE = "ASCEND_RT_VISIBLE_DEVICES"


def schedule(cases, groups, samples, split_samples=False):
    """Assign half-open sample ranges from input lengths alone, before warmup."""
    queues = [[] for _ in range(groups)]
    costs = [int(c["tokens"]) ** 2 for c in cases]
    if split_samples:
        if groups != len(cases) + 1 or samples < 2:
            raise ValueError("sample splitting needs one extra group and at least two samples")
        # Keep each target's suffix on its own group. The spare group takes
        # short prefixes, so the original RNG can be advanced with full warmups.
        budget = samples * sum(costs) / groups
        for i, (case, cost) in enumerate(zip(cases, costs, strict=True)):
            take = min(samples, max(1, math.floor(budget / cost + 0.5)))
            first = samples - take
            if first:
                queues[-1].append(dict(case, first=0, stop=first))
            queues[i].append(dict(case, first=first, stop=samples))
        if not queues[-1]:
            raise ValueError("no sample range assigned to the extra group")
    else:
        loads = [0] * groups
        for case, cost in zip(cases, costs, strict=True):
            i = min(range(groups), key=loads.__getitem__)
            queues[i].append(dict(case, first=0, stop=samples))
            loads[i] += cost
    return queues


def collect(args, assignments, start):
    """Check all worker intervals before reassembling split targets off the clock."""
    end = start
    parts = {}
    for tasks in assignments:
        for case in tasks:
            folder = Path(case["dest"])
            with (folder / "timing.csv").open() as f:
                rows = list(csv.DictReader(f))
            first = case["first"]
            if len(rows) != case["stop"] - first:
                raise SystemExit(f"incomplete timings in {folder}")
            for i, row in enumerate(rows, first):
                filename = f"sample_{i:04d}.pdb"
                if (
                    row["sample"] != filename
                    or not (folder / filename).stat().st_size
                    or row["includes_startup"] != "0"
                    or int(row["warmup_samples"]) != max(1, first)
                    or not start <= int(row["start_ns"]) < int(row["end_ns"])
                ):
                    raise SystemExit(f"invalid timed sample in {folder}")
                end = max(end, int(row["end_ns"]))
            parts.setdefault(case["target"], []).append((first, folder, rows))
    for name, pieces in parts.items():
        pieces.sort(key=lambda p: p[0])
        rows = [r for _, _, items in pieces for r in items]
        if [r["sample"] for r in rows] != [f"sample_{i:04d}.pdb" for i in range(args.samples)]:
            raise SystemExit(f"overlap or missing sample for {name}")
        dest = args.out / name
        if len(pieces) == 1:
            pieces[0][1].rename(dest)
            continue
        dest.mkdir()
        for _, folder, items in pieces:
            for r in items:
                (folder / r["sample"]).rename(dest / r["sample"])
            # Recursive collectors must see just the complete target's timing.csv.
            (folder / "timing.csv").rename(folder / "part_timing.csv")
        for log in ("warmup.log", "infer.log"):
            (dest / log).write_text("\n".join((d / log).read_text() for _, d, _ in pieces))
        with (dest / "timing.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return start, end


def launch(args, devices, tasks, control, index):
    plan = args.out / f"group_{index}.json"
    ready = f"ready_{index}"
    plan.write_text(
        json.dumps(dict(devices=devices, control=str(control), ready=ready, cases=tasks), indent=2)
        + "\n"
    )
    cmd = [sys.executable]
    if args.sp_size > 1:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cmd += [
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--node-rank=0",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            f"--nproc-per-node={args.sp_size**2}",
        ]
    cmd.extend(
        [
            str(Path(__file__).with_name("worker.py")),
            "--ckpt",
            str(args.ckpt.resolve()),
            "--batch-plan",
            str(plan),
            "--sp-size",
            str(args.sp_size),
        ]
    )
    env = os.environ.copy()
    env[VISIBLE] = devices
    print(f"flagos {devices}: {[case['target'] for case in tasks]}", flush=True)
    log_path = plan.with_suffix(".log")
    with log_path.open("w") as log:
        print(shlex.join(cmd), file=log, flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, control / ready, log_path


def execute(args, groups, assignments):
    # Keep workers alive across shapes. Only release the timed pass after
    # every participating group has warmed its entire queue on this node.
    workers = []
    with tempfile.TemporaryDirectory(prefix="oc2-ready-") as work:
        control = Path(work)
        try:
            for i, (devices, tasks) in enumerate(zip(groups, assignments, strict=True)):
                if tasks:
                    workers.append(launch(args, devices, tasks, control, i))
            while not all(marker.exists() for _, marker, _ in workers):
                for proc, _, log in workers:
                    if proc.poll() is not None:
                        raise SystemExit(f"failed during warmup, see {log}")
                time.sleep(0.05)
            print("Warmup complete for all targets. Starting timed pass.", flush=True)
            start = time.monotonic_ns()
            (control / "start").touch()
            for proc, _, log in workers:
                if proc.wait():
                    raise SystemExit(f"inference failed, see {log}")
        finally:
            for proc, _, _ in workers:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()

    return collect(args, assignments, start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path, help="split directory with manifest.csv")
    p.add_argument("--out", required=True, type=Path, help="new run directory")
    p.add_argument("--targets", nargs="+", help="target names (default: whole split)")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument(
        "--split-samples",
        action="store_true",
        help="balance Medium15 across four Ascend SP2 groups",
    )
    p.add_argument(
        "--sp-size", type=int, default=2, help="grid width S, requires S squared devices"
    )
    p.add_argument("--ckpt", type=Path, default=ROOT / "oc2_params.pt")
    args = p.parse_args()
    if args.split_samples and not (
        args.sp_size == 2
        and args.samples == 5
        and args.data.name == "medium_bench"
        and not args.targets
    ):
        p.error("--split-samples is for full SP2 Medium15 runs")
    with (args.data / "manifest.csv").open() as f:
        cases = {r["target"]: r for r in csv.DictReader(f)}
    names = args.targets or list(cases)
    if not names or len(set(names)) != len(names) or not set(names) <= cases.keys():
        p.error("specify unique target names from manifest.csv")
    if min(args.sp_size, args.samples) < 1 or not args.ckpt.is_file():
        p.error("need a checkpoint and positive --sp-size and --samples")
    for name in names:
        folder = args.data / name
        if not (folder / "input.json").is_file():
            p.error(f"{name}: missing input.json")
        paired = folder / "paired.a3m"
        present = paired.is_file()
        if cases[name].get("paired") != ("1" if present else "0") or (
            present and not paired.stat().st_size
        ):
            p.error(f"{name}: check paired.a3m and the paired column in manifest.csv")
    visible = VISIBLE
    if visible in os.environ:
        devices = [d.strip() for d in os.environ[visible].split(",") if d.strip()]
    else:
        import torch

        from opencomplex2.ascend import register

        register()
        devices = list(map(str, range(torch.accelerator.device_count())))
    n = args.sp_size**2
    if len(devices) < n or len(set(devices)) != len(devices):
        p.error(f"need at least {n} distinct visible devices in {visible}")
    groups = [",".join(devices[i : i + n]) for i in range(0, len(devices) - n + 1, n)]
    if args.split_samples and len(groups) != 4:
        p.error("--split-samples requires eight physical cards")
    if not args.split_samples:
        groups = groups[: len(names)]
    args.out = args.out.resolve()
    if args.out.exists():
        p.error("--out must be a new directory")
    pending = args.out / "pending"
    pending.mkdir(parents=True)
    # Estimate work from input size alone. Target ordering and device
    # assignment cannot depend on warmup latency or prediction quality.
    assignments = schedule(
        [cases[name] for name in names], len(groups), args.samples, args.split_samples
    )
    for i, tasks in enumerate(assignments):
        for case in tasks:
            name = case["target"]
            dest = pending / f"group_{i}" / name if args.split_samples else pending / name
            dest.mkdir(parents=True)
            case.update(src=str((args.data / name).resolve()), dest=str(dest))
    start_ns, end_ns = execute(args, groups, assignments)
    wall_s = (end_ns - start_ns) / 1e9
    if args.split_samples:
        pending.rename(args.out / "worker_logs")
    else:
        pending.rmdir()
    count = len(names) * args.samples
    with (args.out / "groups.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "devices", "first", "stop"])
        for devices, tasks in zip(groups, assignments, strict=True):
            writer.writerows((c["target"], devices, c["first"], c["stop"]) for c in tasks)
    with (args.out / "batch.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "device",
                "ascend_opt",
                "sp_size",
                "logical_devices",
                "groups",
                "targets",
                "samples",
                "wall_s",
                "samples_per_hour",
                "warmup_per_target",
                "start_ns",
                "end_ns",
                "warmups",
            ]
        )
        warmups = sum(max(1, case["first"]) for tasks in assignments for case in tasks)
        writer.writerow(
            [
                "flagos",
                1,
                args.sp_size,
                n * len(groups),
                len(groups),
                len(names),
                count,
                wall_s,
                3600 * count / wall_s,
                "" if args.split_samples else 1,
                start_ns,
                end_ns,
                warmups,
            ]
        )
    print(f"{count} samples in {wall_s:.3f} s, {3600 * count / wall_s:.2f} samples/h", flush=True)


if __name__ == "__main__":
    main()
