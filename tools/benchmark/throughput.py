"""Rebuild the README throughput table from the four archived SP2 runs."""

import csv
import hashlib
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "docs" / "results"


def samples(path, checksum):
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Sample archive checksum mismatch in {path}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def wall_seconds(batch, count, groups):
    seconds = (batch["end_ns"] - batch["start_ns"]) / 1e9
    if (
        batch["sp_size"] != 2
        or batch["groups"] != groups
        or batch["logical_devices"] != 4 * groups
        or batch["samples"] != count
        or batch["targets"] * 5 != count
        or seconds <= 0
        or not math.isclose(seconds, batch["wall_s"])
    ):
        raise ValueError("Invalid SP2 layout, sample count or timing window")
    return seconds


def verify_samples(rows, pairs, batch):
    fields = ("target", "sample", "tokens", "sym", "seed")

    def keys(records):
        return {tuple(r[k] for k in fields) for r in records}

    expected = keys(pairs)
    if not (len(rows) == len(pairs) == len(expected) == batch["samples"]) or keys(rows) != expected:
        raise ValueError("H100 and 910C samples do not match")
    if any(r["reference_pdb_sha256"] != r["torch_fl_pdb_sha256"] for r in pairs):
        raise ValueError("The two 910C runs produced different raw predictions")

    ends = [batch["start_ns"]] * batch["groups"]
    for row in sorted(rows, key=lambda r: int(r["start_ns"])):
        group = int(row["group"])
        start, end = int(row["start_ns"]), int(row["end_ns"])
        if (
            row["includes_startup"] != "0"
            or row["warmup_samples"] != "1"
            or not 0 <= group < len(ends)
            or not ends[group] <= start < end <= batch["end_ns"]
            or not math.isclose((end - start) / 1e9, float(row["elapsed_s"]))
        ):
            raise ValueError(f"Invalid H100 timing for {row['target']} {row['sample']}")
        ends[group] = end
    if batch["start_ns"] in ends or max(ends) != batch["end_ns"]:
        raise ValueError("Incomplete H100 group timings")


def table_row(label, count, seconds):
    eager, compiled, npu, fl = [count * 3600 / value for value in seconds]
    return (
        f"| {label} | {eager:.2f} | {compiled:.2f} | {npu:.2f} | **{fl:.2f}** "
        f"| {fl / eager - 1:+.2%} | {fl / compiled - 1:+.2%} | {fl / npu - 1:+.2%} |"
    )


def throughput_table(directory=RESULTS):
    runs = []
    for name, compiled in (("h100-sp2", False), ("h100-compile-sp2", True)):
        run = json.loads((directory / f"{name}.json").read_text())
        if run["device"] != "H100" or run["runtime"] != "CUDA" or run["compile"] is not compiled:
            raise ValueError(f"Unexpected H100 CUDA configuration in {name}")
        runs.append((run, samples(directory / f"{name}.csv", run["samples_sha256"])))
    lines = [
        "| Workload | H100 CUDA eager | H100 torch.compile | 910C torch-npu | 910C Torch-FL "
        "| vs eager | vs compiled | vs torch-npu |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    totals = [0.0] * 4
    count = 0
    for split, label, size in (("short", "Short100", 100), ("medium", "Medium15", 15)):
        data = json.loads((directory / f"{split}-sp2.json").read_text())
        pairs = samples(directory / f"{split}-sp2.csv", data["pairs_sha256"])
        eager, compiled = (run[split] for run, _ in runs)
        if eager["input_manifest_sha256"] != compiled["input_manifest_sha256"]:
            raise ValueError(f"H100 input manifests differ for {split}")
        if compiled["warmup_graphs"] <= 0 or compiled["timed_graphs"] != 0:
            raise ValueError(f"Invalid H100 compilation window for {split}")
        seconds = []
        for run, rows in runs:
            seconds.append(wall_seconds(run[split], size, 2))
            verify_samples([r for r in rows if r["split"] == split], pairs, run[split])
        seconds.extend(wall_seconds(data[key], size, 4) for key in ("reference", "torch_fl"))
        lines.append(table_row(label, size, seconds))
        totals = [a + b for a, b in zip(totals, seconds, strict=True)]
        count += size
    lines.append(table_row("Combined", count, totals))
    return "\n".join(lines)


if __name__ == "__main__":
    print(throughput_table())
