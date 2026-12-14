"""Rebuild the README throughput table from the three archived SP2 runs."""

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
    h100, npu, fl = [count * 3600 / value for value in seconds]
    return (
        f"| {label} | {h100:.2f} | {npu:.2f} | **{fl:.2f}** "
        f"| {fl / h100 - 1:+.2%} | {fl / npu - 1:+.2%} |"
    )


def throughput_table(directory=RESULTS):
    h100 = json.loads((directory / "h100-sp2.json").read_text())
    if h100["device"] != "H100" or h100["runtime"] != "CUDA" or h100["compile"] is not False:
        raise ValueError("Expected the H100 CUDA eager baseline")
    cuda = samples(directory / "h100-sp2.csv", h100["samples_sha256"])
    lines = [
        "| Workload | H100 CUDA eager | 910C torch-npu | 910C Torch-FL | vs H100 | vs torch-npu |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    totals = [0.0, 0.0, 0.0]
    count = 0
    for split, label, size in (("short", "Short100", 100), ("medium", "Medium15", 15)):
        data = json.loads((directory / f"{split}-sp2.json").read_text())
        pairs = samples(directory / f"{split}-sp2.csv", data["pairs_sha256"])
        seconds = [
            wall_seconds(h100[split], size, 2),
            wall_seconds(data["reference"], size, 4),
            wall_seconds(data["torch_fl"], size, 4),
        ]
        verify_samples([r for r in cuda if r["split"] == split], pairs, h100[split])
        lines.append(table_row(label, size, seconds))
        totals = [a + b for a, b in zip(totals, seconds, strict=True)]
        count += size
    lines.append(table_row("Combined", count, totals))
    return "\n".join(lines)


if __name__ == "__main__":
    print(throughput_table())
