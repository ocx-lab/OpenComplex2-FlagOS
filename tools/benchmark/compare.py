"""Compare matching warmed 910C runs, including raw PDBs before postprocessing."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def indexed(path, *columns):
    rows = read(path)
    result = {tuple(row[c] for c in columns): row for row in rows}
    if not rows or len(result) != len(rows):
        raise ValueError(f"{path} is empty or has duplicate records")
    return result


def check_batch(path):
    (batch,) = read(path / "batch.csv")
    wall = float(batch["wall_s"])
    if not wall > 0 or not math.isclose(
        wall, (int(batch["end_ns"]) - int(batch["start_ns"])) / 1e9
    ):
        raise ValueError(f"Invalid timing window in {path}")
    if batch["ascend_opt"] != "1":
        raise ValueError(f"Expected optimized Ascend inference in {path}")
    return batch


def digest(path):
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Empty prediction {path}")
    return hashlib.sha256(data).hexdigest()


def compare(reference, candidate, reference_raw, candidate_raw, *, pairs=None):
    runs = (reference, candidate)
    batches = [check_batch(p) for p in runs]
    for field in ("sp_size", "logical_devices", "groups", "targets", "samples"):
        if batches[0][field] != batches[1][field]:
            raise ValueError(f"Different {field} between runs")
    if candidate_raw.resolve() == reference_raw.resolve():
        raise ValueError("Choose two separate raw runs")
    for path, raw in zip(runs, (reference_raw, candidate_raw), strict=True):
        if read(path / "batch.csv") != read(raw / "batch.csv"):
            raise ValueError(f"{path} does not describe {raw}")
    if indexed(reference / "checksums.csv", "target") != indexed(
        candidate / "checksums.csv", "target"
    ):
        raise ValueError("Input, checkpoint or GT checksum mismatch")

    def plan(path):
        return [
            (r["target"], r["devices"], int(r.get("first", 0)), int(r.get("stop", 5)))
            for r in read(path / "groups.csv")
        ]

    if plan(reference) != plan(candidate):
        raise ValueError("Device groups or sample ranges differ")
    a, b = [indexed(p / "samples.csv", "target", "sample") for p in runs]
    if a.keys() != b.keys() or len(a) != int(batches[0]["samples"]):
        raise ValueError("Missing or unpaired predictions")
    mismatches, rows = [], []
    for key, old in a.items():
        new = b[key]
        for field in ("seed", "sym", "tokens", "protocol", "warmup_samples"):
            if old[field] != new[field]:
                raise ValueError(f"{key} differs in {field}")
        for record, batch in zip((old, new), batches, strict=True):
            if (
                int(record["warmup_samples"]) < 1
                or record["includes_startup"] != "0"
                or record["ascend_opt_verified"] != "1"
                or not int(batch["start_ns"])
                <= int(record["start_ns"])
                < int(record["end_ns"])
                <= int(batch["end_ns"])
            ):
                raise ValueError(f"Unverified or out-of-window sample {key}")
        ref_digest = digest(reference_raw.joinpath(*key))
        fl_digest = digest(candidate_raw.joinpath(*key))
        if ref_digest != fl_digest:
            mismatches.append("/".join(key))
        if pairs is not None:
            row = {k: new[k] for k in ("target", "sample", "tokens", "sym", "seed")}
            for prefix, record, checksum in (
                ("reference", old, ref_digest),
                ("torch_fl", new, fl_digest),
            ):
                for field in (
                    "diffusion_s",
                    "reconstruction_s",
                    "elapsed_s",
                    "lddt_ca",
                    "rmsd_ca",
                    "tm_score",
                ):
                    row[f"{prefix}_{field}"] = record[field]
                row[f"{prefix}_pdb_sha256"] = checksum
            rows.append(row)
    stats = {}
    for field in (
        "diffusion_s",
        "reconstruction_s",
        "elapsed_s",
        "lddt_ca",
        "rmsd_ca",
        "tm_score",
        "solver_valid_bonds_ratio",
    ):
        values = [statistics.mean(float(r[field]) for r in samples.values()) for samples in (a, b)]
        if not all(map(math.isfinite, values)):
            raise ValueError(f"Non-finite {field}")
        stats[field] = values
    if pairs is not None:
        with pairs.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    wall = [float(row["wall_s"]) for row in batches]
    return dict(
        samples=len(a),
        wall_s=wall,
        throughput_ratio=wall[0] / wall[1],
        identical_pdb=len(a) - len(mismatches),
        different_pdb=mismatches,
        means=stats,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "reference-raw", "candidate-raw"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--pairs", type=Path, help="CSV of matched scores, timings and raw PDB hashes"
    )
    parser.add_argument("--require-identical", action="store_true")
    args = parser.parse_args()
    report = compare(
        args.reference, args.candidate, args.reference_raw, args.candidate_raw, pairs=args.pairs
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.require_identical and report["different_pdb"]:
        raise SystemExit("Raw predictions differ")


if __name__ == "__main__":
    main()
