"""Export benchmark checksums and per-rank warmup and AscendC evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

SPLITS = {"short_bench": 20, "medium_bench": 3}
WEIGHTS = "6ab328216647e38d1370e3d73d7997d3f481657de6a3220a5f9388a1a1f087a3"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sample_range(case):
    first, stop = int(case.get("first", 0)), int(case.get("stop", 5))
    if not 0 <= first < stop <= 5:
        raise ValueError("invalid sample range")
    return range(first, stop)


def validate_rank(rows, cases, rank, start):
    expected = [
        ("warmup", c["target"], i) for c in cases for i in range(max(1, sample_range(c).start))
    ]
    expected += [("timed", c["target"], i) for c in cases for i in sample_range(c)]
    keys = [(r["phase"], r["target"], int(r["sample"])) for r in rows]
    if keys != expected:
        raise ValueError(f"rank {rank}: missing warmup or incorrect timed sample range")
    previous = 0
    for r in rows:
        warm = r["phase"] == "warmup"
        left, right = int(r["start_ns"]), int(r["end_ns"])
        if (
            int(r["rank"]) != rank
            or not previous <= left < right
            or (warm and right > start)
            or (not warm and left < start)
        ):
            raise ValueError(f"rank {rank}: bad interval or crossed the warmup barrier")
        previous = right
        if (
            int(r["attention_calls"]) != 3360
            or int(r["geometry_gradients"]) < 1
            or int(r["multi_candidate_batches"]) < 1
            or int(r["collective_calls"]) < 1
            or int(r["candidates"]) < 1
            or r["valid_candidates"] != r["candidates"]
        ):
            raise ValueError(f"rank {rank}: incomplete optimized inference")


def kernel_evidence(raw, group):
    path = raw / f"group_{group}.flaggems.json"
    names = json.loads(path.read_text())
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"{path}: missing or invalid FlagGems kernel evidence")
    return [{"group": group, "kernel": name} for name in names]


def export(data, ckpt, raw, results):
    (batch,) = csv_rows(raw / "batch.csv")
    device = batch["device"]
    if (
        device != "flagos"
        or int(batch["ascend_opt"]) != 1
        or int(batch["targets"]) != SPLITS[data.name]
        or sha(ckpt) != WEIGHTS
    ):
        raise ValueError("unexpected device, optimization mode, target count or checkpoint")
    for filename in ("batch.csv", "groups.csv"):
        if sha(raw / filename) != sha(results / filename):
            raise ValueError("timings do not belong to the supplied raw predictions")
    manifest = {r["target"]: r for r in csv_rows(data / "manifest.csv")}
    execution, inputs, stages, kernels = [], [], [], []
    coverage = set()
    for index in range(int(batch["groups"])):
        prefix = f"group_{index}"
        kernels.extend(kernel_evidence(raw, index))
        plan = json.loads((raw / (prefix + ".json")).read_text())
        expected_warm = sum(max(1, sample_range(c).start) for c in plan["cases"])
        for rank in range(int(batch["sp_size"]) ** 2):
            records = json.loads((raw / f"{prefix}.full.rank{rank}.json").read_text())
            warm = json.loads((raw / f"{prefix}.warm.rank{rank}.json").read_text())
            if len(warm) != expected_warm or warm != records[: len(warm)]:
                raise ValueError(f"{prefix}: changed warmup record")
            validate_rank(records, plan["cases"], rank, int(batch["start_ns"]))
            execution.extend(dict(group=index, **r) for r in records)
        for case in plan["cases"]:
            name = case["target"]
            src = data / name
            if Path(case["src"]).resolve() != src.resolve() or any(
                case[k] != manifest[name][k] for k in ("sym", "seed", "tokens", "paired")
            ):
                raise ValueError(f"{name}: inconsistent plan")
            keys = {(name, i) for i in sample_range(case)}
            if coverage & keys:
                raise ValueError(f"{name}: duplicate assignment")
            coverage.update(keys)
            if any(r["target"] == name for r in inputs):
                continue
            files = [src / "input.json", *sorted(src.glob("*.a3m"))]
            hashes = "\n".join(f"{f.name} {sha(f)}" for f in files)
            inputs.append(
                dict(
                    target=name,
                    input_sha256=hashlib.sha256(hashes.encode()).hexdigest(),
                    gt_sha256=sha(src / "gt.npz"),
                    checkpoint_sha256=WEIGHTS,
                )
            )
            stages.extend(dict(target=name, **r) for r in csv_rows(raw / name / "timing.csv"))
    if coverage != {(name, i) for name in manifest for i in range(5)}:
        raise ValueError("incomplete sample coverage")
    write_rows(results / "flaggems.csv", kernels)
    write_rows(results / "execution.csv", execution)
    write_rows(results / "checksums.csv", inputs)
    write_rows(results / "stages.csv", stages)
    print(
        f"{device} {data.name}: {len(inputs)} targets, {len(stages)} timed predictions, "
        f"{len(execution)} rank records including warmup"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "ckpt", "raw", "results"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    export(args.data, args.ckpt, args.raw, args.results)
