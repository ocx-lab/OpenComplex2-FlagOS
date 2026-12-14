"""Apply Y. Wu's connectivity prior to predicted OC2 PDBs, without reading GT."""

import argparse
import csv
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from connectivity import repair


def adjust_pdb(text):
    """Translate contact components as rigid bodies, preserving all other PDB fields."""
    lines = text.splitlines(keepends=True)
    atoms, heavy, sites = defaultdict(list), defaultdict(list), defaultdict(int)
    for i, line in enumerate(lines):
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        chain = line[21]
        point = np.array([line[30:38], line[38:46], line[46:54]], dtype=np.float64)
        if not np.isfinite(point).all():
            raise ValueError("non-finite predicted coordinates")
        atoms[chain].append((i, point))
        name = line[12:16].strip().upper().lstrip("0123456789")
        if not name.startswith(("H", "D")):
            heavy[chain].append(point)
        sites[chain] += name in ("CA", "O4'")
    if len(atoms) < 2 or any(sites[k] < 20 for k in atoms):
        raise ValueError(
            "connectivity prior requires at least two polymer chains with >=20 sites each"
        )
    shifts, report = repair([np.asarray(heavy[k]) for k in atoms], cutoff=5.0, gap=4.5)
    if report["changed"]:
        for chain, shift in zip(atoms, shifts, strict=True):
            for i, point in atoms[chain]:
                xyz = "".join(f"{v:8.3f}" for v in point + shift)
                if len(xyz) != 24:
                    raise ValueError("shifted coordinate exceeds PDB field width")
                lines[i] = lines[i][:30] + xyz + lines[i][54:]
    report["chains"] = list(atoms)
    return "".join(lines), report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="split with manifest.csv")
    p.add_argument("--pred", type=Path, required=True, help="untouched raw prediction directory")
    p.add_argument("--out", type=Path, required=True, help="new postprocessed prediction directory")
    p.add_argument(
        "--assembly-copies",
        action="append",
        default=[],
        metavar="TARGET=N",
        help="original copy count for an already expanded input, independent of --sym",
    )
    args = p.parse_args()
    with (args.data / "manifest.csv").open() as f:
        copies = {r["target"]: int(r.get("assembly_copies") or r["sym"]) for r in csv.DictReader(f)}
    for value in args.assembly_copies:
        name, _, count = value.partition("=")
        if name not in copies or not count.isdigit() or int(count) < 1:
            p.error(f"expected a manifest target and positive copy count, got {value}")
        copies[name] = int(count)
    if (args.pred / "pending").exists():
        p.error("inference is incomplete")
    targets = sorted({p.parent for p in args.pred.glob("*/sample_*.pdb")})
    if not targets or any(folder.name not in copies for folder in targets):
        p.error("expected PDBs for known manifest targets")
    args.out.mkdir(parents=True, exist_ok=False)
    # Warm each eligible input before timing any CPU postprocessing. This
    # pass has no writes and consumes no inference samples or random state.
    for folder in targets:
        if copies[folder.name] > 1:
            first = min(folder.glob("sample_*.pdb"))
            adjust_pdb(first.read_text())
    rows = []
    for folder in targets:
        dest = args.out / folder.name
        dest.mkdir()
        n = copies[folder.name]
        for path in sorted(folder.glob("sample_*.pdb")):
            tick = time.perf_counter()
            compute = 0.0
            if n > 1:
                text = path.read_text()
                start = time.perf_counter()
                corrected, report = adjust_pdb(text)
                compute = time.perf_counter() - start
                (dest / path.name).write_text(corrected)
                (dest / path.with_suffix(".json").name).write_text(
                    json.dumps(report, indent=2) + "\n"
                )
            else:
                shutil.copyfile(path, dest / path.name)
                report = {"changed": False}
            rows.append(
                [
                    folder.name,
                    path.name,
                    n,
                    int(report["changed"]),
                    report.get("components_before", ""),
                    report.get("components_after", ""),
                    compute,
                    time.perf_counter() - tick,
                ]
            )
        # These are the original solver and timing records. CPU postprocessing
        # is timed separately and must never be added to the solver bond metric.
        for filename in ("timing.csv", "infer.log", "warmup.log"):
            if (folder / filename).is_file():
                shutil.copyfile(folder / filename, dest / filename)
    for filename in ("batch.csv", "groups.csv"):
        if (args.pred / filename).is_file():
            shutil.copyfile(args.pred / filename, args.out / filename)
    with (args.out / "postprocess.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "target",
                "sample",
                "assembly_copies",
                "changed",
                "components_before",
                "components_after",
                "postprocess_s",
                "postprocess_with_io_s",
            ]
        )
        w.writerows(rows)
    print(
        f"{len(rows)} predictions, {sum(r[2] > 1 for r in rows)} eligible, {sum(r[3] for r in rows)} changed"
    )


if __name__ == "__main__":
    main()
