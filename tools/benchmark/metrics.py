"""Score OC2 PDBs against a split and report per-sample, per-target and overall metrics."""

import argparse
import csv
import itertools
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist

NAMES = ("lddt_ca", "rmsd_ca", "tm_score", "valid_bonds_ratio")
TIMINGS = ("elapsed_s", "includes_startup", "prepare_s", "diffusion_s", "reconstruction_s")


def check_ascend_opt(folder, count):
    """Require evidence of both optimized stages for each standard regression sample."""
    log = (folder / "infer.log").read_text()
    # Logs from different groups have independent cumulative counters.
    calls, expected = [], []
    for section in re.split(r"warmup=False group=", log):
        values = [int(n) for n in re.findall(r"AscendC attention calls=(\d+)", section)]
        calls.extend(values)
        expected.extend(i * 21 * 5 * 32 for i in range(1, len(values) + 1))
    waves = re.findall(
        r"AscendC geometry=.*?'gradient': (\d+).*?WAVE=.*?'multi_candidate_batches': (\d+).*?candidates=(\d+)/(\d+)",
        log,
    )
    if len(calls) != count or calls != expected or len(waves) != count:
        raise ValueError(f"{folder}: incomplete AscendC attention or WAVE logs")
    for gradients, batches, valid, total in waves:
        if min(int(gradients), int(batches), int(valid)) < 1 or valid != total:
            raise ValueError(f"{folder}: incomplete WAVE reductions or rejected solver candidates")


def read_atoms(path):
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            key = (line[21], line[22:26].strip(), line[17:20].strip(), line[12:16].strip())
            yield ":".join(key), (line[30:38], line[38:46], line[46:54])


def aligned_errors(mobile, target):
    """Squared errors after one proper global Kabsch fit, with no reflection."""
    a, b = mobile - mobile.mean(0), target - target.mean(0)
    u, _, vh = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    return ((a @ u @ vh - b) ** 2).sum(1)


def exact_chains(groups, mobile, gt, mask, ref):
    """Exhaust same-sequence whole-chain assignments under the Y. Wu protocol.

    score() rejects missing, duplicate or non-finite predicted atoms, so every
    assignment has identical CA and all-atom coverage. GT gaps stay in place.
    """
    count = math.prod(math.factorial(len(ids)) for ids in groups)
    if count > 4096:
        raise ValueError(f"exact chain matching requires {count} permutations (limit 4096)")

    def coords(order):
        return np.concatenate([mobile[j] for j in order])[mask]

    candidates = []
    for choices in itertools.product(*(itertools.permutations(ids) for ids in groups)):
        order = list(range(len(mobile)))
        for ids, choice in zip(groups, choices, strict=True):
            for i, j in zip(ids, choice, strict=True):
                order[i] = j
        delta = pdist(coords(order))
        delta -= ref
        distance = math.sqrt(np.dot(delta, delta) / len(delta))
        candidates.append((distance, order))
    threshold = min(candidates)[0] + 1e-7
    target = gt[mask].astype(np.float64)
    tied = (order for distance, order in candidates if distance <= threshold)
    best = min(
        tied,
        key=lambda order: (aligned_errors(coords(order).astype(np.float64), target).mean(), order),
    )
    return coords(best)


def match_chains(gt, pred, lengths, seqs, mask, ref, *, exact=False):
    """Assign identical chains using the archive anchor rule or exact enumeration."""
    groups = defaultdict(list)
    for i, seq in enumerate(seqs):
        groups[seq].append(i)
    if len(groups) == len(seqs):
        return pred[mask]

    cuts = np.cumsum(lengths)[:-1]
    target, mobile, valid = (np.split(x, cuts) for x in (gt, pred, mask))
    if exact:
        return exact_chains(list(groups.values()), mobile, gt, mask, ref)
    # Prefer a well-resolved chain with few copies. Sample up to 32 visible sites.
    size = [v.sum() for v in valid]
    anchor = min(
        range(len(seqs)), key=lambda i: (-min(size[i], 20), len(groups[seqs[i]]), -size[i])
    )
    sites = np.flatnonzero(valid[anchor])
    sites = sites[np.linspace(0, len(sites) - 1, min(32, len(sites)), dtype=int)]
    goal = [cdist(t[v], target[anchor][sites]) for t, v in zip(target, valid, strict=True)]

    orders = {tuple(range(len(seqs)))}
    for k in groups[seqs[anchor]]:
        dist = np.split(cdist(pred, mobile[k][sites]), cuts)
        order = np.arange(len(seqs))
        for ids in groups.values():
            if len(ids) == 1:
                continue
            cost = [[np.sum((goal[i] - dist[j][valid[i]]) ** 2) for j in ids] for i in ids]
            if anchor in ids:
                cost[ids.index(anchor)] = [0 if j == k else np.inf for j in ids]
            _, cols = linear_sum_assignment(cost)
            order[ids] = np.asarray(ids)[cols]
        orders.add(tuple(order))

    # Rank the distinct assignments, including the original order, by full dRMSD.
    def coords(order):
        return np.concatenate([mobile[i] for i in order])[mask]

    best = min(sorted(orders), key=lambda p: np.sum((pdist(coords(p)) - ref) ** 2))
    return coords(best)


def ca_scores(gt, pred, lengths, seqs, *, exact=False):
    mask = np.isfinite(gt).all(1)
    if mask.sum() < 3:
        raise ValueError("not enough resolved residues")
    target = gt[mask].astype(np.float64)
    ref = pdist(target)
    mobile = match_chains(gt, pred, lengths, seqs, mask, ref, exact=exact).astype(np.float64)
    contacts = (ref > 0) & (ref < 15.0) if exact else ref < 15.0
    err = np.abs(pdist(mobile) - ref)[contacts]
    lddt = np.mean([np.mean(err < t) for t in (0.5, 1, 2, 4)]) if len(err) else 1.0
    d2 = aligned_errors(mobile, target)
    # OC's tm_score uses the full length after zero-filling unresolved CA rows.
    n = len(gt)
    d0 = 1.24 * (max(n, 19) - 15) ** (1 / 3) - 1.8
    tm = ((1 / (1 + d2 / d0**2)).sum() + n - len(d2)) / n
    return float(lddt), float(np.sqrt(d2.mean())), float(tm)


def score(gt_path, prediction, *, exact=False):
    with np.load(gt_path) as z:
        ca, lengths, atoms, bonds = (z[k] for k in ("ca", "lengths", "atoms", "bonds"))
    rows = list(read_atoms(prediction))
    by_key = dict(rows)
    if len(by_key) != len(rows) or by_key.keys() != set(atoms):
        raise ValueError(f"{prediction}: duplicate or mismatched atoms, check GT and chain order")
    xyz = np.array([by_key[key] for key in atoms], dtype=np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError(f"{prediction}: non-finite coordinates")
    select = [i for i, s in enumerate(atoms) if s.endswith((":CA", ":O4'"))]
    if len(select) != len(ca):
        raise ValueError("unexpected number of CA/O4' atoms")
    seqs = [
        tuple(x)
        for x in np.split([atoms[i].split(":")[2] for i in select], np.cumsum(lengths)[:-1])
    ]
    values = ca_scores(ca, xyz[select], lengths, seqs, exact=exact)
    a, b = xyz[bonds.T]
    d = np.linalg.norm(a - b, axis=1)[a.any(1) & b.any(1)]
    ratio = ((d >= 1.0) & (d <= 2.0)).sum() / max(1, len(d))
    return (*values, float(ratio))


def write(path, columns, rows):
    with path.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path, help="split with manifest.csv and GTs")
    p.add_argument(
        "--pred",
        required=True,
        type=Path,
        nargs="+",
        help="prediction directories with disjoint targets",
    )
    p.add_argument(
        "--out", type=Path, help="CSV directory (required for multiple prediction directories)"
    )
    p.add_argument(
        "--require-samples",
        type=int,
        help="require exactly this many numbered PDBs for every manifest target",
    )
    p.add_argument(
        "--check-ascend-opt",
        action="store_true",
        help="verify standard AscendC and WAVE execution in every infer.log",
    )
    p.add_argument(
        "--exact", action="store_true", help="exhaust same-sequence chain assignments (up to 4096)"
    )
    args = p.parse_args()
    if len(args.pred) > 1 and args.out is None:
        p.error("specify --out when merging predictions")
    if args.require_samples is not None and args.require_samples < 1:
        p.error("--require-samples must be positive")
    repaired = [(root / "postprocess.csv").is_file() for root in args.pred]
    if any(repaired) != all(repaired):
        p.error("do not combine pre- and post-connectivity predictions")
    exact = args.exact or all(repaired)
    protocol = "exact_prior" if all(repaired) else "exact" if exact else "anchor"
    prior_rows = {}
    if all(repaired):
        for root in args.pred:
            with (root / "postprocess.csv").open() as f:
                for item in csv.DictReader(f):
                    key = item["target"], item["sample"]
                    if key in prior_rows:
                        p.error(f"duplicate postprocessing record for {key}")
                    prior_rows[key] = item
    with (args.data / "manifest.csv").open() as f:
        manifest = list(csv.DictReader(f))
    cases = {r["target"]: r for r in manifest}
    if len(cases) != len(manifest):
        p.error("duplicate target in manifest.csv")
    seen = set()
    samples, targets, stats, bond_stats = [], [], [], []
    labels = ["best", "median", "mean"]
    for folder in sorted((f for root in args.pred for f in root.iterdir()), key=lambda f: f.name):
        if not folder.is_dir():
            continue
        files = sorted(
            f
            for f in folder.glob("sample_*.pdb")
            if re.fullmatch(r"sample_[0-9]{4,}\.pdb", f.name) and f.is_file()
        )
        times = {}
        timing_file = folder / "timing.csv"
        if timing_file.is_file():
            with timing_file.open() as f:
                rows = list(csv.DictReader(f))
            times = {r["sample"]: r for r in rows}
            if not rows or len(rows) != len(times) or times.keys() != {f.name for f in files}:
                p.error(f"{folder}: PDB files do not match unique entries in timing.csv")
        if not files:
            continue
        name = folder.name
        if name not in cases:
            p.error(f"{name} missing in {args.data}/manifest.csv")
        if name in seen:
            p.error(f"duplicate predictions for {name}")
        seen.add(name)
        if args.require_samples is not None:
            expected = {f"sample_{i:04d}.pdb" for i in range(args.require_samples)}
            if {path.name for path in files} != expected:
                p.error(
                    f"{name}: expected {args.require_samples} consecutive samples starting at zero"
                )
        if args.check_ascend_opt:
            check_ascend_opt(folder, len(files))
        if any(t.get("warmup_samples") for t in times.values()):
            warm_log = folder / "warmup.log"
            if (
                not warm_log.is_file()
                or "[OC2] Warmup complete" not in warm_log.read_text()
                or any(
                    int(t.get("warmup_samples") or 0) < 1 or t["includes_startup"] != "0"
                    for t in times.values()
                )
            ):
                p.error(f"{folder}: missing dedicated warmup or contaminated timings")
        log = folder / "infer.log"
        solver_bonds = (
            dict(re.findall(r"(sample_\d+\.pdb) [^\n]*?valid_bonds=([0-9.eE+-]+)", log.read_text()))
            if log.is_file()
            else {}
        )
        row = cases[name]
        values = []
        for path in files:
            scores = score(args.data / name / "gt.npz", path, exact=exact)
            if not np.isfinite(scores).all():
                p.error(f"{path}: non-finite scores")
            timing = times.get(path.name, {})
            prior = prior_rows.pop((name, path.name), {})
            if all(repaired) and not prior:
                p.error(f"{path}: missing postprocessing record")
            samples.append(
                [
                    name,
                    path.name,
                    *scores,
                    *(timing.get(k, "") for k in TIMINGS),
                    row["tokens"],
                    row["sym"],
                    row["seed"],
                    int(args.check_ascend_opt),
                    protocol,
                    solver_bonds.get(path.name, ""),
                    timing.get("warmup_samples", ""),
                    timing.get("start_ns", ""),
                    timing.get("end_ns", ""),
                    prior.get("changed", ""),
                    prior.get("postprocess_s", ""),
                ]
            )
            values.append(scores)
        x = np.asarray(values)
        best = x.max(axis=0)
        best[NAMES.index("rmsd_ca")] = x[:, NAMES.index("rmsd_ca")].min()
        stats.append([best, np.median(x, axis=0), x.mean(axis=0)])
        # The archived bond statistic comes from the unmodified solver output.
        # Never substitute the PDB/GT bond graph if the solver log is missing.
        bonds = [float(solver_bonds[f.name]) for f in files if f.name in solver_bonds]
        if any(not 0 <= value <= 1 for value in bonds):
            p.error(f"{name}: invalid solver bond ratio")
        bond_stats.append(
            [max(bonds), np.median(bonds), np.mean(bonds)]
            if len(bonds) == len(files)
            else ["", "", ""]
        )
        for label, scores, ratio in zip(labels, stats[-1], bond_stats[-1], strict=True):
            targets.append(
                [name, row["status"], row["sym"], row["tokens"], len(x), label, *scores, ratio]
            )
    if prior_rows:
        p.error("unmatched predictions in postprocess.csv")
    if args.require_samples is not None and seen != cases.keys():
        p.error(f"missing targets: {sorted(cases.keys() - seen)}")
    if not samples:
        p.error("no numbered PDBs found (expected <target>/sample_0000.pdb, ...)")
    ratios = np.mean(bond_stats, axis=0) if all(r[0] != "" for r in bond_stats) else ["", "", ""]
    summary = [
        [len(stats), len(samples), label, *values, ratio]
        for label, values, ratio in zip(labels, np.mean(stats, axis=0), ratios, strict=True)
    ]
    out = args.out or args.pred[0]
    out.mkdir(parents=True, exist_ok=True)
    write(
        out / "samples.csv",
        [
            "target",
            "sample",
            *NAMES,
            *TIMINGS,
            "tokens",
            "sym",
            "seed",
            "ascend_opt_verified",
            "protocol",
            "solver_valid_bonds_ratio",
            "warmup_samples",
            "start_ns",
            "end_ns",
            "prior_changed",
            "postprocess_s",
        ],
        samples,
    )
    columns = [*NAMES, "solver_valid_bonds_ratio"]
    write(
        out / "targets.csv",
        ["target", "status", "sym", "tokens", "samples", "stat", *columns],
        targets,
    )
    write(out / "summary.csv", ["targets", "samples", "stat", *columns], summary)
    print(f"{len(stats)}/{len(cases)} targets, {len(samples)} samples")
    print("stat", *columns)
    for _, _, label, *values in summary:
        print(label, *(f"{x:.5f}" if x != "" else "-" for x in values))


if __name__ == "__main__":
    main()
