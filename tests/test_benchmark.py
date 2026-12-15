"""Check the 910C schedule, timed boundaries and paired comparison offline."""

import csv
import json
from copy import deepcopy
from pathlib import Path

import pytest

from tools.benchmark.audit import kernel_evidence, validate_rank
from tools.benchmark.compare import compare
from tools.benchmark.run import schedule
from tools.benchmark.throughput import RESULTS, throughput_table, verify_samples


def test_readme_throughput_matches_archived_windows():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    assert throughput_table() in readme.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("timed_graphs", 1, "compilation window"),
        ("warmup_graphs", 0, "compilation window"),
        ("input_manifest_sha256", "mismatch", "input manifests"),
    ],
)
def test_compiled_baseline_requires_matching_inputs_and_warmup(tmp_path, field, value, message):
    for path in RESULTS.glob("*-sp2.*"):
        (tmp_path / path.name).symlink_to(path)
    archive = tmp_path / "h100-compile-sp2.json"
    data = json.loads(archive.read_text())
    data["medium"][field] = value
    archive.unlink()
    archive.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        throughput_table(tmp_path)


def test_h100_archive_requires_matching_samples_and_warmup():
    batch = dict(samples=1, groups=1, start_ns=0, end_ns=1_000_000_000)
    sample = dict(target="a", sample="sample_0000.pdb", tokens=3, sym=1, seed=15)
    pair = dict(sample, reference_pdb_sha256="abc", torch_fl_pdb_sha256="abc")
    row = dict(
        sample,
        includes_startup="0",
        warmup_samples="1",
        group=0,
        start_ns=0,
        end_ns=batch["end_ns"],
        elapsed_s=1,
    )
    verify_samples([row], [pair], batch)
    for change in (dict(seed=16), dict(warmup_samples="0"), dict(end_ns=2_000_000_000)):
        with pytest.raises(ValueError):
            verify_samples([dict(row, **change)], [pair], batch)


def test_medium_assignments_replay_each_prefix_once():
    cases = [
        {"target": name, "tokens": tokens}
        for name, tokens in [("1bjt", 793), ("3czj", 1023), ("6hp8", 898)]
    ]
    groups = schedule(cases, groups=4, samples=5, split_samples=True)
    assert [[(c["target"], c["first"], c["stop"]) for c in g] for g in groups] == [
        [("1bjt", 0, 5)],
        [("3czj", 2, 5)],
        [("6hp8", 1, 5)],
        [("3czj", 0, 2), ("6hp8", 0, 1)],
    ]
    assert sum(max(1, c["first"]) for g in groups for c in g) == 6


def test_rank_audit_enforces_full_execution_and_distinct_warmup():
    cases = [dict(target="3czj", first=2, stop=5)]
    rows = [
        dict(
            phase="warmup" if index < 2 else "timed",
            target="3czj",
            sample=index,
            rank=3,
            start_ns=10 * index,
            end_ns=10 * index + 9,
            attention_calls=3360,
            geometry_gradients=10,
            multi_candidate_batches=5,
            collective_calls=20,
            candidates=6,
            valid_candidates=6,
        )
        for index in range(5)
    ]
    validate_rank(rows, cases, 3, 20)
    with pytest.raises(ValueError):
        validate_rank(rows[1:], cases, 3, 20)
    for field, value in [
        ("start_ns", 19),
        ("attention_calls", 3359),
        ("valid_candidates", 5),
        ("geometry_gradients", 0),
        ("multi_candidate_batches", 0),
        ("rank", 2),
    ]:
        changed = deepcopy(rows)
        changed[2][field] = value
        with pytest.raises(ValueError):
            validate_rank(changed, cases, 3, 20)


def write(path, **fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerow(fields)


def test_compare_rejects_different_inputs_and_reports_changed_raw_predictions(tmp_path):
    paths = []
    for name, wall in [("baseline", 2), ("candidate", 1)]:
        path = tmp_path / name
        paths.append(path)
        (path / "target").mkdir(parents=True)
        (path / "target/sample_0000.pdb").write_text("END\n")
        write(
            path / "batch.csv",
            sp_size=2,
            logical_devices=4,
            groups=1,
            samples=1,
            targets=1,
            ascend_opt=1,
            wall_s=wall,
            start_ns=10,
            end_ns=wall * 10**9 + 10,
        )
        write(path / "groups.csv", target="target", devices="0,1,2,3", first=0, stop=1)
        write(
            path / "checksums.csv",
            target="target",
            input_sha256="A",
            gt_sha256="B",
            checkpoint_sha256="C",
        )
        write(
            path / "samples.csv",
            target="target",
            sample="sample_0000.pdb",
            seed=10,
            sym=1,
            tokens=3,
            protocol="exact_prior",
            warmup_samples=1,
            includes_startup=0,
            ascend_opt_verified=1,
            start_ns=12,
            end_ns=wall * 10**9,
            elapsed_s=wall,
            diffusion_s=0.5,
            reconstruction_s=0.5,
            lddt_ca=1,
            rmsd_ca=0,
            tm_score=1,
            solver_valid_bonds_ratio=1,
        )
    pairs = tmp_path / "pairs.csv"
    report = compare(*paths, *paths, pairs=pairs)
    with pairs.open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["reference_pdb_sha256"] == row["torch_fl_pdb_sha256"]
    assert (row["reference_elapsed_s"], row["torch_fl_elapsed_s"]) == ("2", "1")
    assert report["throughput_ratio"] == 2 and report["identical_pdb"] == 1
    (paths[1] / "target/sample_0000.pdb").write_text("TER\nEND\n")
    assert compare(*paths, *paths)["different_pdb"] == ["target/sample_0000.pdb"]
    write(paths[1] / "checksums.csv", target="target", input_sha256="different")
    with pytest.raises(ValueError, match="checksum"):
        compare(*paths, *paths)


def test_kernel_evidence_rejects_empty_or_invalid_launches(tmp_path):
    path = tmp_path / "group_1.flaggems.json"
    for invalid in ("[]", "[null]", '[""]', '["same","same"]', "{}"):
        path.write_text(invalid)
        with pytest.raises(ValueError, match="FlagGems"):
            kernel_evidence(tmp_path, 1)
    path.write_text('["embedding_kernel", "zeros_kernel"]')
    assert kernel_evidence(tmp_path, 1) == [
        {"group": 1, "kernel": "embedding_kernel"},
        {"group": 1, "kernel": "zeros_kernel"},
    ]
