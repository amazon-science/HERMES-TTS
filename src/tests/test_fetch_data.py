"""The fetch-and-build path for the benchmark data the release does not redistribute.

`data_curation/fetch_data.py` rebuilds every evaluation file from pinned Hugging Face revisions and
writes one only when its sha256 matches the pin. These tests cover the conversions, the refusal to
write a mismatched file, the pins the shipped tree carries, and the two readers that lost their
review files: the curation `edits`/compact answer reviews and the SFT builder's quarantine index.
No network.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SRC = Path(__file__).resolve().parents[1]
for _d in ("data_curation", "sft"):
    if str(SRC / _d) not in sys.path:
        sys.path.insert(0, str(SRC / _d))

import build_meta_rft  # noqa: E402
import curate_math_dataset as C  # noqa: E402
import fetch_data as F  # noqa: E402


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_contest_rows_match_the_harness_schema(tmp_path):
    """MathArena parquets use problem_idx and integer answers; both become strings, problem_type is kept."""
    p = tmp_path / "train.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"problem_idx": 1, "problem": "P1", "answer": 70, "problem_type": ["Algebra"]},
                {"problem_idx": 2, "problem": "P2", "answer": 5, "problem_type": None},
            ]
        ),
        p,
    )
    assert F.contest_rows(p, "MathArena/x") == [
        {
            "id": "1",
            "problem": "P1",
            "answer": "70",
            "answer_type": "math",
            "source": "MathArena/x",
            "problem_type": ["Algebra"],
        },
        {"id": "2", "problem": "P2", "answer": "5", "answer_type": "math", "source": "MathArena/x"},
    ]


def test_acereason_subsets_keep_the_raw_text(tmp_path):
    jsonl = tmp_path / "math.jsonl"
    jsonl.write_text('{"problem": "\\nA ", "answer": " 1"}\n{"problem": "B", "answer": "2"}\n')
    rows = F.acereason_rows(jsonl)
    subset = F.acereason_subset(rows, [1, 0])
    assert (
        subset
        == json.dumps(
            [{"id": "1", "problem": "B", "answer": "2"}, {"id": "0", "problem": "\nA ", "answer": " 1"}], indent=2
        ).encode()
    )
    panel = json.loads(
        F.indomain_panel(rows, [{"source_id": "0", "topic": "algebra", "answer_schema": "scalar_exact"}])
    )
    assert panel[0]["problem"] == "A" and panel[0]["answer"] == "1" and panel[0]["answer_verified"] is True


def test_place_refuses_a_mismatched_file(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "SRC", tmp_path)
    with pytest.raises(SystemExit, match="not written"):
        F.place("d/x.json", b"[]", {"d/x.json": sha(b"{}")})
    assert not (tmp_path / "d").exists() or not any((tmp_path / "d").iterdir())
    F.place("d/x.json", b"{}", {"d/x.json": sha(b"{}")})
    assert (tmp_path / "d/x.json").read_bytes() == b"{}"
    assert sorted(p.name for p in (tmp_path / "d").iterdir()) == ["x.json"]


def test_check_reports_missing_and_mismatched(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(F, "SRC", tmp_path)
    (tmp_path / "a.json").write_bytes(b"a")
    (tmp_path / "b.json").write_bytes(b"x")
    want = {"a.json": sha(b"a"), "b.json": sha(b"b"), "c.json": sha(b"c")}
    assert F.check(want) == 1
    out = capsys.readouterr().out
    assert "MISMATCH b.json" in out and "MISSING  c.json" in out and "1/3" in out
    assert F.check({"a.json": sha(b"a")}) == 0


def test_every_removed_file_is_pinned():
    """The lock and the shipped policies/manifests pin exactly the files the release does not ship."""
    want = F.expected_hashes(F._load(F.LOCK))
    contests = [f"harness/datasets/{n}.json" for n in ("aime_2024", "aime_2025", "aime_2026")] + [
        f"harness/datasets/hmmt_{n}.json" for n in ("feb_2023", "feb_2024", "feb_2025", "feb_2026", "nov_2025")
    ]
    assert set(want) == {
        *contests,
        "harness/datasets/acereason_eval_60.json",
        "harness/datasets/subsample/acereason_1k.json",
        *F.CURATED,
        F.POOLED,
        F.INDOMAIN,
    }
    assert all(len(h) == 64 for h in want.values())
    assert all(len(s["revision"]) == 40 and len(s["sha256"]) == 64 for s in F._load(F.LOCK)["sources"])


def test_shipped_pins_are_consistent():
    """Each policy pins its answer-review index, and each curated manifest pins the policy and index."""
    for panel, policy_rel in F.CURATED.items():
        policy = F._load(policy_rel)
        reviews = policy["answer_reviews"]
        assert sha((SRC / reviews["path"]).read_bytes()) == reviews["sha256"]
        manifest = F._load(F._sibling(panel, ".manifest.json"))
        assert manifest["answer_reviews"] == reviews
        assert manifest["policy"] == {"path": policy_rel, "sha256": sha((SRC / policy_rel).read_bytes())}
        index = json.loads((SRC / reviews["path"]).read_text())
        assert {k for rows in index.values() for r in rows.values() for k in r} == {"content_sha256", "status"}
    for idx in (*F.ACEREASON_SUBSETS.values(), F._sibling(F.INDOMAIN, ".idx.json")):
        assert len(F._load(idx)) in (60, 1000)


def _policy(tmp_path, corrections, reviews):
    src = tmp_path / "src.json"
    src.write_text(json.dumps([{"id": "1", "problem": "Let x be a an integer. Find x+x.", "answer": "4"}]))
    rev = tmp_path / "reviews.json"
    rev.write_text(json.dumps(reviews))
    policy = {
        "format_version": 1,
        "name": "t",
        "sources": [{"name": "s", "path": str(src), "rows": 1, "sha256": sha(src.read_bytes())}],
        "corrections": corrections,
        "require_answer_reviews": True,
        "answer_reviews": {"path": str(rev), "sha256": sha(rev.read_bytes())},
    }
    p = tmp_path / "policy.json"
    p.write_text(json.dumps(policy))
    return p


def test_curation_applies_edits_in_order_with_compact_reviews(tmp_path):
    fixed = "Let x be an even integer. Find 2x."
    edits = [{"find": "a an", "replacement": "an even"}, {"find": "x+x", "replacement": "2x"}]
    review = {"s": {"1": {"content_sha256": C.answer_review_content_sha256(fixed, "4"), "status": "verified"}}}
    corrections = [{"source": "s", "id": "1", "field": "problem", "edits": edits, "reason": "r"}]
    out = tmp_path / "out.json"
    m = C.curate_dataset(_policy(tmp_path, corrections, review), out, tmp_path / "m.json", check_references=False)
    rows = json.loads(out.read_text())
    assert rows[0]["problem"] == fixed and rows[0]["answer_verified"] is True
    assert m["summary"]["corrections"] == 1 and m["settings"]["reference_leakage"] == "not checked"


def test_curation_rejects_an_ambiguous_edit(tmp_path):
    corrections = [
        {"source": "s", "id": "1", "field": "problem", "edits": [{"find": "x", "replacement": "y"}], "reason": "r"}
    ]
    with pytest.raises(ValueError, match="count is not one"):
        C.curate_dataset(_policy(tmp_path, corrections, {}), tmp_path / "o.json", tmp_path / "m.json")


def test_curation_names_the_fetch_command_for_a_missing_source(tmp_path):
    policy = _policy(tmp_path, [], {})
    (tmp_path / "src.json").unlink()
    with pytest.raises(FileNotFoundError, match="fetch_data.py"):
        C.curate_dataset(policy, tmp_path / "o.json", tmp_path / "m.json")


def test_quarantine_index_is_read_and_fails_closed(tmp_path, monkeypatch):
    wrong, risk = build_meta_rft.load_quarantine_ids()
    assert (len(wrong), len(risk)) == (12, 20) and not wrong & risk
    bad = tmp_path / "d.json"
    bad.write_text(json.dumps({"decisions": {"1": "quarantine_wrong_gold", "2": "keep"}}))
    monkeypatch.setattr(build_meta_rft, "_DEEP_AUDIT", bad)
    with pytest.raises(SystemExit, match="unknown actions"):
        build_meta_rft.load_quarantine_ids()
    monkeypatch.setattr(build_meta_rft, "_DEEP_AUDIT", tmp_path / "missing.json")
    with pytest.raises(SystemExit, match="cannot build release data"):
        build_meta_rft.load_quarantine_ids()


def test_missing_hold_out_set_names_the_fetch_command(tmp_path):
    with pytest.raises(SystemExit, match="fetch_data.py"):
        build_meta_rft.load_eval_prompt_hashes([str(tmp_path / "aime_2025.json")], require_all=True)
