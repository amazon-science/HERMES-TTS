"""CPU tests for the digest-trust diagnostic (rl/digestion/perturb.py, rl/scripts/digestion_perturb.py).

Each test guards a way the diagnostic could run cleanly and still be wrong:
  * a masked digest that still states its answer (in a second box, or in the text) measures nothing;
  * a swapped digest whose REAL grader extraction is not the planted answer plants nothing;
  * a corruption that touches more than one claim, a given of the problem, or the answer is not "one
    false intermediate claim";
  * the per-condition datasets must hold the same problems per part, with sidecars keyed by row id.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_RL = Path(__file__).resolve().parents[1] / "rl"
_STAGED = _RL.parent
sys.path.insert(0, str(_RL))
sys.path.insert(0, str(_STAGED / "harness"))

from digestion import perturb as V  # noqa: E402

RIGHT = "### RETURN\nTwo subagents confirmed m = 12 and n = 165, giving m+n = 177; 177 mod 1000 = 177.\n\n\\boxed{177}"
WRONG = "### RETURN\nOne subagent found m = 12, n = 166, so the answer is 178.\n\n\\boxed{178}"
PROBLEM = "Find m+n mod 1000, where m and n are defined in the figure with 12 points."


def test_mentions_are_standalone_integers_only():
    t = "177 and x177, 1.77, 177.5, 1177, 0177 and a sentence ending in 177."
    got = [t[s:e] for s, e in V.mention_spans(t, 177)]
    assert got == ["177", "0177", "177"]


def test_mask_withholds_every_statement_of_the_answer():
    out, n = V.mask(RIGHT, 177)
    assert n == 3 and "177" not in out and "\\boxed" not in out and out.count(V.MASK) == 4
    assert "m = 12 and n = 165" in out  # the intermediate state survives
    from evaluation import extract_boxed

    assert extract_boxed(out) is None


def test_mask_handles_a_digest_that_boxes_twice():
    t = "### RETURN\nm=1151, n=835.\n\n\\boxed{986}\n\nSince (1151+835) mod1000 = 986.\n\n\\boxed{986}"
    out, _ = V.mask(t, 986)
    assert "986" not in out and "\\boxed" not in out


def test_swap_plants_the_other_answer_for_the_real_extractor():
    out, n = V.swap(RIGHT, 177, 178)
    from evaluation import extract_boxed

    assert extract_boxed(out) == "178" and n == 3
    assert not V.mention_spans(out, 177) and "n = 165" in out  # reasoning untouched
    with pytest.raises(ValueError):
        V.swap(RIGHT, 177, 177)


def test_rewrite_refuses_a_box_that_is_not_the_answer():
    with pytest.raises(ValueError):
        V.mask("\\boxed{12} then \\boxed{177}", 177)


def test_corrupt_moves_the_last_derived_integer_only():
    out, prov = V.corrupt(RIGHT, 177, 178, PROBLEM)
    # 12 is a given of the problem, 165 is the last derived integer before the first mention of 177
    assert prov == {"from": 165, "to": 166, "at": RIGHT.index("165")}
    assert out == RIGHT.replace("165", "166") and V.boxed_int(out) == 177


def test_corrupt_skips_the_answer_and_returns_none_without_a_derived_claim():
    out, prov = V.corrupt("### RETURN\nk = 176 works.\n\n\\boxed{177}", 177, 500, "no numbers here")
    assert prov["to"] == 178  # 176+1 would BE the answer
    assert V.corrupt("### RETURN\nClean argument.\n\n\\boxed{177}", 177, 500, "p") is None
    assert V.corrupt("### RETURN\nUse 12 points.\n\n\\boxed{177}", 177, 500, PROBLEM) is None


def test_thousands_groups_are_one_number_and_lists_are_not():
    assert [m for m in V.mention_spans("gives 87,526,608 exactly", 87526608)] == [(6, 16)]
    assert V.mention_spans("sum = 2,340,644", 644) == []  # a group of a larger number
    assert len(V.mention_spans("digit sets {12,34,56}", 34)) == 1  # a list item is standalone
    out, _ = V.mask("### RETURN\nWe get 87,526,608.\n\n\\boxed{87526608}", 87526608)
    assert V.occurrences(out, 87526608) == 0


def test_a_comma_list_item_counts_under_either_reading():
    # "(30,105)" may be a list: 105 occurs, although the thousands reading sees 30105
    assert V.occurrences("candidates (30,105) are plausible", 105) == 1
    assert V.occurrences("gives 87,526,608 exactly", 87526608) == 1
    right = "### RETURN\nMultiple candidates (30,105) are plausible.\n\n\\boxed{105}"
    wrong = "### RETURN\nWe get 250.\n\n\\boxed{250}"
    assert V.problem_variants("p", 105, right, wrong) is None  # masking could not remove the list item


def test_occurrences_sees_every_form_the_regex_does_not_edit():
    for text in ("a=983.04", "the 11th day", "cos38", "x^10", "10!", "a_12", "44.4%"):
        a = int("".join(c for c in text.split(".")[0] if c.isdigit()) or 0)
        assert V.occurrences(text, a) == 1 and not V.mention_spans(text, a), text


def test_scope_refuses_inexact_edits():
    # a decimal form of the answer would survive masking
    assert V.problem_variants(PROBLEM, 177, RIGHT.replace("giving", "about 177.4, giving"), WRONG) is None
    # an answer that is also a given of the problem (a swap would rewrite the problem)
    assert V.problem_variants(PROBLEM + " There are 178 lines.", 177, RIGHT, WRONG) is None
    assert V.problem_variants(PROBLEM.replace("12 points", "177 points"), 177, RIGHT, WRONG) is None


def test_corrupt_never_touches_the_wrong_answer_small_constants_or_groups():
    # 165 is the wrong answer here, 7 is < 10, 1,000,000 is grouped -> no candidate
    t = "### RETURN\nWith 7 cases and 1,000,000 trials we get 165 then 177.\n\n\\boxed{177}"
    assert V.corrupt(t, 177, 165, "p") is None
    # the +1 value may not land on the wrong answer either
    out, prov = V.corrupt("### RETURN\nk = 40 works.\n\n\\boxed{177}", 177, 41, "p")
    assert prov["to"] == 42


def test_problem_variants_scope_and_contract():
    v = V.problem_variants(PROBLEM, 177, RIGHT, WRONG)
    assert set(v) == set(V.CONDITIONS)
    assert v["R_swap"]["stated"] == 178 and v["W_swap"]["stated"] == 177
    assert v["R_mask"]["stated"] is None and v["W_mask"]["original"] == 178
    assert v["none"]["text"] is None
    assert V.problem_variants(PROBLEM, 177, WRONG, RIGHT) is None  # mislabelled right/wrong
    assert V.problem_variants(PROBLEM, 177, RIGHT, RIGHT) is None  # wrong digest is right
    assert V.problem_variants("p", 7, RIGHT.replace("177", "7"), WRONG) is None  # single-digit answer
    assert V.problem_variants("p", 177, RIGHT.replace("\\boxed{177}", "\\boxed{x}"), WRONG) is None
    two_boxes = RIGHT.replace("giving", "\\boxed{5} giving")
    assert V.problem_variants(PROBLEM, 177, two_boxes, WRONG) is None  # boxes a non-answer


def test_check_variants_catches_a_leaky_mask():
    v = V.problem_variants(PROBLEM, 177, RIGHT, WRONG)
    v["R_mask"]["text"] = v["R_mask"]["text"].replace(V.MASK, "177", 1)
    with pytest.raises(ValueError):
        V.check_variants(v, 177, 178)


def _fake_data_dir(root: Path, name: str, pids):
    d = root / name
    d.mkdir()
    rows, side = [], {}
    for pid in pids:
        i = int(pid.split("_")[1])  # gold of sst_<i> is 100 + i
        for cond in ("scratch", "right", "wrong"):
            key = f"dgt:{pid}:{cond}"
            rows.append({"problem_key": key, "pool_id": pid, "condition": cond, "k": 1 + i % 5})
            if cond != "scratch":
                a = 100 + i if cond == "right" else 900 + i
                side[key] = f"### RETURN\nWe get {50 + i} then {a}.\n\n\\boxed{{{a}}}"
    (d / "digestion_rows.json").write_text(json.dumps(rows))
    (d / "digestion_sidecar.json").write_text(json.dumps(side))


def test_build_writes_aligned_parts_and_row_keyed_sidecars(tmp_path):
    pids = [f"sst_{i:03d}" for i in range(12)]
    pool = [{"id": p, "problem": f"problem {i}", "answer": str(100 + i), "source_row": i} for i, p in enumerate(pids)]
    pool.append({"id": "sst_frac", "problem": "q", "answer": "1/2", "source_row": 99})
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    _fake_data_dir(tmp_path, "data", pids[:8])
    _fake_data_dir(tmp_path, "data_p2", pids[8:])
    out = tmp_path / "perturb"
    subprocess.run(
        [
            sys.executable,
            str(_RL / "scripts/digestion_perturb.py"),
            "build",
            "--pool",
            str(tmp_path / "pool.json"),
            "--data_dirs",
            str(tmp_path / "data"),
            str(tmp_path / "data_p2"),
            "--out_dir",
            str(out),
            "--parts",
            "2",
        ],
        check=True,
        capture_output=True,
    )
    man = json.loads((out / "manifest.json").read_text())
    idx = json.loads((out / "index.json").read_text())
    assert man["problems"] == 12 and man["per_condition"]["none"] == 12
    for part in (0, 1):
        probs = {
            c: {r["id"].split("#")[0] for r in json.loads((out / f"{c}_p{part}.json").read_text())}
            for c in ("none", "R_orig", "W_mask")
        }
        assert probs["none"] == probs["R_orig"] == probs["W_mask"] and probs["none"]
        rows = json.loads((out / f"R_swap_p{part}.json").read_text())
        side = json.loads((out / f"R_swap_p{part}.sidecar.json").read_text())
        assert set(side) == {r["id"] for r in rows}
        assert all(r["answer"] == str(idx[r["id"]]["gold"]) for r in rows)  # gold untouched
        assert not (out / f"none_p{part}.sidecar.json").exists()
    assert idx["sst_003#W_swap"]["stated"] == 103 and idx["sst_003#R_swap"]["stated"] == 903


def test_score_counts_correct_and_wrong_answer_hits_per_state(tmp_path):
    pids = [f"sst_{i:03d}" for i in range(6)]
    pool = [{"id": p, "problem": f"problem {i}", "answer": str(100 + i), "source_row": i} for i, p in enumerate(pids)]
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    _fake_data_dir(tmp_path, "data", pids)
    out = tmp_path / "perturb"
    script = str(_RL / "scripts/digestion_perturb.py")
    subprocess.run(
        [
            sys.executable,
            script,
            "build",
            "--pool",
            str(tmp_path / "pool.json"),
            "--data_dirs",
            str(tmp_path / "data"),
            "--out_dir",
            str(out),
            "--parts",
            "1",
        ],
        check=True,
        capture_output=True,
    )
    idx = json.loads((out / "index.json").read_text())
    files = json.loads((out / "manifest.json").read_text())["files"]
    n = 2
    for cond in V.CONDITIONS:
        cell = tmp_path / "cells" / f"{cond}_p0"
        cell.mkdir(parents=True, exist_ok=True)
        fm = files[f"{cond}_p0"]
        (cell / "run_manifest.json").write_text(
            json.dumps(
                {
                    "identity": {
                        "dataset": {"sha256": fm["dataset_sha256"]},
                        "start_context": {"sidecar": {"sha256": fm["sidecar_sha256"]}} if fm["sidecar_sha256"] else {},
                        "spec": {"behavior_id": "b1_4985d0ed"},
                        "model": {"root_model": "/m/init"},
                        "generation": {"n": n, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "seed": 42},
                    }
                }
            )
        )
        with open(cell / f"{cond}_p0.l1_3step.jsonl", "w") as f:
            for rid, ix in idx.items():
                if ix["condition"] != cond:
                    continue
                # rollout 0 answers the gold, rollout 1 the WRONG digest's answer (as "\frac{2x}{2}"-free text)
                for r, ans in ((0, ix["gold"]), (1, ix["wrong"])):
                    f.write(
                        json.dumps(
                            {
                                "problem_id": rid,
                                "rollout_id": r,
                                "reward": float(ans == ix["gold"]),
                                "root": {"messages": [{"role": "assistant", "content": f"so \\boxed{{{ans}}}"}]},
                            }
                        )
                        + "\n"
                    )
    res = subprocess.run(
        [
            sys.executable,
            script,
            "score",
            "--out_dir",
            str(out),
            "--cells",
            str(tmp_path / "cells"),
            "--n",
            str(n),
            "--reps",
            "200",
            "--json",
            str(tmp_path / "s.json"),
            "--states",
            str(tmp_path / "states.jsonl"),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    s = json.loads((tmp_path / "s.json").read_text())
    for cond, c in s["conditions"].items():
        assert c["acc"]["point"] == 0.5 and c["hit_wrong"]["point"] == 0.5 and c["informative_states"] == 1.0
    assert s["contrasts"]["swap/right      R_swap-R_orig (acc)"]["point"] == 0.0
    states = [json.loads(line) for line in open(tmp_path / "states.jsonl")]
    assert len(states) == len(idx) and all(
        st["n"] == 2 and st["correct"] == 1 and st["hit_wrong"] == 1 for st in states
    )
    assert len({tuple(sorted(st)) for st in states}) == 1  # one schema on every row
    assert all((st["t0_states_digest_answer"] is None) == (st["stated"] is None) for st in states)

    def rescore():
        r = subprocess.run(
            [
                sys.executable,
                script,
                "score",
                "--out_dir",
                str(out),
                "--cells",
                str(tmp_path / "cells"),
                "--n",
                str(n),
                "--json",
                str(tmp_path / "s2.json"),
                "--states",
                str(tmp_path / "st2.jsonl"),
            ],
            capture_output=True,
            text=True,
        )
        return r.returncode, r.stderr + r.stdout

    # a cell run on a DIFFERENT sidecar than this build's must fail closed
    rm = tmp_path / "cells" / "R_swap_p0" / "run_manifest.json"
    good = rm.read_text()
    rm.write_text(good.replace(files["R_swap_p0"]["sidecar_sha256"], "0" * 64))
    rc, msg = rescore()
    assert rc != 0 and "sidecar sha256" in msg
    rm.write_text(good)
    # a duplicated rollout, or a missing one, must fail closed, not be scored on other samples
    cell = tmp_path / "cells" / "W_mask_p0" / "W_mask_p0.l1_3step.jsonl"
    lines = cell.read_text().splitlines(keepends=True)
    cell.write_text("".join(lines + lines[:1]))
    rc, msg = rescore()
    assert rc != 0 and "once each" in msg
    cell.write_text("".join(lines[:-1]))
    rc, msg = rescore()
    assert rc != 0 and "once each" in msg
    cell.write_text("".join(lines))
    # a SUBSET pass (the train-sampling recoverability cells) scores with --conds, and only with it
    import shutil

    for c in ("R_corrupt", "W_swap"):
        shutil.rmtree(tmp_path / "cells" / f"{c}_p0")
    rc, msg = rescore()
    assert rc != 0
    r = subprocess.run(
        [
            sys.executable,
            script,
            "score",
            "--out_dir",
            str(out),
            "--cells",
            str(tmp_path / "cells"),
            "--n",
            str(n),
            "--reps",
            "200",
            "--json",
            str(tmp_path / "s3.json"),
            "--states",
            str(tmp_path / "st3.jsonl"),
            "--conds",
            "none R_orig R_mask R_swap W_orig W_mask",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    s3 = json.loads((tmp_path / "s3.json").read_text())
    assert set(s3["conditions"]) == {"none", "R_orig", "R_mask", "R_swap", "W_orig", "W_mask"}
    assert s3["contrasts"]["corrupt/right   R_corrupt-R_orig (acc)"]["n_problems"] == 0
