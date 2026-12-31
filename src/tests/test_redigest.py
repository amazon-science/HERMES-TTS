"""Unit tests for rl/digestion/redigest.py (digest-variant inputs and stats)."""

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "meta_harness"))

from digestion import redigest as RD  # noqa: E402


class _Tok:
    """Whitespace 'tokenizer' with a chat template that just concatenates the messages."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False):
        assert not enable_thinking
        return "\n".join(f"<{m['role']}> {m['content']}" for m in msgs) + "\n<assistant>"


def _record():
    return {
        "problem": "Find x.",
        "root": {
            "messages": [
                {"role": "system", "content": "ROOT SYSTEM ### RETURN layout " * 5},
                {"role": "user", "content": "### PROBLEM Find x."},
                {"role": "assistant", "content": "delegate"},
                {"role": "user", "content": "### SUBAGENT RESULTS x=3"},
                {"role": "assistant", "content": "### RETURN x=3 \\boxed{3}"},
            ]
        },
    }


def test_without_system_drops_only_system_and_does_not_mutate():
    rec = _record()
    out = RD.without_system(rec)
    assert [m["role"] for m in out["root"]["messages"]] == ["user", "assistant", "user", "assistant"]
    assert rec["root"]["messages"][0]["role"] == "system"  # the input record is untouched


def test_render_messages_fills_every_slot():
    msgs = RD.render_messages("PROB", "TRANS")
    assert msgs[0] == {"role": "system", "content": RD.DIGEST_V2["system"]}
    u = msgs[1]["content"]
    assert "PROB" in u and "TRANS" in u and RD.NO_PRIOR_WORK in u and "{" not in u.replace("\\boxed{", "")


def test_build_input_respects_whole_prompt_budget_and_strips_system():
    from chain import pack_transcript

    tok = _Tok()
    inp = RD.build_input(_record(), tok, pack_transcript, input_context_budget=10_000)
    assert "ROOT SYSTEM" not in inp["prompt"] and "[SYSTEM]" not in inp["prompt"]
    assert "### SUBAGENT RESULTS x=3" in inp["prompt"] and not inp["truncated_input"]
    tight = RD.build_input(
        _record(),
        tok,
        pack_transcript,
        input_context_budget=len(tok.apply_chat_template(RD.render_messages("Find x.", ""), tokenize=False).split())
        + 6,
    )
    assert (
        tight["prompt_tokens"]
        <= len(tok.apply_chat_template(RD.render_messages("Find x.", ""), tokenize=False).split()) + 6 + 8
    )  # + labels/sep
    assert tight["truncated_input"]


def test_request_seed_is_stable_and_key_specific():
    assert RD.request_seed("a#c0") == RD.request_seed("a#c0")
    assert RD.request_seed("a#c0") != RD.request_seed("a#c1")


def test_variant_stats_answer_preservation_and_format():
    def box(t):
        import re

        m = re.search(r"\\boxed\{([^}]*)\}", t)
        return m.group(1) if m else None

    v1 = {"k1": "### RETURN \\boxed{3}", "k2": "### RETURN \\boxed{5}", "k3": "### RETURN no box"}
    var = {"k1": "Answer: \\boxed{3}", "k2": "Answer: \\boxed{6}", "k3": "Answer: \\boxed{7}"}
    s = RD.variant_stats(var, v1, box)
    assert s["boxed"] == 1.0 and s["return_format"] == 0.0
    assert s["n_answer_compared"] == 2 and s["answer_same_as_v1_string"] == 0.5
    assert s["labeled"] == 0.0  # none has all four labeled lines


def test_gate_requires_every_check():
    full = "Approaches: a\nVerified: b\nDoubts: c\nAnswer: \\boxed{3} (confidence: high)"
    good = {"boxed": 1.0, "labeled": 0.95, "truncated_gen": 0.0, "over_word_cap": 0.0}
    assert RD.gate(good)["pass"]
    for k, bad in (("boxed", 0.9), ("labeled", 0.5), ("truncated_gen", 0.05), ("over_word_cap", 0.5)):
        assert not RD.gate({**good, k: bad})["pass"], k
    s = RD.variant_stats({"k": full}, {"k": "### RETURN \\boxed{3}"}, lambda t: "3")
    assert s["labeled"] == 1.0 and s["over_word_cap"] == 0.0


def _scaffolded_record():
    """A root conversation laid out like compiler.py's: context sections, then INSTRUCTIONS / OUTPUT skeleton."""
    return {
        "problem": "Find x.",
        "root": {
            "messages": [
                {"role": "system", "content": "ROOT SYSTEM: end with ### RETURN"},
                {"role": "user", "content": "### PROBLEM\nFind x.\n\n### INSTRUCTIONS\nDelegate.\n\n### TASKS\n<task>"},
                {"role": "assistant", "content": "TASK 1: solve for x"},
                {
                    "role": "user",
                    "content": "### SUBAGENT RESULTS\nx=3 \\boxed{3}\n\n### INSTRUCTIONS\nBegin your reply "
                    'with "### RETURN".\n\n### OUTPUT\n\n### RETURN\n\n\\boxed{<final answer>}',
                },
                {"role": "user", "content": "Reply now; start with ### RETURN."},
                {"role": "assistant", "content": "### RETURN\nBoth agree.\n\\boxed{3}"},
            ]
        },
    }


def test_strip_return_scaffold_keeps_content_drops_scaffold():
    rec = _scaffolded_record()
    out = RD.strip_return_scaffold(rec)
    msgs = out["root"]["messages"]
    text = "\n".join(m["content"] for m in msgs)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "user", "assistant"]
    assert RD.RETURN_MARKER not in text and "### INSTRUCTIONS" not in text and "### TASKS" not in text
    assert "### PROBLEM\nFind x." in text and "### SUBAGENT RESULTS\nx=3 \\boxed{3}" in text
    assert "TASK 1: solve for x" in text
    assert msgs[-1]["content"] == "(final report)\nBoth agree.\n\\boxed{3}"
    assert rec["root"]["messages"][-1]["content"].startswith("### RETURN")  # the input record is untouched


def test_strip_return_scaffold_fails_loud_on_inline_marker():
    rec = _scaffolded_record()
    rec["root"]["messages"][-1]["content"] = "### RETURN x=3 \\boxed{3}"  # marker not on its own line
    with pytest.raises(ValueError, match="RETURN marker survived"):
        RD.strip_return_scaffold(rec)


def test_v2_is_the_default_and_keeps_the_scaffold():
    from chain import pack_transcript

    assert RD.render_messages("P", "T") == RD.render_messages("P", "T", template="v2")
    assert RD.render_messages("P", "T")[0]["content"] == RD.DIGEST_V2["system"]
    v2 = RD.build_input(_scaffolded_record(), _Tok(), pack_transcript, input_context_budget=10_000)
    assert "### INSTRUCTIONS" in v2["prompt"] and "ROOT SYSTEM" not in v2["prompt"]


def test_v3_input_has_no_return_marker_anywhere():
    from chain import pack_transcript

    v3 = RD.build_input(_scaffolded_record(), _Tok(), pack_transcript, input_context_budget=10_000, template="v3")
    assert v3["messages"][0]["content"] == RD.DIGEST_V3["system"]
    assert RD.RETURN_MARKER not in v3["prompt"] and "### INSTRUCTIONS" not in v3["prompt"]
    assert "### SUBAGENT RESULTS" in v3["prompt"] and "(final report)" in v3["prompt"]


def test_variant_stats_v3_needs_the_confidence_line():
    v1 = {"k1": "### RETURN \\boxed{3}", "k2": "### RETURN \\boxed{5}"}
    five = "Approaches: a\nVerified: b\nDoubts: c\nConfidence: low\nAnswer: \\boxed{3}"
    four = "Approaches: a\nVerified: b\nDoubts: c\nAnswer: \\boxed{5}"
    var = {"k1": five, "k2": four}
    s3 = RD.variant_stats(var, v1, lambda t: t[-2], template="v3")
    s2 = RD.variant_stats(var, v1, lambda t: t[-2])
    assert s3["labeled"] == 0.5 and s2["labeled"] == 1.0  # the v2 four-label check is unchanged
    assert s3["confidence_stated"] == 0.5 and s2["confidence_stated"] == 0.5
    assert s3["confidence_low"] == 0.5 and s3["confidence_high"] == 0.0


def test_v3s_differs_from_v3_only_in_the_word_target():
    a, b = RD.DIGEST_V3["system"], RD.DIGEST_V3S["system"]
    assert a.replace("at most 100 words", "at most 80 words") == b and a != b
    assert RD.DIGEST_V3S["user"] == RD.DIGEST_V3["user"]
    assert RD.TRANSFORMS["v3s"] is RD.TRANSFORMS["v3"] and RD.LABELS_BY_TEMPLATE["v3s"] == RD.LABELS_BY_TEMPLATE["v3"]
    assert set(RD.TEMPLATES) == set(RD.TRANSFORMS) == set(RD.LABELS_BY_TEMPLATE)


def test_variant_stats_descriptive_format_checks():
    v1 = {"a": "\\boxed{1}", "b": "\\boxed{2}", "c": "\\boxed{3}", "d": "\\boxed{4}"}
    var = {
        "a": "Approaches: x\nVerified: y\nDoubts: z\nConfidence: High\nAnswer: \\boxed{1}",
        "b": "Approaches: x Verified: y Doubts: z Confidence: medium Answer: \\boxed{2}",  # one run-on line
        "c": "(final report)\nBoth agree.\n\\boxed{3}",
        "d": "[ROOT TURN 2]\n### ANSWER\n\\boxed{4}",
    }
    s = RD.variant_stats(var, v1, lambda t: t[-2], template="v3")
    assert s["labeled"] == 0.5 and s["labeled_strict"] == 0.25
    assert s["copied_layout"] == 0.5
    assert (s["confidence_high"], s["confidence_medium"], s["confidence_low"]) == (0.25, 0.25, 0.0)


def _dr():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl" / "scripts"))
    import digestion_redigest as DR

    return DR


def test_texts_record_their_inputs_template_and_a_resume_must_match(tmp_path):
    DR = _dr()
    v2_in, v3_in, out = tmp_path / "in2", tmp_path / "in3", tmp_path / "texts"
    v2_in.mkdir()
    v3_in.mkdir()
    (v2_in / "inputs_manifest.json").write_text(json.dumps({"input_budget": 1}))  # pre-v3 manifest: v2
    (v3_in / "inputs_manifest.json").write_text(json.dumps({"template_id": "v3"}))
    DR._bind_texts_to_inputs(v3_in, out)
    DR._bind_texts_to_inputs(v3_in, out)  # resuming from the same inputs is fine
    assert DR._template_of(out / "texts_manifest.json") == "v3"
    with pytest.raises(SystemExit, match="records other inputs"):
        DR._bind_texts_to_inputs(v2_in, out)
    assert DR._template_of(tmp_path / "missing.json") == "v2"


def test_assemble_gates_under_the_writers_template_only(tmp_path):
    DR = _dr()
    texts, vdir = tmp_path / "texts", tmp_path / "variant"
    texts.mkdir()
    vdir.mkdir()
    ns = lambda tpl: argparse.Namespace(name="x", texts=texts, variant_dir=vdir, writer="w", template=tpl)  # noqa: E731
    with pytest.raises(SystemExit, match="written from v2 inputs"):  # no texts manifest: v2 texts
        DR.cmd_assemble(ns("v3"))
    (texts / "texts_manifest.json").write_text(json.dumps({"template_id": "v3"}))
    with pytest.raises(SystemExit, match="written from v3 inputs"):  # v3 texts can't be gated on v2's labels
        DR.cmd_assemble(ns("v2"))
    stats = json.dumps({"variant": "x", "gate_pass": False})  # pre-v3 stats.json: gated as v2
    (vdir / "stats.json").write_text(stats)
    with pytest.raises(SystemExit, match="gated under another template"):
        DR.cmd_assemble(ns("v3"))
    assert (vdir / "stats.json").read_text() == stats and sorted(p.name for p in vdir.iterdir()) == ["stats.json"]


def test_inputs_refuses_to_overwrite(tmp_path):
    DR = _dr()
    (tmp_path / "inputs_hmmt_validation_v1.jsonl").write_text("")
    with pytest.raises(SystemExit, match="already holds inputs"):
        DR.cmd_inputs(argparse.Namespace(out=tmp_path, tokenizer=tmp_path / "no_tokenizer", template="v3"))
