"""The compiler's subagent templates must equal the shipped harness/prompts/*.txt, byte for byte.

Run (from src/):  python3 -m pytest tests/test_subagent_prompt_parity.py -q

WHY THIS FILE EXISTS
--------------------
The subagent solve and report turns reach a model by two independent routes:

  * `meta_harness/runner.py` sends `compiled.subagent_solve_template` and
    `compiled.subagent_report_prompt` -- string literals in `compiler.py`.
  * `rl/delegation_agent_loop.py` reads `harness/prompts/subagent_{solve,report}_prompt.txt` from
    disk, and an eval can pass those same files to `generate_meta.py --subagent_{solve,report}_prompt_path`.

If the two drift, even by trailing spaces, the RL/eval route and the meta_harness collection route
send the subagent different bytes, which tokenize differently. `spec.behavior_id()` cannot catch it:
it recompiles via `compile_spec(self)`, so it reflects the literals and is blind to the .txt override
-- two runs, one passing the files and one not, get the SAME behavior_id while sending different bytes.

This test is deliberately byte-exact: a difference that looks cosmetic is still a different
token sequence, and `--subagent_*_prompt_path` exists precisely so an eval can be "training-matched",
which is only meaningful if the two sources agree in the first place.
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve()
META = HERE.parents[1] / "meta_harness"
STAGED = HERE.parents[1]
sys.path.insert(0, str(META))

import compiler  # noqa: E402
import library  # noqa: E402

PROMPT_DIR = STAGED / "harness/prompts"
SOLVE_TXT = PROMPT_DIR / "subagent_solve_prompt.txt"
REPORT_TXT = PROMPT_DIR / "subagent_report_prompt.txt"

# Every library spec, because the templates are documented as uniform across L1/L2/L3 and this is
# what makes that claim falsifiable rather than assumed.
ALL_SPECS = list(library.SPECS)


def _fmt(text):
    """Show trailing whitespace, which is the whole point and is invisible in a normal diff."""
    return "\n".join(f"{i:>3}| {line!r}" for i, line in enumerate(text.split("\n"), 1))


def test_shipped_prompt_files_have_no_trailing_whitespace():
    """Pin the absence of trailing spaces directly, for a clear failure message.

    Covers EVERY file in the directory, not just the subagent pair, so a stray space on a root-turn
    header such as `### PROBLEM ` is caught too.
    """
    for path in sorted(PROMPT_DIR.glob("*.txt")):
        offenders = [(i, line) for i, line in enumerate(path.read_text().split("\n"), 1) if line != line.rstrip()]
        assert not offenders, (
            f"{path.name} has trailing whitespace on line(s) {[i for i, _ in offenders]}: {[l for _, l in offenders]!r}"
        )


def test_compiler_emits_no_trailing_whitespace():
    """Pin the compiler side too, so parity cannot be restored by adding a space back here."""
    offenders = []
    for name in ALL_SPECS:
        for key, text in compiler.compile_spec(library.SPECS[name]).all_prompt_texts().items():
            offenders += [
                f"{name}/{key} line {i}: {line!r}"
                for i, line in enumerate(text.split("\n"), 1)
                if line != line.rstrip()
            ]
    assert not offenders, "compiled templates carry trailing whitespace:\n" + "\n".join(offenders)


def test_root_headers_are_the_same_literal_on_both_routes():
    """The root turns are not byte-identical across routes -- fixed.py's bodies are its own -- but the
    HEADERS must be, since that is the whole surface the two routes share.
    """
    search = (PROMPT_DIR / "root_search_prompt.txt").read_text().split("\n")[0]
    verify = (PROMPT_DIR / "root_verification_prompt.txt").read_text().split("\n")[0]
    assert search == "### PROBLEM", repr(search)
    assert verify == "### SUBAGENT RESULTS", repr(verify)

    # And the compiler must open its turns with those same bytes.
    compiled_heads = set()
    for name in ALL_SPECS:
        c = compiler.compile_spec(library.SPECS[name])
        for text in c.all_prompt_texts().values():
            head = text.split("\n")[0]
            if head.startswith("### PROBLEM") or head.startswith("### SUBAGENT RESULTS"):
                compiled_heads.add(head)
    stray = compiled_heads - {"### PROBLEM", "### SUBAGENT RESULTS"}
    assert not stray, f"compiler opens a root turn with unexpected bytes: {sorted(stray)!r}"


def test_compiler_subagent_templates_match_shipped_files():
    """Byte identity, on every spec, for both turns."""
    solve_txt = SOLVE_TXT.read_text()
    report_txt = REPORT_TXT.read_text()
    mismatches = []
    for name in ALL_SPECS:
        c = compiler.compile_spec(library.SPECS[name])
        if c.subagent_solve_template != solve_txt:
            mismatches.append(
                f"{name} solve\n--- compiler\n{_fmt(c.subagent_solve_template)}"
                f"\n--- {SOLVE_TXT.name}\n{_fmt(solve_txt)}"
            )
        if c.subagent_report_prompt != report_txt:
            mismatches.append(
                f"{name} report\n--- compiler\n{_fmt(c.subagent_report_prompt)}"
                f"\n--- {REPORT_TXT.name}\n{_fmt(report_txt)}"
            )
    assert not mismatches, (
        f"{len(mismatches)} subagent template(s) differ from the shipped files. The two routes would "
        f"send the subagent different bytes.\n\n" + "\n\n".join(mismatches)
    )


def test_solve_template_keeps_the_task_placeholder():
    """generate_meta.py rejects a solve prompt without `{task}`; keep the file loadable by that path."""
    assert "{task}" in SOLVE_TXT.read_text()


if __name__ == "__main__":
    for fn in (
        test_shipped_prompt_files_have_no_trailing_whitespace,
        test_compiler_emits_no_trailing_whitespace,
        test_root_headers_are_the_same_literal_on_both_routes,
        test_compiler_subagent_templates_match_shipped_files,
        test_solve_template_keeps_the_task_placeholder,
    ):
        fn()
        print(f"OK  {fn.__name__}")
    print(f"\nsubagent prompt parity OK across {len(ALL_SPECS)} specs")
