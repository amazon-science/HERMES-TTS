"""The vendored-verl identity check must ignore cosmetics and catch code.

`ray_bootstrap.assert_live_verl_is_vendored` (the comparison itself lives in `repo_paths`) refuses to
start a run when the verl that `import verl` resolves to is not the code under `third_party/verl`. It
compares programs, not bytes, and that choice needs pinning in both directions:

  * it must IGNORE comments and formatting, because the vendored tree carries per-file Apache-2.0
    modification notices that a sibling checkout of the same verl does not have, and refusing to start
    over a licence header would be absurd;
  * it must CATCH any change to what executes, because the entire point is the claim that the patches in
    `OUR_PATCHES.md` are the code that runs.

Without these, a later "simplification" back to a byte comparison (too strict) or to a file-count check
(too loose) would look fine.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))

from repo_paths import same_code as _same_code  # noqa: E402

BASE = "def f(x):\n    return x + 1\n"


def _pair(tmp_path, other: str):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text(BASE)
    b.write_text(other)
    return a, b


def test_identical_files_are_the_same(tmp_path):
    assert _same_code(*_pair(tmp_path, BASE))


def test_an_added_comment_is_not_a_change(tmp_path):
    """The Apache-2.0 §4(b) notices on the nine patched files are exactly this case."""
    assert _same_code(*_pair(tmp_path, "# Modified by Amazon.com, Inc. or its affiliates.\n" + BASE))


def test_reformatting_is_not_a_change(tmp_path):
    assert _same_code(*_pair(tmp_path, "def f( x ):\n\n    return  x  +  1\n"))


def test_a_changed_expression_is_caught(tmp_path):
    assert not _same_code(*_pair(tmp_path, "def f(x):\n    return x + 2\n"))


def test_an_added_statement_is_caught(tmp_path):
    assert not _same_code(*_pair(tmp_path, "def f(x):\n    print(x)\n    return x + 1\n"))


def test_a_rename_is_caught(tmp_path):
    assert not _same_code(*_pair(tmp_path, "def g(x):\n    return x + 1\n"))


def test_an_added_docstring_counts_as_a_change(tmp_path):
    """Deliberate: a docstring is an AST node, so it is part of the program. Only `#` comments are free."""
    assert not _same_code(*_pair(tmp_path, 'def f(x):\n    """doc"""\n    return x + 1\n'))


def test_unparseable_is_never_reported_as_the_same(tmp_path):
    """ "Could not tell" must not read as "identical" -- this underwrites a claim about what executes."""
    assert not _same_code(*_pair(tmp_path, "def f(x:\n"))


def test_a_missing_file_is_never_reported_as_the_same(tmp_path):
    a, b = _pair(tmp_path, BASE)
    b.unlink()
    assert not _same_code(a, b)


def test_the_nine_patched_files_all_carry_a_modification_notice():
    """Apache-2.0 §4(b): modified files must say they were modified. `OUR_PATCHES.md` lists them."""
    verl = Path(__file__).resolve().parents[2] / "third_party" / "verl"
    listed = [
        ln.split("`")[1]
        for ln in (verl / "OUR_PATCHES.md").read_text().splitlines()
        if ln.startswith("| `") and ".py" in ln
    ]
    assert len(listed) == 9, f"expected 9 patched files in OUR_PATCHES.md, found {len(listed)}"
    missing = [f for f in listed if "Modified by Amazon" not in (verl / f).read_text()]
    assert not missing, f"patched files without a §4(b) notice: {missing}"
