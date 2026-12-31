"""Hash the prompt files a run will actually read.

`provenance.compiler_prompt_hash` in the curriculum artifact identifies the COMPILED per-turn
prompts. It does not identify the subagent solve/report templates, which the curriculum configs
point at the shared `harness/prompts/*.txt` on purpose and which the turn engine formats every
subagent turn from; nor `harness.system_prompt_path`; nor the three root templates. Editing any of
those changes what the model is trained on while leaving the artifact, its hash, and every config
leaf identical.

So the driver hashes every `harness.*_prompt_path` the config declares and refuses to start if one
cannot be read. Prompt text is behaviour here, and this is the only evidence that says which bytes
a given run saw.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from repo_paths import SRC_DIR

#: harness config keys ending in this are prompt files the rollout reads.
PROMPT_PATH_SUFFIX = "_prompt_path"


def _resolve(rel) -> Path | None:
    """Resolve a possibly-relative config path; the first existing candidate, else None.

    SRC_DIR comes FIRST and is `__file__`-derived, so the digest describes the checkout rather than
    wherever the process happened to start. The CWD is still tried second, because configs are written
    relative to `src/` and a caller may legitimately have chdir'd into a different checkout's tree.
    """
    p = Path(str(rel))
    if p.is_absolute():
        return p if p.is_file() else None
    cwd = Path.cwd()
    for root in (SRC_DIR, cwd, cwd / "src"):
        if (root / p).is_file():
            return root / p
    return None


def runtime_prompt_files(doc: dict) -> list[tuple[str, str | None, str | None]]:
    """[(config_key, configured_path, sha256_or_None), ...] for every harness.*_prompt_path.

    Sorted by config key. sha256 is None when the file cannot be resolved or read.
    """
    harness = doc.get("harness") or {}
    if not isinstance(harness, dict):
        return []
    out = []
    for key in sorted(harness):
        if not key.endswith(PROMPT_PATH_SUFFIX):
            continue
        val = harness.get(key)
        if val is None or str(val).strip() in ("", "null", "None"):
            out.append((key, val, None))
            continue
        cand = _resolve(val)
        sha = None
        if cand is not None:
            try:
                sha = hashlib.sha256(cand.read_bytes()).hexdigest()
            except OSError:
                sha = None
        out.append((key, str(val), sha))
    return out


def runtime_prompt_hash(doc: dict, files: list | None = None) -> str:
    """sha256 over {config key: sha256(file bytes)} for every declared prompt path.

    `<absent>` when the config declares none; `<unreadable>` when at least one cannot be read. Not a
    partial hash in that case: a digest over the readable subset would compare equal across runs that
    read different bytes, which is the failure this exists to catch.

    Pass `files` when the caller already has `runtime_prompt_files(doc)` -- the preflight prints the
    per-file digests and then the combined one, and re-deriving would read and hash every file twice.
    """
    files = runtime_prompt_files(doc) if files is None else files
    if not files:
        return "<absent>"
    if any(sha is None for _k, _p, sha in files):
        return "<unreadable>"
    payload = {k: sha for k, _p, sha in files}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
