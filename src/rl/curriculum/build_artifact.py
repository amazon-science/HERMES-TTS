"""Offline builder: compile Hermes L3/L2/L1 specs -> a static prompt artifact for RL.

Why an artifact (not a runtime import): the meta_harness package uses BARE top-level imports
(`import strategies`, `import adapters`, `from spec import ...`) and has no `__init__.py`, so it
only resolves when meta_harness/ is on sys.path. Under verl, rollout runs inside remote Ray-actor
AgentLoop workers on other nodes with arbitrary CWDs — importing meta_harness there is fragile. So
we compile ONCE here (login node, deterministic, pure) and emit a committed JSON the RL harness
loads with a plain json.load (NO meta_harness import at rollout time).

What varies by level (the curriculum axis): only the PER-TURN template menu width. The system
prompt is SHARED across L1/L2/L3 (shared_menu_prompt=True) — asserted here and stored once, also
written to a sibling .txt so the AgentLoop's `system_prompt_path` can point at it directly.

RL-cleanliness overrides vs the named library specs (which all carry rolling_cache +
DigestSpec(enabled=True)):
  - start_context = "none"  -> first user turn is `### PROBLEM\n{problem}` (NOT a rolling-cache
    `### PRIOR WORK SUMMARY\n{previous_attempts}` block, which would leave a dangling
    {previous_attempts} the single-window RL harness never fills).
    The `_digest` variants instead use start_context="rolling_cache" ON PURPOSE, so their turn-0
    DOES carry `{previous_attempts}`; the RL harness must substitute it from a prior-work sidecar
    (default "(none provided)") or the placeholder leaks verbatim into the prompt.
  - digest disabled          -> single window (no post-episode digester pass; RL trains one window).
    start_context and digest are INDEPENDENT knobs: `_digest` variants keep DigestSpec(enabled=False)
    because RL never runs the digester; they only CONSUME a digest.
  - fanout (1,3)             -> matches the fixed harness max_search/verify_tasks=3.

Turn-shape families (the step-count axis):
  3-step (2 delegating + auto return): SV = [search, verify], SS = [search, search]
  4-step (3 delegating + auto return): [search]+{SS,SV,VS,VV}
Each (level, kinds, digest) -> one spec -> compiled to (system_prompt, [per-turn template + flags]).

DEDUP: at L1 the per-step menu is the FULL menu regardless of category, so all shape variants with
the same turn-count compile to byte-identical templates (rl_l1_4step_ss == _sv == _vs == _vv). We
keep one canonical spec per unique template signature WITHIN each level+variant, so
uniform-over-specs is not skewed and the artifact is minimal. Dedup is logged.

PROVENANCE, AND WHY IT IS KEYED ON PROMPT TEXT
The v1/v2 artifacts silently drifted from the compiler that eventually evaluated the models: an
earlier builder resolved its compiler RELATIVE TO ITSELF, so it compiled from whichever checkout it
happened to sit in, with no diff and no error, and it hardcoded its version string so the version
never moved when the compiler did. Every v1 and v2 spec differs from the tracked compiler in prompt
BYTES.

>>> `spec_id` CANNOT detect that. It hashes HarnessSpec FIELDS only, so a pure prompt-TEXT edit in
    the compiler leaves every spec_id unchanged. A drift guard must key on compiled PROMPT TEXT. <<<

So this builder:
  1. takes an EXPLICIT `--meta-harness-dir` (default: the tracked meta_harness of the checkout this
     file lives in, computed explicitly and PRINTED on every run) and never resolves it implicitly;
  2. emits a `provenance` block whose primary identity field is `compiler_prompt_hash` — sha256 over
     the canonical JSON of every emitted spec's compiled prompt TEXTS, following the same recipe
     meta_harness uses for its own `behavior_id`;
  3. DERIVES `version` from that hash (`v3+<first10>`) so the version cannot lie;
  4. exposes `compute_compiler_prompt_hash(meta_harness_dir)` for the DRIVER to call at startup and
     compare against `artifact["provenance"]["compiler_prompt_hash"]`. meta_harness is imported
     LAZILY (inside functions), so this stays a driver-only dependency, never a rollout-worker one;
  5. NAMESPACES every emitted spec name with `rl_`. The artifact's `l2_3step_sv` is NOT the library's
     `l2_3step_sv` — same bare name, different harness (artifact = start_context none + digest off;
     library = rolling_cache + digest on) — so a join of train-side and eval-side results on the bare
     name would conflate two harnesses. The by_level / by_level_steps index values use the
     namespaced names too (keys stay "L2" / "L2:3" / "L2:3:digest").

DETERMINISM: `compiler_prompt_hash` is a pure function of the meta_harness source, so two runs give
the same hash. The artifact JSON BYTES are NOT byte-identical across runs (provenance records a
build timestamp and argv) — `compiler_prompt_hash` is the identity, not the file digest. Use
`--print-hash-only` to get the hash without writing anything.

Run (login node OK — pure Python, no GPU, no ray/torch):
  cd src && python3 rl/curriculum/build_artifact.py
  cd src && python3 rl/curriculum/build_artifact.py --print-hash-only
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BUILDER_VERSION = "3.0.0"
ARTIFACT_VERSION_PREFIX = "v3"

# The meta_harness source files whose bytes can change the compiled prompts. Hashed into provenance.
COMPILER_SOURCE_FILES = ("compiler.py", "library.py", "strategies.py", "spec.py", "adapters.py")

# The turn-shape families. Each entry is the list of DELEGATING step goals; _make_harness appends
# the final return turn automatically. Keys are the human labels used in the spec name.
SHAPE_FAMILIES = {
    3: {  # 2 delegating steps
        "sv": ["search", "verify"],
        "ss": ["search", "search"],
    },
    4: {  # 3 delegating steps: initial search + the SS/SV/VS/VV mid-pair (mirrors library L2 4-step)
        "ss": ["search", "search", "search"],
        "sv": ["search", "search", "verify"],
        "vs": ["search", "verify", "search"],
        "vv": ["search", "verify", "verify"],
    },
}

LEVELS = ("L3", "L2", "L1")

# Namespace prefix on every emitted spec name (see item 5 of the module docstring). The curriculum
# harness and the RL config must use these names.
NAME_PREFIX = "rl_"

_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")


# --------------------------------------------------------------------------- paths / provenance


def _repo_relative(p: Path) -> str:
    """`src/meta_harness` rather than `/home/whoever/checkout/src/meta_harness`, when it is inside the
    repo. Falls back to the absolute path for a `--meta-harness-dir` pointing somewhere else, because
    then the location IS the information."""
    p = Path(p).resolve()
    repo = Path(__file__).resolve().parents[3]
    try:
        return str(p.relative_to(repo))
    except ValueError:
        return str(p)


def default_meta_harness_dir() -> Path:
    """The tracked meta_harness of the checkout THIS FILE lives in.

    rl/curriculum/build_artifact.py -> parents[0]=curriculum, parents[1]=rl, parents[2]=src.
    This is still a file-relative default (there is no better one), but unlike the old builder it is
    (a) overridable with --meta-harness-dir, (b) PRINTED on every run, and (c) fingerprinted into the
    artifact's provenance, so a silent compiler swap is detectable after the fact.
    """
    return (Path(__file__).resolve().parents[2] / "meta_harness").resolve()


def default_out_path() -> Path:
    return Path(__file__).resolve().parent / "artifacts" / f"curriculum_prompts_{ARTIFACT_VERSION_PREFIX}.json"


def _canonical(obj: Any) -> str:
    """Canonical JSON: meta_harness's own `_canonical` recipe (sort_keys + tight separators), with
    ensure_ascii pinned EXPLICITLY so the digest cannot move if a future default changes. The prompts
    contain non-ASCII (the "1-3" en dash), so that flag is load-bearing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_provenance(meta_harness_dir: Path) -> Dict[str, Any]:
    """git commit + dirty flag of the meta_harness SOURCE. Tolerates every failure mode (not a repo,
    no git binary, detached, permission) by recording the error instead of raising."""

    def _run(*args: str) -> Optional[str]:
        try:
            out = subprocess.run(
                ("git", "-C", str(meta_harness_dir)) + args, capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError) as exc:  # no git binary, timeout, ...
            return f"__ERROR__{type(exc).__name__}: {exc}"
        if out.returncode != 0:
            return f"__ERROR__rc={out.returncode}: {(out.stderr or '').strip()[:200]}"
        return out.stdout

    info: Dict[str, Any] = {}
    commit = _run("rev-parse", "HEAD")
    if commit is None or commit.startswith("__ERROR__"):
        info["commit"] = None
        info["error"] = commit
    else:
        info["commit"] = commit.strip()
    branch = _run("rev-parse", "--abbrev-ref", "HEAD")
    info["branch"] = None if (branch is None or branch.startswith("__ERROR__")) else branch.strip()
    # dirty flag scoped to meta_harness/ only: an edit anywhere else in the repo does not change
    # the compiled prompts, so it must not be reported as compiler dirt.
    porcelain = _run("status", "--porcelain", "--", ".")
    if porcelain is None or porcelain.startswith("__ERROR__"):
        info["dirty"] = None
        info.setdefault("error", porcelain)
    else:
        changed = [ln for ln in porcelain.splitlines() if ln.strip()]
        info["dirty"] = bool(changed)
        info["dirty_paths"] = sorted(ln[3:] for ln in changed)[:50]
    last = _run("log", "-1", "--format=%H %cI", "--", ".")
    info["last_commit_touching_meta_harness"] = None if (last is None or last.startswith("__ERROR__")) else last.strip()
    return info


# --------------------------------------------------------------------------- compilation


_META_MODULES = ("library", "compiler", "spec", "strategies", "adapters")


@contextlib.contextmanager
def _meta_harness_on_path(meta_harness_dir: Path):
    """Import meta_harness's bare-import modules from an EXPLICIT dir, then FULLY UNDO it.

    Lazy + scoped on purpose. meta_harness's module names are dangerously generic (`compiler`,
    `spec`, `library`, `adapters`, `strategies`), and the DRIVER calls
    compute_compiler_prompt_hash() inside a live verl process. Leaving the dir on sys.path, or those
    names in sys.modules, could shadow an unrelated top-level module later in that process. So we
    restore both sys.path and sys.modules on exit — this function's only lasting effect is its
    return value.
    """
    meta_harness_dir = Path(meta_harness_dir).resolve()
    if not meta_harness_dir.is_dir():
        raise FileNotFoundError(f"--meta-harness-dir does not exist: {meta_harness_dir}")
    missing = [f for f in COMPILER_SOURCE_FILES if not (meta_harness_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{meta_harness_dir} is not a meta_harness checkout; missing {missing}")

    saved_path = list(sys.path)
    saved_mods = {m: sys.modules[m] for m in _META_MODULES if m in sys.modules}
    # Insert at the FRONT so this dir wins over any other checkout already on sys.path, and drop
    # stale copies so a second call with a DIFFERENT dir really recompiles from that dir (otherwise
    # sys.modules would silently serve the first one).
    sys.path.insert(0, str(meta_harness_dir))
    for mod in _META_MODULES:
        sys.modules.pop(mod, None)
    try:
        import compiler as _comp  # noqa: E402
        import library as _lib  # noqa: E402
        import spec as _spec  # noqa: E402

        yield _lib, _comp, _spec
    finally:
        sys.path[:] = saved_path
        for mod in _META_MODULES:
            sys.modules.pop(mod, None)
        sys.modules.update(saved_mods)


def _spec_name(level: str, n_steps: int, tag: str, digest: bool) -> str:
    return f"{NAME_PREFIX}{level.lower()}_{n_steps}step_{tag}" + ("_digest" if digest else "")


def _build_spec(_lib, _spec, level: str, kinds: List[str], name: str, *, digest: bool, declare: bool = True):
    """Build a single-window RL spec, reusing library._make_harness.

    Two start-context variants (the `has_digest` axis; the digester PASS stays OFF for both — the
    single-window RL harness never runs the post-episode digest pass):
      digest=False -> start_context "none":  turn-0 = `### PROBLEM\n{problem}`.
      digest=True  -> start_context "rolling_cache": turn-0 ALSO carries
                      `### PRIOR WORK SUMMARY\n{previous_attempts}`, filled at
                      rollout time from the prior-work sidecar. `{previous_attempts}` is a
                      placeholder the RL harness's plan() MUST substitute (default
                      "(none provided)") — else it leaks verbatim into the prompt.
    Both keep DigestSpec(enabled=False).
    """
    spec = _lib._make_harness(name, level, kinds, depth=1, fanout=(1, 3), notes=f"curriculum {name}")
    kind = "rolling_cache" if digest else "none"
    fields = dict(
        start_context=_spec.StartContextSpec(kind=kind),
        digest=_spec.DigestSpec(enabled=False),
    )
    # NO-DECLARE. The declare prompt says "Choose ONE strategy ... state it on a line
    # STRATEGY: <name>", which CAPS the per-step behaviour count at one regardless of what the policy
    # learned -- so a diversity measurement under it measures the prompt. It also prints the canonical
    # strategy ids, which the trajectory judge hard-refuses. Only set when the field exists, so this
    # still builds against a meta_harness that predates the variant.
    if not declare and "declare_strategy" in {f.name for f in dataclasses.fields(spec)}:
        fields["declare_strategy"] = False
    return dataclasses.replace(spec, **fields)


def _compile_all(
    meta_harness_dir: Path, declare: bool = True
) -> Tuple[Dict[str, Any], List[Tuple[str, str]], str, Dict[str, Dict[str, str]]]:
    """Compile the full curriculum spec grid from ONE explicit meta_harness dir.

    Single source of truth shared by build_artifact() and compute_compiler_prompt_hash(), so the
    hash the driver recomputes is guaranteed to be the hash the builder stamped.

    Returns (specs, dedup_log, shared_system_prompt, prompt_texts_by_spec_name).
    """
    specs: Dict[str, Any] = {}
    prompt_texts: Dict[str, Dict[str, str]] = {}
    system_prompts = set()
    dedup_log: List[Tuple[str, str]] = []

    with _meta_harness_on_path(meta_harness_dir) as (_lib, _comp, _spec):
        # Build BOTH start-context variants of every spec (no-digest + digest). The digest variants
        # get a `_digest` name suffix and has_digest=True; the sampler filters on the phase flag.
        for digest in (False, True):
            for level in LEVELS:
                seen_sig: Dict[Tuple[str, ...], str] = {}  # template signature -> first name kept
                for n_steps, family in SHAPE_FAMILIES.items():
                    for tag, kinds in family.items():
                        name = _spec_name(level, n_steps, tag, digest)
                        spec = _build_spec(_lib, _spec, level, kinds, name, digest=digest, declare=declare)
                        compiled = _comp.compile_spec(spec)
                        system_prompts.add(compiled.system_prompt)

                        turns = []
                        for ct in compiled.scheduled_turns:
                            turns.append(
                                {
                                    "label": ct.label,  # search|verify|open|report (bookkeeping)
                                    "kind": ct.kind,  # first | continue
                                    "action": ct.action,  # delegate | return
                                    "answering": ct.answering,  # graded-turn intent
                                    "max_tasks": ct.max_tasks,  # 3 for delegate, 0 for return
                                    "template": ct.template,  # {problem}(+{previous_attempts}) / {subagent_results}
                                    # every {placeholder} the harness must fill in this template; a name
                                    # the harness does not substitute leaks verbatim into the prompt.
                                    "placeholders": sorted(set(_PLACEHOLDER_RE.findall(ct.template))),
                                }
                            )
                        sig = tuple(t["template"] for t in turns)
                        if sig in seen_sig:
                            dedup_log.append((name, seen_sig[sig]))
                            continue  # identical templates (L1 shape variants) -> keep only first
                        seen_sig[sig] = name
                        specs[name] = {
                            "level": level,
                            "n_steps": n_steps,
                            "shape_tag": tag,
                            "has_digest": digest,
                            # spec_id: historical/human id. Hashes spec FIELDS ONLY, so it is BLIND
                            # to prompt-text drift -- never use it as a drift guard.
                            "spec_id": compiled.spec_id,
                            # behavior_id: versioned id that DOES include the compiled prompt texts;
                            # the per-spec counterpart of compiler_prompt_hash. Absent on older
                            # compilers; tolerated so auditing an old checkout reports a hash.
                            "behavior_id": (spec.behavior_id() if hasattr(spec, "behavior_id") else None),
                            "start_context_kind": spec.start_context.kind,
                            "digest_pass_enabled": bool(spec.digest.enabled),  # always False for RL
                            "library_spec_name": name[len(NAME_PREFIX) :],  # provenance ONLY --
                            # NOT the same harness as library.SPECS[library_spec_name]; see docstring.
                            "turns": turns,
                        }
                        prompt_texts[name] = dict(compiled.all_prompt_texts())

    # The whole point of the ladder: ONE system prompt shared across L1/L2/L3 AND both digest
    # variants. start_context does not change the system prompt -- the compiler builds the context
    # block in a separate function.
    assert len(system_prompts) == 1, (
        f"expected ONE shared system prompt across all levels/digest-variants, got "
        f"{len(system_prompts)}; the shared_menu_prompt invariant is broken — investigate."
    )
    return specs, dedup_log, system_prompts.pop(), prompt_texts


def _prompt_hash_from_texts(prompt_texts: Dict[str, Dict[str, str]]) -> str:
    """sha256 over the canonical JSON of {emitted_spec_name: sorted([[key, text], ...])}.

    Keyed on PROMPT TEXT — the only thing that detects compiler drift (spec_id is blind to it).
    Recipe mirrors meta_harness's own `behavior_id`, built from `compiled.all_prompt_texts()` through
    the same `_canonical` + sha256 pair. Sorting the (key, text) pairs makes the digest independent
    of dict insertion order.
    """
    payload = {name: sorted(texts.items()) for name, texts in prompt_texts.items()}
    return _sha256_str(_canonical(payload))


def compute_compiler_prompt_hash(meta_harness_dir, declare: bool = True) -> str:
    """DRIVER-FACING drift guard: the compiler_prompt_hash a fresh build from `meta_harness_dir`
    would stamp.

    Call this once on the DRIVER (before Ray actors exist) and compare with
    `artifact["provenance"]["compiler_prompt_hash"]`; a mismatch means the model would be trained on
    prompts other than the ones the tracked compiler now produces.

    Imports meta_harness lazily, so this module stays importable — and this stays a DRIVER-ONLY
    dependency — in Ray rollout workers, which must keep loading the artifact with a plain json.load.
    """
    _specs, _dedup, _sysprompt, prompt_texts = _compile_all(Path(meta_harness_dir), declare=declare)
    return _prompt_hash_from_texts(prompt_texts)


# --------------------------------------------------------------------------- artifact assembly


def build_artifact(meta_harness_dir: Path, *, argv: Optional[List[str]] = None, declare: bool = True) -> dict:
    meta_harness_dir = Path(meta_harness_dir).resolve()
    specs, dedup_log, system_prompt, prompt_texts = _compile_all(meta_harness_dir, declare=declare)
    prompt_hash = _prompt_hash_from_texts(prompt_texts)

    # index of specs by level and by (level, n_steps[, digest]) for the schedule sampler.
    # by_level keeps NO-DIGEST names only (the plain L2/L1 surface the schedule phases name).
    by_level = {lv: sorted(n for n, s in specs.items() if s["level"] == lv and not s["has_digest"]) for lv in LEVELS}
    # by_level_steps has BOTH `L2:3` (no-digest) and `L2:3:digest` (digest) keys. Values are the
    # NAMESPACED (rl_-prefixed) names, same as by_level.
    by_level_steps: Dict[str, List[str]] = {}
    for lv in LEVELS:
        for n_steps in SHAPE_FAMILIES:
            for digest in (False, True):
                dsfx = ":digest" if digest else ""
                key = f"{lv}:{n_steps}{dsfx}"
                names = sorted(
                    n
                    for n, s in specs.items()
                    if s["level"] == lv and s["n_steps"] == n_steps and s["has_digest"] == digest
                )
                if names:
                    by_level_steps[key] = names

    provenance = {
        # ---- the identity field: keyed on compiled PROMPT TEXT, the only drift-sensitive digest ----
        "compiler_prompt_hash": prompt_hash,
        "compiler_prompt_hash_recipe": "sha256(json.dumps({emitted_spec_name: "
        "sorted(compiled.all_prompt_texts().items())}, sort_keys=True, separators=(',',':'), "
        "ensure_ascii=False)) over every emitted spec; mirrors the same digest in "
        "meta_harness/generate_meta.py. spec_id is BLIND to prompt-text drift "
        "(spec.py:175,181-196) and must never be used as the guard.",
        # The hash is a function of BOTH the compiler source and this flag, so a guard that
        # recomputes it has to know which variant was built. Recording it is what lets the driver
        # re-derive the same number instead of silently comparing the two variants of it.
        "declare_strategy": bool(declare),
        # ---- the compiler that produced it ----
        # Repo-relative when it sits inside this checkout, so a tracked artifact records no home
        # directory. Provenance only: the integrity guard is `compiler_prompt_hash` plus the per-file
        # sha256 below.
        "meta_harness_dir": _repo_relative(meta_harness_dir),
        "meta_harness_source_sha256": {f: _sha256_file(meta_harness_dir / f) for f in COMPILER_SOURCE_FILES},
        "meta_harness_git": _git_provenance(meta_harness_dir),
        # ---- the build ----
        "builder": "rl/curriculum/build_artifact.py",
        "builder_version": BUILDER_VERSION,
        "argv": list(sys.argv if argv is None else argv),
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        # ---- quick eyeball fields ----
        "n_specs": len(specs),
        "spec_names": sorted(specs),
        "system_prompt_sha256": _sha256_str(system_prompt),
        "system_prompt_chars": len(system_prompt),
        "name_prefix": NAME_PREFIX,
        "rl_overrides": {
            "start_context": "none | rolling_cache (_digest variants)",
            "digest_pass_enabled": False,
            "depth": 1,
            "fanout": [1, 3],
        },
        "determinism_note": "compiler_prompt_hash is a pure function of the meta_harness source and is stable "
        "across rebuilds. The artifact FILE bytes are not (built_at_utc/argv vary) -- compare "
        "compiler_prompt_hash, never the file digest.",
    }

    return {
        # Derived from the prompt hash, never hand-typed, so the version moves whenever the compiled
        # prompts do.
        "version": f"{ARTIFACT_VERSION_PREFIX}+{prompt_hash[:10]}",
        "note": "Compiled meta-harness L3/L2/L1 prompts for RL curriculum, with a has_digest axis "
        "({problem} vs {problem}+{previous_attempts} turn-0). Spec names are namespaced "
        "'rl_' and are NOT the identically-named library.SPECS harnesses (those carry "
        "rolling_cache + digest enabled). Built by rl/curriculum/build_artifact.py; "
        "do not hand-edit -- rebuild instead, and check provenance.compiler_prompt_hash.",
        "provenance": provenance,
        "system_prompt": system_prompt,
        "specs": specs,
        "by_level": by_level,
        "by_level_steps": by_level_steps,
        "dedup": [{"dropped": d, "same_as": k} for d, k in dedup_log],
    }


# --------------------------------------------------------------------------- CLI


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compile the meta-harness curriculum prompt artifact (v3, with provenance)."
    )
    ap.add_argument(
        "--meta-harness-dir",
        default=None,
        help="EXPLICIT meta_harness source dir to compile from. Default: the tracked "
        "meta_harness of this checkout (printed on every run).",
    )
    ap.add_argument("--out", default=None, help=f"output JSON path (default: {default_out_path()})")
    ap.add_argument(
        "--no-declare",
        action="store_true",
        help="compile the NO-DECLARE variant: no `STRATEGY:` line, no canonical "
        "ids in the menu, and the two single-instance strategies dropped.",
    )
    ap.add_argument(
        "--print-hash-only",
        action="store_true",
        help="compute and print compiler_prompt_hash, write nothing (determinism check / driver-side guard preview).",
    )
    args = ap.parse_args(argv)

    mh = Path(args.meta_harness_dir).resolve() if args.meta_harness_dir else default_meta_harness_dir()
    print(f"meta_harness_dir (resolved, explicit): {mh}")

    if args.print_hash_only:
        print(f"compiler_prompt_hash: {compute_compiler_prompt_hash(mh, declare=not args.no_declare)}")
        return 0

    art = build_artifact(
        mh, argv=(sys.argv if argv is None else ["build_artifact.py"] + list(argv)), declare=not args.no_declare
    )
    out = Path(args.out).resolve() if args.out else default_out_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(art, indent=2, ensure_ascii=False))
    # sibling .txt for the AgentLoop system_prompt_path
    sp_path = out.with_name(out.stem.replace("_prompts", "_system_prompt") + ".txt")
    sp_path.write_text(art["system_prompt"])

    prov = art["provenance"]
    n = len(art["specs"])
    n_digest = sum(1 for s in art["specs"].values() if s.get("has_digest"))
    print(f"version:              {art['version']}  (derived from compiler_prompt_hash)")
    print(f"compiler_prompt_hash: {prov['compiler_prompt_hash']}")
    git = prov["meta_harness_git"]
    print(f"meta_harness git:     commit={git.get('commit')} branch={git.get('branch')} dirty={git.get('dirty')}")
    for f, h in prov["meta_harness_source_sha256"].items():
        print(f"  sha256 {f:<14} {h}")
    print(
        f"wrote {out} : {n} unique specs ({n - n_digest} no-digest + {n_digest} digest) "
        f"across levels {list(art['by_level'])}"
    )
    for lv, names in art["by_level"].items():
        dnames = sorted(k for k, s in art["specs"].items() if s["level"] == lv and s.get("has_digest"))
        print(f"  {lv}: no-digest({len(names)})={names}")
        print(f"  {lv}: digest({len(dnames)})={dnames}")
    print(f"  by_level_steps keys: {sorted(art['by_level_steps'])}")
    if art["dedup"]:
        print(f"deduped {len(art['dedup'])} identical-template specs:")
        for d in art["dedup"]:
            print(f"    {d['dropped']} == {d['same_as']}")
    print(
        f"wrote {sp_path} : system_prompt {len(art['system_prompt'])} chars "
        f"(shared across levels), sha256 {prov['system_prompt_sha256']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
