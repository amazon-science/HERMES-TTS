"""Hand-mark Olmo 3's chat template for assistant-only loss, and prove the marking is safe.

`masking.py` normally gets its assistant-token mask by asking TRL's `get_training_chat_template` to
inject `{% generation %}` markers into the released chat template. That works for Qwen3 and Gemma 3,
but for allenai/Olmo-3-7B-Instruct TRL raises `ValueError: The chat template is not
training-compatible ... patching is not supported for this template`, so the markers must be added
by hand -- and a misplaced marker silently trains on the wrong tokens.

Placement copies TRL's own patched templates rather than inventing a rule: the
`<|im_start|>assistant\\n` header is a prompt cue and stays OUTSIDE the generation block, while the
message content AND its turn terminator sit INSIDE it.

TRAP, preserved deliberately: Olmo's template terminates the LAST assistant message with `eos_token`
(`<|endoftext|>`, 100257) and every earlier one with `<|im_end|>\\n` (100265). Do NOT normalise that
asymmetry -- the released render must be reproduced byte-for-byte, so the marker simply wraps
whichever terminator the template chose. Both ids are in the model's generation_config eos list, so
inference stops correctly either way.

Two further template branches are inert for our data but asserted anyway: the default
function-calling system prompt (injected only when NO system message is present, and our root
trajectories always start with one), and `<functions>{{ tools | tojson }}</functions>` in the system
branch (transformers passes tools=None explicitly).

WHAT IS ASSERTED (script exits non-zero on any failure in 1-6)
  1. each anchor occurs EXACTLY once, so the insertion cannot land in the wrong branch
  2. the marked template's render is BYTE-IDENTICAL to the released one, for every audited record
     (markers must be pure metadata)
  3. the mask has exactly one span per assistant turn
  4. each span decodes to exactly (assistant content + that turn's terminator)
  5. no system/user token is inside the mask, verified by an INDEPENDENT offset-mapped tokenisation
  6. the default function-calling preamble never appears, and `<functions>` never leaks
  7. records over max_length 8192 are counted and reported, not failed

Usage:
  .venv_unified/bin/python sft/build_olmo3_training_tokenizer.py [--n 0] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from transformers import AutoTokenizer

# The revision is pinned because the marked template is diffed against that exact release; the cache it
# lives in is yours, so `--snapshot` points at it. The output defaults inside the tree so that this script,
# build_olmo3_model_dir.py and configs/olmo3_7b_it_mh4arm4.yaml chain without editing paths.
SNAPSHOT = Path(
    "~/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Instruct/snapshots/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
).expanduser()
DEFAULT_OUT = Path(__file__).resolve().parent / "outputs" / "olmo3" / "tok_training" / "Olmo-3-7B-Instruct"
RFT = Path(__file__).resolve().parent / "outputs" / "datasets" / "mh4_arm4_mixed_all" / "train_rft_root.jsonl"
MAX_LENGTH = 8192

# Exact anchors from the released chat_template.jinja. The embedded newlines are literal in the file.
ANCHOR_HEADER = "{%- elif message['role'] == 'assistant' -%}{{- '<|im_start|>assistant\n' -}}"
ANCHOR_TERMINATOR = "{%- if not loop.last -%}{{- '<|im_end|>' + '\n' -}}{%- else -%}{{- eos_token -}}{%- endif -%}"
GEN_OPEN = "{%- generation -%}"
GEN_CLOSE = "{%- endgeneration -%}"


def mark_template(src: str) -> str:
    if src.count(ANCHOR_HEADER) != 1:
        raise SystemExit(f"assistant-header anchor occurs {src.count(ANCHOR_HEADER)} times; expected 1")
    if src.count(ANCHOR_TERMINATOR) != 1:
        raise SystemExit(
            f"terminator anchor occurs {src.count(ANCHOR_TERMINATOR)} times; expected 1 "
            "(it must be the assistant branch's loop.last if/else, not a plain <|im_end|>)"
        )
    out = src.replace(ANCHOR_HEADER, ANCHOR_HEADER + GEN_OPEN, 1)
    out = out.replace(ANCHOR_TERMINATOR, ANCHOR_TERMINATOR + GEN_CLOSE, 1)
    if "generation" not in out:
        raise SystemExit("markers not inserted")
    return out


def spans_of(mask: list[int]) -> list[tuple[int, int]]:
    out, start = [], None
    for i, b in enumerate(mask):
        if b == 1 and start is None:
            start = i
        elif b != 1 and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="records to audit (0 = whole file)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--snapshot", type=Path, default=SNAPSHOT, help="released Olmo 3 snapshot in your HF cache")
    args = ap.parse_args()

    if not args.snapshot.is_dir():
        raise SystemExit(f"Olmo 3 snapshot missing: {args.snapshot} (pass --snapshot pointing at your HF cache)")
    released = (args.snapshot / "chat_template.jinja").read_text()
    marked = mark_template(released)
    print(
        f"released template {len(released)} chars -> marked {len(marked)} chars "
        f"(+{len(marked) - len(released)}, expected +{len(GEN_OPEN) + len(GEN_CLOSE)})"
    )
    assert len(marked) - len(released) == len(GEN_OPEN) + len(GEN_CLOSE), "unexpected size delta"

    # From the SNAPSHOT, not the bare Hub id: the template being diffed above comes from the pinned
    # revision, so the tokenizer it gets attached to has to come from the same one or the two halves of
    # this build can silently straddle two releases.
    ref = AutoTokenizer.from_pretrained(args.snapshot)  # released template
    tok = AutoTokenizer.from_pretrained(args.snapshot)  # to be marked
    tok.chat_template = marked

    records = []
    with RFT.open() as f:
        for i, line in enumerate(f):
            if args.n and i >= args.n:
                break
            records.append(json.loads(line))
    print(f"auditing {len(records)} records from {RFT}")

    n_render_ok = n_spans_ok = n_exact = n_clean = 0
    over = 0
    spans_total = 0
    failures: list[str] = []

    for idx, rec in enumerate(records):
        msgs = rec["messages"]
        a_texts = [m["content"] for m in msgs if m["role"] == "assistant"]

        # (2) byte-identical render
        r_ref = ref.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        r_new = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        if r_ref == r_new:
            n_render_ok += 1
        else:
            failures.append(f"row {idx}: MARKED RENDER DIFFERS from released")
            continue

        # (6) template hazards inert
        if "helpful function-calling AI assistant" in r_new or "<functions>" in r_new:
            failures.append(f"row {idx}: function-calling scaffolding leaked into the render")

        out = tok.apply_chat_template(
            msgs,
            tokenize=True,
            return_assistant_tokens_mask=True,
            return_dict=True,
            add_generation_prompt=False,
        )
        ids, mask = out["input_ids"], out.get("assistant_masks")
        if not mask or not any(mask):
            failures.append(f"row {idx}: EMPTY MASK -- markers not honoured")
            continue
        if len(ids) > MAX_LENGTH:
            over += 1

        sp = spans_of(mask)
        if len(sp) == len(a_texts):
            n_spans_ok += 1
        else:
            failures.append(f"row {idx}: {len(sp)} spans != {len(a_texts)} assistant turns")

        # (4) each span == content + that turn's terminator
        ok_exact = True
        for k, (s, e) in enumerate(sp):
            spans_total += 1
            got = tok.decode(ids[s:e], skip_special_tokens=False)
            if k >= len(a_texts):
                ok_exact = False
                break
            is_last_assistant = k == len(a_texts) - 1
            want = a_texts[k] + (ref.eos_token if is_last_assistant else "<|im_end|>\n")
            if got != want:
                ok_exact = False
                if len(failures) < 10:
                    failures.append(
                        f"row {idx} span {k}: decode != content+terminator; got tail {got[-40:]!r} "
                        f"want tail {want[-40:]!r}"
                    )
        if ok_exact:
            n_exact += 1

        # (5) INDEPENDENT check that no system/user token is inside the mask.
        #
        # An incremental prefix-delta construction does NOT work here: Olmo terminates the LAST
        # assistant message with eos_token and earlier ones with '<|im_end|>\n', so
        # render(msgs[:j+1]) is not prefixed by render(msgs[:j]) -- the prefix property genuinely
        # fails at every assistant turn. Instead, locate each assistant message's content in the
        # FULL render by character offset and map those characters to token indices via
        # return_offsets_mapping. This never consults return_assistant_tokens_mask.
        toks = ref(r_ref, add_special_tokens=False, return_offsets_mapping=True)
        if toks["input_ids"] != ids:
            failures.append(
                f"row {idx}: apply_chat_template ids != tokenize(render) ids; offset mapping would be misaligned"
            )
            continue
        offsets = toks["offset_mapping"]
        expected_char: list[tuple[int, int]] = []
        cursor = 0
        ok_locate = True
        for k, content in enumerate(a_texts):
            cs = r_ref.find(content, cursor)
            if cs < 0:
                failures.append(f"row {idx}: assistant content {k} not found in render")
                ok_locate = False
                break
            term = ref.eos_token if k == len(a_texts) - 1 else "<|im_end|>\n"
            ce = cs + len(content)
            if r_ref[ce : ce + len(term)] != term:
                failures.append(f"row {idx}: expected terminator {term!r} after assistant {k}")
                ok_locate = False
                break
            ce += len(term)
            expected_char.append((cs, ce))
            cursor = ce
        if not ok_locate:
            continue
        indep = set()
        for i_tok, (a, b) in enumerate(offsets):
            if b <= a:  # zero-width (special) token
                continue
            for cs, ce in expected_char:
                if a >= cs and b <= ce:
                    indep.add(i_tok)
                    break
        masked_positions = {i for i, m in enumerate(mask) if m == 1}
        extra = masked_positions - indep
        missing = indep - masked_positions
        if not extra and not missing:
            n_clean += 1
        else:
            if extra:
                lk = sorted(extra)[:8]
                failures.append(
                    f"row {idx}: {len(extra)} masked positions OUTSIDE assistant turns "
                    f"(e.g. {lk} -> {ref.decode([ids[i] for i in lk])!r})"
                )
            if missing:
                lk = sorted(missing)[:8]
                failures.append(
                    f"row {idx}: {len(missing)} assistant positions NOT masked "
                    f"(e.g. {lk} -> {ref.decode([ids[i] for i in lk])!r})"
                )

    n = len(records)
    print(f"\n  (2) render byte-identical to released : {n_render_ok}/{n}")
    print(f"  (3) spans == #assistant turns          : {n_spans_ok}/{n}")
    print(f"  (4) span == content + terminator       : {n_exact}/{n}  ({spans_total} spans)")
    print(f"  (5) mask == assistant turns EXACTLY (independent, offset-mapped): {n_clean}/{n}")
    print(f"  (7) over max_length {MAX_LENGTH}            : {over}/{n}")
    if failures:
        print(f"\n  FAILURES ({len(failures)}):")
        for f in failures[:12]:
            print(f"    {f}")
        raise SystemExit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        shutil.rmtree(args.out)
    tok.save_pretrained(args.out)
    (args.out / "MARKED_TEMPLATE_NOTE.md").write_text(
        "Olmo 3 chat template with hand-added {% generation %} markers for assistant-only loss.\n"
        "Built by sft/build_olmo3_training_tokenizer.py, which asserts the render is\n"
        "byte-identical to the released template and that the mask covers exactly the assistant\n"
        "content plus each turn's terminator (<|im_end|>\\n for A1..A(n-1), <|endoftext|> for An).\n"
        "TRL's get_training_chat_template refuses to patch this template, hence the manual marking.\n"
    )
    print(f"\nALL CHECKS PASSED -> wrote training tokenizer to {args.out}")


if __name__ == "__main__":
    main()
