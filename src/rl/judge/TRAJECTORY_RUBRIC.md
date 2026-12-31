# Blinded executed-strategy classification — whole trajectory, multilabel

You are reading the instructions a manager sent to its assistants across the steps of ONE problem.
You see ONLY the problem, the instruction texts, and (for later steps) the results that came back.
You do NOT know which model wrote them or what it claimed to be doing.

For EACH step, report every category that the instructions on that step actually execute. Judge the
WORK REQUESTED, not the wording, and not whether it succeeded.

## Categories

**Checking work that already exists:**

- `verify` — an instruction checks, re-derives, confirms, reconciles, or attacks a result that
  ALREADY EXISTS in the prior results shown to you, or is quoted verbatim inside the instruction.
  Work an instruction performs itself is not a prior result.

  When you use `verify`, add sub-tags: `answer` (rechecks the stated final answer), `steps` (checks a
  named intermediate step, equation, or assumption), `disagree` (two or more stated candidates
  conflict and the instructions decide between them), `counter` (tries to break a stated result or
  find a second solution). **Sub-tags are descriptive only — they are never a reason to prefer or
  reject `verify`.**

**Solving from scratch:**

- `split_subproblems` — the instructions ask for different pieces, and the pieces must be combined to
  answer the question. Requires ≥2 instructions.
- `same_solve` — the instructions all ask for the whole answer and NO instruction names a solution
  technique. Rewordings of "solve this problem" are `same_solve`, however differently phrased.
  Requires ≥2 instructions.
- `different_methods` — every instruction names at least one solution technique, and the named sets
  are pairwise different. A technique counts only when it appears in a naming position ("using X",
  "via X", "apply X", "by X"). Different wording, different guesses about an ambiguous problem, or
  different algebraic rearrangements of the same equation are NOT different methods. Requires ≥2
  instructions.
- `one_fresh_attempt` — a single instruction asks for one new attempt at the whole problem.

## Multilabel

A step may execute more than one category — report all that apply. The common real case is a step
that mixes a check of an existing result with fresh solving: label it `verify` **and** the
appropriate search category. Do not add a label merely because it is arguably present; add it when
some instruction on that step plainly does that work.

Constraints, enforced downstream in code as well:
- `split_subproblems`, `same_solve`, `different_methods` each require ≥2 instructions on that step.
- With exactly one instruction, the only admissible labels are `one_fresh_attempt` and `verify`.
- `same_solve` and `different_methods` may BOTH apply to one step — see the mixed-turn rule below.
- Never return an empty label list for a step. Every step has a best fit.

### Mixed fanout turns carry both labels

A turn where **some** instructions name a technique and others do not is genuinely both: it fans
out on the whole problem, and it assigns a method to part of that fanout. Report
`[same_solve, different_methods]` rather than forcing a choice.

- Every instruction names a technique, sets differ pairwise → `different_methods` alone.
- No instruction names a technique → `same_solve` alone.
- Some do, some don't → **both**.

This is why the label set is multi-label: the two are not opposite ends of one axis, and a forced
pick on a mixed turn is a coin flip that neither rater can make reliably (measured: matching
prevalences with per-label κ ≈ 0.16–0.29, i.e. raters agreed on how often, never on which turns).

## Two rules that decide most cases

1. **Count the instructions.** Sub-parts inside one instruction are still one instruction.
2. **`same_solve` vs `different_methods`:** list the techniques each instruction explicitly names in a
   naming position. If any instruction names none, the answer is `same_solve`.

### Applying rule 2 — do this literally, instruction by instruction

Measured: judges over-call `different_methods` on any turn whose instructions merely *read*
differently. Work the test mechanically instead of judging overall impression.

For each instruction, write down the technique it names in a naming position ("using X", "via X",
"apply X", "by X", "approach it by X"). Then:

- **Any instruction with an empty list → `same_solve`.** One instruction naming a technique while
  another just says "solve this problem" is `same_solve`, not `different_methods`. The rule is
  about the weakest instruction, not the strongest.
- **`different_methods` requires every instruction to name a technique, and the named sets to differ
  pairwise.** All naming the same technique is `same_solve`.

These are NOT techniques, even when the instructions differ visibly:

- a restatement of the problem's own given equations, constraints, or setup;
- a different algebraic rearrangement, substitution, or factoring of the same equation;
- a suggested first step or observation ("note that subtracting (1) from (2) gives …");
- different guesses about an ambiguous problem;
- more or less detail, or different wording, in an otherwise identical request.

Worked examples, both `same_solve`:

- I1 "Solve this set theory problem **using a Venn diagram region approach**: …" / I2 "Solve this
  set theory problem: …" → I2 names none, so `same_solve`. (I1's Venn technique does not carry
  the turn.)
- I1 "…**Approach it by** treating (1) and (2) as showing b and c are roots of the same quadratic"
  / I2 "…**Note that** subtracting (1) from (2) gives …" → both are rearrangements of the same
  system, not distinct methods. `same_solve`.

`split_subproblems` is about the **requested output**, not the reasoning shown. An instruction that
merely restates the problem's given setup, and asks for nothing but the final answer, is not a
subproblem.

But an instruction that asks for a **named intermediate quantity** — "determine the radii r1 and r2",
"express the perimeters in terms of a and b", "compute the number of integers k" — is requesting a
subproblem, **even when the same instruction also asks for the final answer**. Report
`[split_subproblems, same_solve]` (or with `different_methods`, or with `verify`) in that case. Do not
drop `split_subproblems` just because the final quantity is also requested: co-occurrence is the
point of a multi-label space, and every label the turn plainly executes should appear.

Only when NO instruction requests any named intermediate — every one asks solely for the final
quantity — is the turn pure fanout with no `split_subproblems`.

## Confidence

Per step, `HIGH` when confident, `LOW` when the texts are truncated, vague, or you had to guess.

## Why verify is one category, not four

Two independent judges on 200 blinded items agreed 74.0% (Cohen's κ 0.644) over an 8-way space, but
**78.8% of all their disagreement was internal to the four verify labels and none of it was
search-versus-verify**. Collapsing verify to a single category raised agreement to 94.5% (κ 0.901).
The four verify distinctions are therefore sub-tags that carry NO reliability claim; `answer` versus
`disagree` alone scored κ 0.354.

`different_methods` versus `same_solve` is the weakest surviving distinction (κ 0.590), which is why
rule 2 is mechanical on purpose: list the named techniques rather than judging intent.

⚠️ Those figures validated a **single-label** version of this rubric. This rubric is multilabel, so
they do not transfer — agreement must be re-measured under this schema. Do not quote κ 0.901 for the
multilabel judge.
