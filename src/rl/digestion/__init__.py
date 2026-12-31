"""Digestion training: teach the delegation policy to USE a digest of its own prior window.

pool     -- pooled avg@6 difficulty over the training pool + candidate priors + selection rules
build    -- the digestion training parquet/sidecar and the frozen-digest eval set
score    -- before/after endpoints (frozen-digest crossover, self-chain DiD) with paired bootstrap
perturb  -- counterfactual digest variants (mask, swap, corrupt) for the digest-trust diagnostic
recipe_b -- the recipe B training set: recoverable counterfactual states, stated answers in balanced pairs
redigest -- digest variants from another writer or prompt (inference only)

The walkthrough is tutorials/04_reasoning_from_digests.ipynb.
"""
