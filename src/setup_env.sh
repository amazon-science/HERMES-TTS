#!/usr/bin/env bash
# Reproduce the verl 0.7.0 training environment from scratch.
#
# Two-part reproduction, because verl is a LOCAL editable clone (not a PyPI
# package) and the torch wheels come from a non-default CUDA index:
#   1) `requirements.lock.txt` — every transitive dep pinned exactly, with the
#      cu128 index URL embedded. This is the source of truth; edit it directly
#      to change a dependency.
#   2) this script — makes the uv venv, installs the lock, then editable-installs
#      the vendored third_party/verl on top (cloning upstream only if it is missing).
#
# Builds .venv_verl — the verl 0.7.0 GRPO-training env (transformers 4.57 / vllm 0.11 /
# torch 2.8; separate from .venv_unified which runs inference + Stage I on transformers 5.14).
# Reuses an existing .venv_verl unless FORCE=1; never re-clones over third_party/verl.
# Login-node safe (no GPU needed to install). Verify on GPU with
# a GPU smoke test through your scheduler afterwards.
#
# Usage:  cd src && bash setup_env.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

VERL_TAG="${VERL_TAG:-v0.7.0}"                 # the tag we validated against
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"

command -v uv >/dev/null || { echo "ERROR: uv not on PATH"; exit 1; }

# --- 1. vendored verl (cloned at the exact tag only if absent, git stripped) -
# verl lives at the repo root under third_party/, not inside src/, so the vendored
# boundary is visible to readers and to the linter.
VERL_DIR="$(cd "${HERE}/.." && pwd)/third_party/verl"
if [[ -d "${VERL_DIR}" ]]; then
    # NEVER re-clone over an existing tree, FORCE or not. third_party/verl is TRACKED and carries our
    # patches (third_party/verl/OUR_PATCHES.md lists them); a re-clone of upstream v0.7.0 would
    # silently revert every one of them, and delete the file that says what was lost. The vendored
    # directory IS the source of truth -- restore it with git, not with a clone.
    echo "third_party/verl present (tracked + patched); leaving as-is. Version: $(cat "${VERL_DIR}/verl/version/version" 2>/dev/null || echo '?')"
    if [[ -n "${FORCE:-}" ]]; then
        echo "  note: FORCE=1 recreates .venv_verl but does NOT touch third_party/verl."
    fi
else
    # Only reachable if the tracked tree is genuinely missing (e.g. a partial export).
    mkdir -p "$(dirname "${VERL_DIR}")"
    echo "Cloning verl ${VERL_TAG} (third_party/verl was absent) ..."
    git clone --depth 1 --branch "${VERL_TAG}" https://github.com/volcengine/verl.git "${VERL_DIR}"
    rm -rf "${VERL_DIR}/.git"    # vendor it: not a submodule
    echo "  WARNING: this is PRISTINE upstream. Our patches are not applied; see OUR_PATCHES.md in git."
fi

# --- 2. uv venv --------------------------------------------------------------
if [[ -d .venv_verl && -z "${FORCE:-}" ]]; then
    echo ".venv_verl exists; reusing (set FORCE=1 to recreate)."
else
    rm -rf .venv_verl
    uv venv --python "${PYTHON_VERSION}" .venv_verl
fi

# --- 3. install the fully-pinned lock, then editable verl on top -------------
# The lock embeds --index-url / --extra-index-url (cu128) via --emit-index-url,
# so no extra index flags are needed here. --index-strategy still required so
# the PyPI vllm and the torch cu128 index co-resolve.
echo "Installing from requirements.lock.txt ..."
uv pip install --python .venv_verl/bin/python --index-strategy unsafe-best-match \
    -r requirements.lock.txt

echo "Editable-installing verl[vllm,math] ..."
uv pip install --python .venv_verl/bin/python --no-deps -e "${VERL_DIR}[vllm,math]"

echo ""
echo "Done. Verify the versions:"
.venv_verl/bin/python - <<'PY'
import torch, vllm, transformers, tensordict, verl
print("verl", getattr(verl, "__version__", "?"), "| torch", torch.__version__,
      "| vllm", vllm.__version__, "| transformers", transformers.__version__,
      "| tensordict", tensordict.__version__)
PY
echo ""
echo "Next: run a GPU smoke test through your scheduler; never on a login node."
