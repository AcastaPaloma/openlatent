#!/usr/bin/env bash
# Prepare a GPU VM for Kimodo Identity Lab. Idempotent.
#
#   ~/klab/venv      Kimodo + SOMA-X env (transformers 5.x), isolated (own torch: system site-packages clash with transformers 5)
#   system python    privharness / ppv env (transformers 4.51), via scripts/setup_vm.sh
#   ~/klab/te        local text-encoder tree for LLM2Vec, base weights from a byte-identical ungated
#                    Llama-3-8B-Instruct mirror (sha256 of every shard checked against meta-llama's LFS oids)
#
# Code arrives by rsync from the laptop to ~/openlatent/research/privacy-obfuscation (see sync.sh).
set -euo pipefail
W=~/klab
mkdir -p $W && cd $W
command -v tmux >/dev/null || { sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux; }
command -v cmake >/dev/null || { sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake build-essential; }
[ -d kimodo ] || git clone -q --depth 1 https://github.com/nv-tlabs/kimodo.git
[ -d SOMA-X ] || git clone -q --depth 1 https://github.com/NVlabs/SOMA-X.git
[ -d venv ] || python3 -m venv venv
. venv/bin/activate
pip install -q -U pip && pip install -q torch==2.7.0 numpy scikit-learn pandas
pip install -q --no-deps -e SOMA-X
pip install -q warp-lang trimesh usd-core scipy "imageio[ffmpeg]" Pillow rtree cholespy
pip install -q -e kimodo
python -c "import torch, kimodo, soma; print('kimodo env ok', torch.__version__, torch.cuda.is_available())"

# text encoder tree: $TE/McGill-NLP/<adapters> with base_model_name_or_path rewritten to the local base.
# KLAB_TE=0 skips it: Kimodo then runs only on prompts already in a text-embedding cache (generate.CachedText).
if [ "${KLAB_TE:-1}" = 0 ]; then echo "klab setup done (no text encoder): $(hostname)"; exit 0; fi
TE=$W/te
python - <<PY
import json, os, hashlib
from huggingface_hub import snapshot_download, HfApi
TE = "$TE"
base = os.path.join(TE, "meta-llama", "Meta-Llama-3-8B-Instruct")
want = {s.rfilename: s.lfs.sha256 for s in HfApi().model_info("unsloth/llama-3-8b-Instruct", files_metadata=True).siblings
        if s.rfilename.endswith(".safetensors")}
KNOWN = {"model-00001-of-00004.safetensors": "d8cf9c4d0dd972e1", "model-00002-of-00004.safetensors": "8d4782b4a69ef038",
         "model-00003-of-00004.safetensors": "3acdd690e65c24f4", "model-00004-of-00004.safetensors": "67e9ad31c8c32abf"}
assert all(want[k].startswith(v) for k, v in KNOWN.items()), "mirror hashes differ from meta-llama's"
snapshot_download("unsloth/llama-3-8b-Instruct", local_dir=base, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
for rid in ("McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp", "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"):
    d = os.path.join(TE, rid)
    snapshot_download(rid, local_dir=d)
    for fn in ("adapter_config.json", "config.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            c = json.load(open(p))
            # only the adapter's base path; config._name_or_path must stay "meta-llama/..." because LLM2Vec keys the
            # Llama-3 chat template on that exact string (prepare_for_tokenization)
            for k in ("base_model_name_or_path",):
                if c.get(k) == "meta-llama/Meta-Llama-3-8B-Instruct":
                    c[k] = base
                elif isinstance(c.get(k), str) and c[k].startswith("McGill-NLP/"):
                    c[k] = os.path.join(TE, c[k])
            json.dump(c, open(p, "w"), indent=1)
print("text encoder tree ready at", TE)
PY
echo "klab setup done: $(hostname)"
