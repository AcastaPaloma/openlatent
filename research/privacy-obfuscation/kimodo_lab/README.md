# Kimodo Identity Lab

Synthetic people with a **known, controllable identity**, animated by NVIDIA Kimodo
([Kimodo-SOMA-RP-v1](https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1)) on SOMA-X bodies, rendered as KTH-style video
and fed to `privharness`. Because every identity cue is put in by hand, a privacy result can be traced to the cue
that leaked, which no real dataset allows.

## Identity channels (`personas.py`)

| channel | what differs between people | where it is applied |
|---|---|---|
| body  | SOMA-X shape PCs (build, stature) + bone-length ratios (upper arm, forearm, shin, foot) | skinning |
| style | a manner clause appended to every Kimodo prompt ("stiffly, keeping the upper body rigid") | generation |
| habit | forward lean, head pitch, arm carriage, arm-swing gain, tempo | after generation, on joint rotations |
| look  | shirt / trousers / skin / hair colours | renderer |

`Persona.only(*channels)` sets every other channel to a value shared by everyone. Datasets `kimodo_<variant>` with
variant in `full, body, style, habit, look, none` hold people differing in all, one, or no channel (`none` is the
control: identity must score at chance).

## Pipeline

| step | where | file |
|---|---|---|
| personas (deterministic from a seed) | anywhere | `personas.py` |
| Kimodo motions, cached text embeddings | GPU (`~/klab/venv`) | `generate.py` |
| retarget + habits + tempo + SOMA-X skinning | CPU | `body.py` |
| z-buffer render, fixed metric camera, per-clip nuisance | CPU | `render.py`, `build.py` |
| privharness screen / search | GPU (system python) | `pipeline.sh` |
| small retrained attackers incl. oracle disguises | GPU | `attack.py`, `obfuscate.py` |
| results tables | laptop | `collect.py` -> `results/kimodo_lab/SUMMARY.md` |
| demo | laptop or GPU host | `demo/server.py` |

VM setup: `bash kimodo_lab/vm_setup.sh` (Kimodo + SOMA-X venv, text-encoder tree), code via `bash kimodo_lab/sync.sh user@gpu-host`
(or `KLAB_HOST=user@gpu-host`),
then `tmux new -d -s pipe "bash ~/openlatent/research/privacy-obfuscation/kimodo_lab/pipeline.sh"`.

The Llama-3-8B-Instruct base weights for Kimodo's LLM2Vec text encoder come from an ungated mirror whose four shards
have the same SHA-256 as `meta-llama/Meta-Llama-3-8B-Instruct` (checked in `vm_setup.sh`); the Llama 3 Community
License applies. LLM2Vec keys the Llama-3 chat template on `config._name_or_path`, so that field must stay
`meta-llama/Meta-Llama-3-8B-Instruct`.

## Demo

```bash
bash kimodo_lab/laptop_setup.sh                   # once: ~/.venvs/kimodo_lab (SOMA-X + Kimodo on CPU, no Llama)
. ~/.venvs/kimodo_lab/bin/activate
bash kimodo_lab/demo/fetch.sh                     # ~30 MB: held-out motions, text cache, attacker weights, results
python -m kimodo_lab.demo.server                   # offline, CPU
python -m kimodo_lab.demo.server --kimodo          # + new Kimodo samples of cached prompts on CPU (~13 s)
# on the GPU host, any typed prompt:  python -m kimodo_lab.demo.server --llm --no-open ; ssh -L 8780:localhost:8780 <vm>
```

Pick a person and an action; the clip is rendered with that person's identity, disguised eight ways (blur,
pixelate, motion map, oracle silhouette, stick figure, canonical stick figure on its own camera, canonical stick
figure on the true hips) and each disguise is attacked by a small retrained 3D CNN that names who it thinks it is.
Toggling a channel off re-renders the person without it. With `--kimodo`, "Re-synthesise" regenerates the clip
from its walking path alone on a neutral body (Kimodo as the anonymiser) and attacks that too.

## Explainer film

`results/kimodo_lab/kimodo_explainer.mp4` (75 s, 1080p): the nine experiments as one continuous 3D shot list, with
real Kimodo motions on SOMA-X bodies. Rebuild it (frames go to a scratch folder, ~25 min on an M-series laptop):

```bash
python -m kimodo_lab.film.bake kimodo_lab/demo/data <open_motions_dir> <cache>      # kimodo_lab env, ~10 s
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python kimodo_lab/film/film.py -- <cache> <frames> anim
ffmpeg -framerate 30 -i <frames>/f_%04d.jpg -c:v libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart out.mp4
```

`<open_motions_dir>` holds `00_cartwheel_0`, `01_pushups_0`, `02_salsa_0`, `03_jumpturn_0` from the open-prompt
generation and its `personas.json` (as `personas_open.json`). `film.py ... stills [frames]` renders half-res previews.

## Limits

- Synthetic identity is what we built in: four channels, 16 people. Real people also leak through faces, clothing
  texture and context; a disguise that wins here can still lose on real footage.
- Kimodo samples are diverse but not unlimited; "jogging" vs "running" overlap in speed across samples (as in KTH).
- The demo attackers are one family with one seed; the privharness reports are the reference numbers.
