# Runbook: generating demo samples on a fresh GPU VM (for agents)

Written 2026-11-25, when the original VMs (A100 `150.136.88.221`, 4x A6000 `68.209.104.179`) were terminated.
Everything needed to restart lives on the user's laptop in `~/rdemo_local` (see `LOCAL.md`); the code is this repo,
branch `claude/robust-demo`. Read `rdemo/SUMMARY.md` (what the method is) and the last entries of `rdemo/JOURNAL.md`
(what was last true) before running anything.

## 0. Rules that still apply

- Ask the user before renting, downloading large datasets, or accepting any licence/gate. They rent the VM; you get
  `ubuntu@<ip>`. Ask which host to use; never assume the old IPs still exist.
- Never type, print or copy the user's Hugging Face token. If a gated download is needed, the user runs
  `huggingface-cli login` on the VM themselves. Check with `python -c "from huggingface_hub import whoami; print(whoami()['name'])"`
  on the SAME host you will download on (the last login landed on the wrong VM).
- The demo server binds 127.0.0.1 only; reach it through `ssh -N -L 8790:localhost:8790 ubuntu@<ip>`. Uploads stay on
  the VM under `~/demo_jobs/`.
- UCF-Crime: footage never leaves the VM; only aggregate numbers go anywhere. No UCF frames in samples.
- Never push the branch unless the user asks. Commit locally, log every result in `rdemo/JOURNAL.md`.
- Report bad results as prominently as good ones; never call the release "anonymous" ("against the attackers tried").

## 1. What "demo samples" means here

| Sample | What it is | Needs | Time on 1x A100 |
|---|---|---|---|
| A. Live demo | web page: upload a clip, get original / real-motion stick / release + attack table | env + models (section 3) | setup ~1 h; 1.5-2x real time per clip |
| B. Disguised clips (batch) | `original.mp4`, `stick_real.mp4`, `release.mp4` + `result.json` per input video | same as A | as A |
| C. Comparison videos | side by side (original, real stick, re-performance) + ghost overlay, with faithfulness metrics | A + the rd datasets (section 6) | KTH set ~3 h, synthetic set ~2 h, then minutes |

A and B need no datasets: only the models restored from `~/rdemo_local`. Start there; it is cheap.

## 2. Hardware

One NVIDIA GPU with >= 24 GB (the A100 40 GB used 3-20 GB), x86_64 Ubuntu 22.04, ~100 GB disk for A/B, ~300 GB if you
rebuild the datasets for C. Kimodo's foot-skate C++ module needs x86 (SSE/AVX). A second multi-GPU host only helps
for rendering and attack training (section 6), not for samples.

## 3. Restore the environment (from the laptop)

```bash
H=ubuntu@<new-ip>
cd research/privacy-obfuscation
bash kimodo_lab/sync.sh $H                       # code -> ~/openlatent/research/privacy-obfuscation
L=~/rdemo_local
ssh $H 'mkdir -p ~/klab ~/percep/ckpt ~/klab/rd/kth ~/.cache/huggingface/hub ~/.cache/torch/hub/checkpoints ~/.cache/rtmlib/hub/checkpoints'
rsync -a $L/src/kimodo $L/src/SOMA-X $H:klab/                       # exact sources the A100 ran
rsync -a $L/hf/ $H:.cache/huggingface/hub/                            # Kimodo, TMR, SOMA-X weights
rsync -a $L/torch/hub/checkpoints/depthpro2-b-*.pt $H:.cache/torch/hub/checkpoints/
rsync -a $L/torch/hub/checkpoints/*.onnx $H:.cache/rtmlib/hub/checkpoints/   # rtmlib YOLOX + RTMPose
rsync -a $L/ckpt/vp3d_coco.bin $H:percep/ckpt/
rsync -a $L/gen/ $H:klab/gen/                                         # text cache, personas, motions, TMR bank
rsync -a $L/models/recogniser_kthrec.pt $H:klab/rd/kth/
rsync -a $L/models/refiner*.pt $H:klab/rd/
```

Then on the VM build the one environment the demo uses (`~/percep/venv311`, Python 3.11: DepthPro2 needs >= 3.11):

```bash
ssh $H
sudo apt-get update -qq && sudo apt-get install -y -qq tmux cmake build-essential ffmpeg
python3 -m pip install -q --user uv && export PATH=$HOME/.local/bin:$PATH
cd ~/percep && uv venv -q --python 3.11 venv311 && . venv311/bin/activate
uv pip install -q torch==2.7.0 torchvision==0.22.0 numpy scipy scikit-learn safetensors huggingface_hub av pillow \
  opencv-python-headless "onnxruntime-gpu==1.22.0" rtmlib warp-lang trimesh usd-core "imageio[ffmpeg]" rtree cholespy pandas
uv pip install -q "git+https://github.com/apple-aiml-research/ml-depth-pro-2"
cd ~/klab && rm -rf kimodo/build && uv pip install -q --no-deps -e SOMA-X && uv pip install -q -e kimodo
python -c "import torch, kimodo, soma, depth_pro_2, rtmlib, onnxruntime as o; print(torch.cuda.is_available(), o.get_available_providers())"
```

`onnxruntime-gpu==1.22.0` is pinned on purpose: newer wheels target CUDA 13 and silently fall back to CPU for 2D pose
(10x slower). The check must list `CUDAExecutionProvider`.

Smoke test (should print about "12.0 s of video processed in 7 s (1.6x real time); actions [['boxing'], ...]"):

```bash
rsync -a ~/rdemo_local/clips/ $H:demo_clips/       # from the laptop: two 12 s held-out KTH clips
ssh $H 'cd ~/openlatent/research/privacy-obfuscation && PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.demo.pipeline ~/demo_clips/person01_boxing_d3.mp4 /tmp/smoke'
```

## 4. Sample A: the live demo

```bash
ssh $H 'cd ~/openlatent/research/privacy-obfuscation && tmux new -d -s demo "PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.demo.server > ~/demo_server.log 2>&1"'
ssh -N -L 8790:localhost:8790 $H &                  # laptop; then open http://localhost:8790
```

Models load for ~40 s after start (the first upload waits for them; that is locked). Open-vocabulary mode
(TMR over 203 prompts, experimental, ~36% among KTH's 6 on perceived motion): start the server with `RDEMO_OPEN=1`
and `TEXT_ENCODERS_DIR` pointing at a directory that does not exist, so TMR uses the cached prompt embeddings in
`~/klab/gen/text` instead of the 16 GB Llama-3 encoder.

Restarting: `tmux kill-session -t demo` and start again. Do NOT use `pkill -f rdemo.demo.server` inside an ssh
command: the pattern matches the ssh command line itself and kills your own shell (it happened twice).

## 5. Sample B: disguised clips in batch

```bash
cd ~/openlatent/research/privacy-obfuscation
for v in ~/demo_clips/*.mp4; do
  PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.demo.pipeline "$v" ~/demo_out/$(basename "$v" .mp4)
done
```

Any video works (read at 25 fps, short side 240, first 30 s). To cut test clips from KTH's decoded frames
(`~/work/data/kth/frames/<video>.npy`, see section 6), pipe `np.load(...)[:300]` through
`ffmpeg -f rawvideo -pix_fmt rgb24 -s 160x120 -r 25 -i - -c:v libx264 -pix_fmt yuv420p out.mp4` (grayscale: repeat to 3
channels first). Use held-out people (test split, e.g. person01-person0X per `ppv.kth.split(rows, "ilic")`).

Check each `result.json`: every window with a person should name the true action; `realtime_factor` ~1.5-2 on an
A100. A window with no tracked person renders black (expected when someone walks out of frame).

## 5b. Sample D: the all-methods showcase

`rdemo/showcase/` (README there): raw + motion map + 2D stick + standard stick pixelated + view-free 3D stick +
Kimodo, frame-synced, on prepared clips (Pixabay, KTH, synthetic) or an upload. On a VM run
`PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.showcase.server` after copying `~/rdemo_local/showcase/` up, or
rebuild samples with `rdemo.showcase.samples` (needs the user's Pixabay key in `$PIXABAY_KEY`; never commit it).

## 6. Sample C: comparison videos (needs the datasets)

`rdemo/compare_videos.py` draws, per held-out clip, a side-by-side video and a ghost overlay (the Kimodo
re-performance put back into the original camera), plus `metrics_<source>.json` (pelvis path distance, PA-MPJPE,
and the same-action / other-action reference errors). It needs an rd set and its re-performance arm.

**KTH (real people).** Download (official host, ~1 GB, ask first) and decode, then perceive every clip, train the
KTH recogniser and re-perform:

```bash
cd ~/openlatent/research/privacy-obfuscation
bash scripts/download_data.sh kth                               # -> ~/work/data/raw/kth
python3 -c "from ppv import kth; import os; kth.prepare(os.path.expanduser('~/work/data/raw/kth'), os.path.expanduser('~/work/data/kth'))"
PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.kth_real ~/work/data/kth ~/klab/rd/kth          # ~2 h, perceived joints
PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.recognise ~/klab/rd/kth --tag kthrec            # or reuse recogniser_kthrec.pt via --model
PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.resynth ~/klab/rd/kth --action pred --pred-tag kthrec
PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.compare_videos kth ~/klab/rd/kth ~/klab/rd/kth__resynth_pred_kthrec ~/klab/rd/compare \
    --ids person01_boxing_d3_s1,person01_walking_d4_s1
```

Shortcut: `~/rdemo_local/vm_backup/a100/rd/kth/extras/` already holds the perceived joints of every KTH clip and
`.../kth__resynth_pred_kthrec/motions/` the Kimodo motions, so with the decoded frames you can skip `kth_real` and
`resynth` for the clips they cover (copy them into `~/klab/rd/kth/extras` and the arm's `motions/`; `dataset.json`
and `scenes.json` are in the same backup folders).

KNOWN BUG (open): `resynth` keys motions by `{source}_m{k}` and KTH's source is the whole video, so the 4 segments of a
video share the motion of the first one. `compare_videos` refuses non-first segments; pick `_s1` clips (or fix the
key to the item id for non-multi-view sets and re-run the arm; see JOURNAL 2026-11-25 06:40).

**Synthetic (Kimodo people, any camera).** The persona motions are in `~/klab/gen/motions` (restored in section 3),
so no generation is needed, only rendering (CPU-heavy: `--workers` = cores):

```bash
cd ~/openlatent/research/privacy-obfuscation
PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.build ~/klab/gen ~/klab/rd --sets mv_random --workers 30
PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.recognise ~/klab/rd/mv_random                        # actions_pred_gt.json
PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.resynth ~/klab/rd/mv_random --action pred
PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.compare_videos synth ~/klab/rd/mv_random ~/klab/rd/mv_random__resynth_pred ~/klab/rd/compare
```

`compare_videos synth` picks one held-out take per action (walking, boxing, handwaving, running) from the most
non-side-on camera; it asserts that the inverse canonical transform recovers the real path (< 1 mm) and that the
true camera reprojects the renderer's 2D joints, so a failed assert means the data or transform is wrong, not noise.
Copy `~/klab/rd/compare/*` to `research/privacy-obfuscation/results/rdemo/compare/` and send the GIFs/MP4s.

Reference numbers to expect (2026-11-25): path 2-4 cm; pose 7-14 cm vs 7-13 cm for another person doing the same
action and 13-16 cm for a different action; all 6 clips recognised correctly.

## 7. Optional: GEM-X (better perception, 0.14x real time)

NVIDIA GEM-X raised open-vocabulary accuracy on KTH from 35.7% to 50.2% but is too slow for the live demo. It needs
its own venv (`~/gemx/.venv`, PyTorch 2.10, `onnxruntime-gpu==1.22.0`) and ~16 GB of weights (`nvidia/GEM-X`, public);
runner and benchmark: `rdemo/gemx_runner.py` (`bench`, `eval`), `rdemo.openvocab bench --joints gemx:<dir>`.
Use `--camera static` for KTH; synthetic clips fall back to static automatically.

## 8. Before the VM goes away

Copy back what cannot be cheaply rebuilt, then tell the user it is safe to terminate:

```bash
L=~/rdemo_local/vm_backup/$(date +%F)
INC="--include=*/ --include=*.json --include=*.log --include=*.csv --include=*.txt --include=*.md --exclude=*"
rsync -a --prune-empty-dirs $INC $H:klab/rd/ $L/rd/
rsync -a $H:'klab/rd/*.pt' $H:klab/rd/kth/recogniser_kthrec.pt $L/models/
rsync -a $H:klab/rd/compare $L/                      # samples
```

Never copy UCF-Crime frames. Kimodo motions (`*/motions/`, KB each) are worth keeping; rendered frames are not.

## 9. Pitfalls already paid for

1. `imageio` starts ffmpeg with a Python `preexec_fn`; in the threaded demo server that fork deadlocked every upload
   (fixed: `pipeline.write_video` pipes into ffmpeg directly). Do not reintroduce `imageio.mimwrite` in the server path.
2. `~` is not expanded inside comma-separated arguments (`--real ~/a,~/b`): use `$HOME`.
3. Long jobs: run in tmux, write outputs per item, make reruns skip finished items. Long video decodes must resize
   frames as they arrive (full-resolution 1080p frames took ~90 GB of RAM).
4. Kimodo prompts must already be in the text cache (`~/klab/gen/text`, 300 prompts: KTH 6, the 203-prompt bank,
   persona styles). A new sentence needs the LLM2Vec / Llama-3 encoder: `kimodo_lab/vm_setup.sh` builds `~/klab/te`
   from a hash-checked ungated mirror. The user approved that mirror once (2026-11-24); confirm again before use.
5. DepthPro2 and VideoPose3D are research-only licences; Kimodo and GEM-X weights allow commercial use.
