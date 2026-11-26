# Running the robust demo on the laptop (no VMs)

On a new GPU VM instead, follow `VM_RUNBOOK.md`. For every method side by side on prepared clips, see
`rdemo/showcase/README.md` (`bash rdemo/demo/run_local.sh showcase.server`).

Everything the demo needs was copied off the A100 into `~/rdemo_local` (about 2.5 GB, outside the repo):

| folder | what | from |
|---|---|---|
| `venv/` | Python 3.11 env; rebuild with `bash rdemo/demo/setup_local.sh` | built locally |
| `src/kimodo`, `src/SOMA-X` | the exact Kimodo and SOMA-X sources the A100 ran (editable installs) | `~/klab/` |
| `hf/` | Hugging Face cache: Kimodo-SOMA-RP-v1, TMR-SOMA-RP-v1, SOMA-X | `~/.cache/huggingface/hub` |
| `torch/hub/checkpoints/` | DepthPro2-B, rtmlib YOLOX + RTMPose (ONNX) | `~/.cache/torch`, `~/.cache/rtmlib` |
| `ckpt/vp3d_coco.bin` | VideoPose3D 2D->3D lifter | `~/percep/ckpt` |
| `gen/` | Kimodo text-embedding cache, personas, TMR prompt bank | `~/klab/gen` |
| `models/` | `recogniser_kthrec.pt` (6 KTH actions), refiners (open mode) | `~/klab/rd` |
| `vm_backup/` | results, logs, benchmark JSONs, GEM-X joints, real 3D pairs from both VMs (no video frames) | both VMs |

## Run

```bash
cd research/privacy-obfuscation
bash rdemo/demo/run_local.sh            # then open http://localhost:8790 (RDEMO_PORT=8791 to change)
bash rdemo/demo/run_local.sh pipeline some_clip.mp4 /tmp/out   # one video, no web page
RDEMO_OPEN=1 bash rdemo/demo/run_local.sh                     # open-vocabulary actions (TMR)
```

`run_local.sh` sets `TORCH_HOME`, `HF_HUB_CACHE` (offline) and the `RDEMO_*` paths, so nothing is downloaded.
The device is picked automatically (CUDA, else Apple MPS, else CPU); override with `RDEMO_DEVICE=cpu` or
`RDEMO_KIMODO_DEVICE=cpu` if an op misbehaves on MPS (`PYTORCH_ENABLE_MPS_FALLBACK=1` is already set).

## Differences from the A100

- Speed (M5 Pro, 24 GB, measured 2026-11-25 on two 12 s KTH clips): 0.20-0.26x real time, i.e. ~50 s for 12 s of
  video, vs 1.6-2.0x on the A100. Per 4 s window: 2D pose ~9 s (rtmlib on CPU ONNX), DepthPro2 ~1.3 s (MPS), Kimodo
  ~8 s (CPU: it uses float64, which MPS lacks); the first window adds ~20 s of warm-up. Results match the A100
  (boxing / walking in every window with a person).
- Kimodo and TMR run on the CPU on a Mac (both use float64); perception runs on the Apple GPU.
- Open-vocabulary mode works offline: TMR loads with Kimodo's cached prompt embeddings in place of Llama-3
  (tested: 12 s in 55 s). Its picks are as noisy as on the A100 (35.7% among 6 on KTH).
- No Kimodo foot-skate cleanup: its C++ module (MotionCorrection) uses x86 SSE/AVX and does not build on Apple
  Silicon; the pipeline skips it automatically, so feet may slide slightly more.
- No new text prompts: Kimodo reads cached embeddings for the 6 KTH actions and the 203 open-vocabulary prompts.
  A new sentence needs the 16 GB Llama-3 text encoder, which was not copied (re-download from the mirror if needed).
- GEM-X is not included (A100-only, 0.14x real time even there).
