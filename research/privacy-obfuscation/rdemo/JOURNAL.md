# Robust demo: journal

Newest last. Times UTC. Goal and definitions: `GOAL.md`.

## 2026-11-24 07:00: hosts set up, round 1 started
- A100 (150.136.88.221) and 4x A6000 (68.209.104.179): base env, Kimodo/SOMA-X venv (no Llama), KTH downloaded on
  the A6000 host.
- Kimodo generating 1,152 motions (16 strong-roster people x 6 KTH actions x 6 takes, styled + plain) from the cached
  prompt embeddings, ~94 s per 48.
- Local smoke test: multi-view and 3-person scenes render in 2-9 s per clip; the ground-truth view-free stick is
  identical across standard, random and novel cameras, as designed. Multi-person output uses one tile per person
  (a single canonical camera shrank people when someone walked far).

## 2026-11-24 07:12: perception pipeline runs end to end (smoke, 4 clips)
- `rdemo/perceive.py`: rtmlib 2D keypoints -> tracking -> VideoPose3D lifting -> DepthPro2 (B) keyframe clip depth
  -> floor plane -> world joints. DepthPro2 needs Python >= 3.11: perception venv is `~/percep/venv311` (uv).
- All 5 people found in the 4 smoke clips. PA-MPJPE 8 cm (low cameras) to 17 cm (high cameras): pose shape is fine.
- OPEN BUG 1: gravity from the floor plane is wrong (up error 34 deg at eye level, ~90 deg from high corners), so
  canonical-space error is 34-38 cm. Suspects: the renderer's "wall" is at infinity (no plane), the sign of the
  normal, the estimated focal length. A debug script (`~/percep/dbg_up.py`) was written but exited with an error.
- OPEN BUG 2: onnxruntime-gpu wants CUDA 13, so rtmlib runs on CPU (~40 s per clip). Fix: pin onnxruntime-gpu 1.22
  (CUDA 12) or use torchvision Keypoint R-CNN.
- `rdemo/traceattack.py` written (3D-joint attacker on canonical releases), not run yet.
