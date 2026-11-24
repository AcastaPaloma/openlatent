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
