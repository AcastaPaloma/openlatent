# Kimodo Identity Lab — goal (set 2026-11-17, branch `kimodo-synthetic`)

Wrap Kimodo (nvidia/Kimodo-SOMA-RP-v1, text-to-motion diffusion) so synthetic people carry a **known, controllable
identity**, then use them to test the privacy obfuscators of `privharness`/`ppv` and to drive a live demo.

## Done means all of these exist and are checked

1. **Identity model** (`personas.py`, `body.py`): personas with four switchable identity channels — body (SOMA-X
   shape + bone lengths), style (prompt clause), habit (post-hoc kinematic signature), look (clothing colours).
2. **Generator on the A100** (`generate.py`): Kimodo motions for every (persona, action, take) with the persona's style,
   plus style-free motions; text embeddings cached to disk so the laptop can re-run Kimodo without Llama.
3. **Renderer** (`render.py`): CPU z-buffer rasteriser, fixed metric camera (height in pixels is a real cue), KTH-size
   frames 120x160 RGB, per-take nuisance (camera azimuth, light, backdrop) independent of identity.
4. **Synthetic KTH benchmark** (`build.py`): privharness datasets, utility = KTH's 6 actions, secret = identity;
   variants `full`, `body`, `style`, `habit`, `look`, `none` (none = control, identity must score at chance).
5. **Results**: privharness screen (+ evaluate on the shortlist) on the variants; a cue-attribution table
   "which identity channel survives which obfuscator"; compared with real KTH numbers in `results/harness/`.
6. **Demo** (`demo/`): local web page — pick a persona, pick/type a prompt, see the rendered clip next to each
   obfuscator, with a trained attacker's "who is this?" guess before vs after. Works offline from pre-generated
   content; live generation when the VM is up (or on the laptop CPU from cached embeddings, ~13 s/clip).

## Constraints

- Laptop storage: keep heavy things on the VM (Llama 16 GB, frames). Laptop holds code, motions (.npz, KB each),
  small previews, reports. Local caches used so far: ~/.cache/huggingface (SOMA-X ~0.8 GB, Kimodo 1.1 GB),
  scratchpad venv ~1 GB, scratchpad clones ~1.7 GB (delete when done).
- Llama-3-8B-Instruct is gated: the user's HF token got 403 (2026-11-17). Do not use an ungated mirror without asking.
- Long jobs run in tmux on the VM, resumable; the laptop can disconnect.
- Report bad results as prominently as good ones (PRODUCT.md principles).
