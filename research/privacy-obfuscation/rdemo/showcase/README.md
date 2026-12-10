# Showcase: every method side by side

Upload a video (or pick a prepared one) and see it six ways, frame-synced, each with its measured scores on real KTH
people: the original, the motion map, the 2D stick figure, the standard stick pixelated (the harness's pick), the
view-free 3D stick, and the Kimodo re-performance (the release).

```bash
cd research/privacy-obfuscation
bash rdemo/demo/run_local.sh showcase.server        # laptop: http://localhost:8790 (models load in ~40 s)
```

On a GPU VM (see `rdemo/demo/VM_RUNBOOK.md` for the environment): `PYTHONPATH=. ~/percep/venv311/bin/python -m
rdemo.showcase.server`, then `ssh -N -L 8790:localhost:8790 <host>`.

| file | what |
|---|---|
| `methods.py` | the six methods, their measured scores and sources, and the fixed filters (scaled from 120 px) |
| `process.py` | one video -> six synced MP4s + `meta.json` (recognised action per 4 s window) + `canon.npz` |
| `samples.py` | builds the prepared clips: Pixabay stock footage (API key from `$PIXABAY_KEY` or `~/rdemo_local/pixabay.key`, never in the repo), KTH, synthetic Kimodo people |
| `server.py`, `index.html` | the page (standard library; 127.0.0.1 only; uploads stay on the machine) |

Data lives in `~/rdemo_local/showcase/` (`$RDEMO_SHOWCASE`): `samples/` (clips + `manifest.json` with credits),
`out/<id>/` (pre-computed), `jobs/<id>/` (uploads), `pixabay_cache/` (API responses, cached 24 h as Pixabay asks).
Rebuild everything:

```bash
bash rdemo/demo/run_local.sh showcase.samples ~/rdemo_local/showcase/samples
bash rdemo/demo/run_local.sh showcase.process --samples ~/rdemo_local/showcase/samples ~/rdemo_local/showcase/out --seconds 10
```

Honest limits shown on the page: the scores are measured on KTH, not on the clip shown; the six-action recogniser
learned from KTH's fixed side-on camera and often picks the wrong action on stock footage (the heading flags it);
the Kimodo score is provisional (KTH shared-motion bug); BDQ is left out (its trained weights were not kept).
Pixabay terms: every clip shows its author and a link to its Pixabay page.
