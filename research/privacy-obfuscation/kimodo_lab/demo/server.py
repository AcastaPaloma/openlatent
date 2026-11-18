"""Identity Lab demo: pick a synthetic person and a motion, see it disguised, and watch an attacker try to name them.

    python -m kimodo_lab.demo.server [--data kimodo_lab/demo/data] [--port 8780] [--kimodo] [--llm]

Offline (default): pre-generated held-out motions (take 3) from the VM, rendered and attacked on the fly on CPU.
--kimodo: also load Kimodo on CPU for new samples of cached prompts (~13 s each at 50 steps, no Llama needed).
--llm:    also load the Llama-3 text encoder, so any typed prompt works (GPU host; port-forward the page).

Nothing here certifies privacy: attackers are one small 3D CNN per disguise trained on 3 takes of 16 people.
"""

import argparse
import hashlib
import io
import json
import os
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)


class Lab:
    def __init__(self, data, kimodo=False, llm=False, take=3):
        import torch

        from .. import build as Bd
        from .. import personas as P
        from ..attack import Tiny3D
        from ..generate import ACTIONS
        from ..obfuscate import CATALOGUE
        from ..prompts_extra import EXTRA
        torch.set_num_threads(max(1, os.cpu_count() // 2))
        self.data, self.take = data, take
        self.people = P.load(os.path.join(data, "personas.json"))
        self.actions = dict(ACTIONS)
        self.extra = dict(EXTRA)
        self.catalogue = CATALOGUE
        Bd._init()
        self.Bd = Bd
        self.body = Bd._BODY
        self.names = json.load(open(os.path.join(LAB, "joint_names.json")))
        self.models = {}
        mdir = os.path.join(data, "models")
        for view in CATALOGUE:
            for tgt, n in (("identity", len(self.people)), ("action", len(ACTIONS))):
                f = os.path.join(mdir, f"{view}_{tgt}.pt")
                if os.path.exists(f):
                    m = Tiny3D(n)
                    m.load_state_dict({k: v.float() for k, v in torch.load(f, map_location="cpu").items()})
                    self.models[(view, tgt)] = m.eval()
        self.models_rs = {}
        for tgt, n in (("identity", len(self.people)), ("action", len(ACTIONS))):
            f = os.path.join(data, "models_rs", f"raw_{tgt}.pt")
            if os.path.exists(f):
                m = Tiny3D(n)
                m.load_state_dict({k: v.float() for k, v in torch.load(f, map_location="cpu").items()})
                self.models_rs[tgt] = m.eval()
        self.results = {}
        for fn in ("attack_results.json", "screens.json"):
            p = os.path.join(data, fn)
            if os.path.exists(p):
                self.results[fn.split(".")[0]] = json.load(open(p))
        self.cache, self.sprites, self.thumbs, self._ctx = {}, {}, {}, {}
        self.lock = threading.Lock()
        self.kimodo = None
        if kimodo or llm:
            from ..generate import load_kimodo
            dev = "cuda:0" if (llm and torch.cuda.is_available()) else "cpu"
            self.kimodo, self.text = load_kimodo(os.path.join(data, "text"), device=dev, with_llm=llm)
            self.kimodo_device = dev

    # ------------------------------------------------------------------ state
    def state(self):
        cached = set()
        tdir = os.path.join(self.data, "text", "index.json")
        if os.path.exists(tdir):
            cached = set(json.load(open(tdir)).values())
        return dict(
            people=[p.card() for p in self.people],
            actions=[dict(key=k, phrase=v, kth=True) for k, v in self.actions.items()]
            + [dict(key=k, phrase=v, kth=False) for k, v in self.extra.items()],
            views=[dict(key=k, label=v[0], family=v[1], ready=(k, "identity") in self.models) for k, v in self.catalogue.items()],
            kimodo=None if self.kimodo is None else dict(device=self.kimodo_device, llm=self.text.inner is not None),
            cached_prompts=len(cached), results=self.results)

    # ------------------------------------------------------------------ motions
    def _motion_path(self, p, action, styled):
        kind = "styled" if styled else "plain"
        f = os.path.join(self.data, "motions", kind, f"{p.pid:02d}_{action}_{self.take}.npz")
        return f if os.path.exists(f) else None

    def _generate(self, prompt, seed, steps):
        import torch
        out_dir = os.path.join(self.data, "live")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, hashlib.sha256(f"{prompt}|{seed}|{steps}".encode()).hexdigest()[:16] + ".npz")
        if not os.path.exists(path):
            from ..generate import postprocess_available, save_motion
            torch.manual_seed(seed)
            out = self.kimodo([prompt], int(4.5 * 30), num_denoising_steps=steps, num_samples=1, post_processing=postprocess_available(),
                              return_numpy=True)
            save_motion(path, out, 0, dict(prompt=prompt, seed=seed, steps=steps))
        return path

    def phrase_prompt(self, p, phrase, styled):
        phrase = phrase.strip().rstrip(".")
        if phrase.lower().startswith("a person "):
            phrase = phrase[9:]
        return p.prompt(phrase) if styled else f"A person {phrase}."

    # ------------------------------------------------------------------ main
    def clip(self, pid, action=None, text=None, channels=("body", "style", "habit", "look"), seed=None):
        import torch
        import torch.nn.functional as F
        p0 = self.people[pid]
        channels = tuple(c for c in ("body", "style", "habit", "look") if c in channels)
        p = p0.only(*channels)
        styled = "style" in channels
        key = hashlib.sha256(json.dumps([pid, action, text, channels, seed]).encode()).hexdigest()[:16]
        if key in self.cache:
            return self.cache[key]
        t0 = time.time()
        phrase = text or self.actions.get(action) or self.extra.get(action)
        prompt = self.phrase_prompt(p, phrase, styled)
        mpath, source = None, None
        if seed is None and text is None and action in self.actions:
            mpath, source = self._motion_path(p0, action, styled), "pre-generated (held-out take)"
        if mpath is None:
            if self.kimodo is None:
                raise RuntimeError("This motion isn't pre-generated and Kimodo isn't loaded (start with --kimodo).")
            if self.text.inner is None and not self.text.has(prompt):
                raise RuntimeError("No cached text embedding for this prompt; typed prompts need --llm on a GPU host.")
            steps = 100 if self.kimodo_device.startswith("cuda") else 50
            mpath = self._generate(prompt, seed if seed is not None else 0, steps)
            source = f"Kimodo live ({self.kimodo_device}, {steps} steps, seed {seed or 0})"
        t_gen = time.time() - t0
        clip_id = f"p{pid:02d}_{action}_t{self.take}" if action in self.actions else f"p{pid:02d}_{key}"
        nz = self.Bd.nuisance(f"full:{clip_id}", action if action in self.actions else "walking")
        with self.lock:
            frames, ex = self.Bd.render_one(mpath, p, nz, return_extras=True)
        extras = dict(mask=(ex["mask"] * 255).astype(np.uint8), **{f"j2d_{k}": v for k, v in ex["joints2d"].items()})  # noqa
        t_render = time.time() - t0 - t_gen
        views = []
        a_idx = list(self.actions).index(action) if action in self.actions else None
        for name, (label, family, fn) in self.catalogue.items():
            o = fn(frames, extras, self.names)
            self.sprites[(key, name)] = _sprite(o)
            v = dict(key=name, label=label, family=family)
            self._attack(v, o, {t: self.models.get((name, t)) for t in ("identity", "action")}, pid, a_idx)
            views.append(v)
        self._ctx[key] = dict(mpath=mpath, persona=p, nz=nz, action=action, phrase=phrase, pid=pid)
        res = dict(key=key, pid=pid, action=action, prompt=prompt, channels=list(channels), source=source,
                   frames=int(frames.shape[0]), fps=25, views=views, chance=dict(who=1 / len(self.people), what=1 / 6),
                   timing=dict(motion=round(t_gen, 2), render=round(t_render, 2), total=round(time.time() - t0, 2)))
        self.cache[key] = res
        return res

    def _attack(self, v, frames, models, pid, a_idx):
        """Fill view dict `v` with the attackers' guesses on (T,H,W,3) uint8 frames."""
        import torch
        import torch.nn.functional as F
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        x = (F.interpolate(x, size=(60, 80), mode="area").round().clamp(0, 255) / 255).permute(1, 0, 2, 3)[None]
        span = x.shape[2] - 31 * 2
        for tgt, m in models.items():
            if m is None:
                continue
            with torch.no_grad():
                prob = sum(m(x[:, :, s:s + 64:2]).softmax(1)[0] for s in np.linspace(0, span - 1, 3).astype(int)) / 3
            prob = prob.numpy()
            order = np.argsort(-prob)[:3]
            if tgt == "identity":
                v["who"] = [dict(pid=int(i), name=self.people[i].name, p=float(prob[i])) for i in order]
                v["who_true"] = float(prob[pid])
                v["who_rank"] = int((prob > prob[pid]).sum()) + 1
            else:
                keys = list(self.actions)
                v["what"] = [dict(key=keys[i], p=float(prob[i])) for i in order]
                v["what_true"] = None if a_idx is None else float(prob[a_idx])

    def resynth(self, key):
        """Kimodo as the anonymiser on the current clip: keep path + hands, regenerate on a neutral body."""
        import torch

        from .. import body as B
        from .. import resynth as RS
        from ..generate import postprocess_available, save_motion
        if self.kimodo is None:
            raise RuntimeError("Re-synthesis needs Kimodo: start the server with --kimodo.")
        c = self._ctx[key]
        out_path = os.path.join(self.data, "live", f"rs_root_{key}.npz")
        t0 = time.time()
        if not os.path.exists(out_path):
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            m = B.load_motion(c["mpath"])
            with self.lock:
                loc, root = RS.observed(self.body, m, c["persona"])
            cs = RS.constraints(self.kimodo, loc, root, hands=False)  # path only: what the rs_root attackers saw
            torch.manual_seed(0)
            steps = 100 if self.kimodo_device.startswith("cuda") else 50
            out = self.kimodo([f"A person {c['phrase'].strip().rstrip('.')}."], len(root), constraint_lst=cs,
                              num_denoising_steps=steps, num_samples=1, post_processing=postprocess_available(),
                              return_numpy=True)
            save_motion(out_path, out, 0, dict(source=key, mode="root", steps=steps))
        t_gen = time.time() - t0
        with self.lock:
            frames = self.Bd.render_one(out_path, self.people[0].only(), c["nz"])
        self.sprites[(key, "resynth")] = _sprite(frames)
        a_idx = list(self.actions).index(c["action"]) if c["action"] in self.actions else None
        trained = bool(self.models_rs)
        models = self.models_rs if trained else {t: self.models.get(("raw", t)) for t in ("identity", "action")}
        v = dict(key="resynth", label="Kimodo re-synthesis", family="walking path kept, body and manner regenerated",
                 attacker="attacker retrained on re-synthesised clips" if trained else "raw-footage attacker (not retrained)")
        self._attack(v, frames, models, c["pid"], a_idx)
        v["timing"] = round(time.time() - t0, 1)
        v["t_gen"] = round(t_gen, 1)
        self.cache[key]["views"] = [x for x in self.cache[key]["views"] if x["key"] != "resynth"] + [v]
        return v

    def thumb(self, pid):
        """Portrait of a persona (all channels on), cropped to the person with the oracle mask; cached on disk."""
        if pid in self.thumbs:
            return self.thumbs[pid]
        f = os.path.join(self.data, "thumbs", f"{pid:02d}.png")
        if os.path.exists(f):
            self.thumbs[pid] = open(f, "rb").read()
            return self.thumbs[pid]
        from PIL import Image
        p = self.people[pid]
        mp = self._motion_path(p, "handclapping", False) or self._motion_path(p, "walking", False)
        if mp is None:
            return None
        nz = dict(self.Bd.nuisance("thumb", "handclapping"), heading=90.0, azimuth=12.0, distance=3.2, elevation=2.0,
                  wall=[214, 214, 208], floor=[160, 156, 148])
        with self.lock:
            fr, ex = self.Bd.render_one(mp, p, nz, return_extras=True)
        m = ex["mask"][0] > 0.05
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            return None
        # fixed-scale crop: same box size for everyone, so heights stay comparable between tiles
        cy, cx = int((ys.min() + ys.max()) / 2), int(xs.mean())
        hh, hw = 52, 39
        pad = np.pad(fr[0], ((hh, hh), (hw, hw), (0, 0)), mode="edge")
        crop = pad[cy:cy + 2 * hh, cx:cx + 2 * hw]
        buf = io.BytesIO()
        Image.fromarray(crop).resize((hw * 4, hh * 4), Image.NEAREST).save(buf, "PNG")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, "wb").write(buf.getvalue())
        self.thumbs[pid] = buf.getvalue()
        return self.thumbs[pid]

    def prerender_thumbs(self):
        for p in self.people:
            try:
                self.thumb(p.pid)
            except Exception as e:  # a missing motion only costs a thumbnail
                print(f"thumb {p.pid}: {e}", flush=True)


def _sprite(frames, cols=10):
    from PIL import Image
    T, H, W, _ = frames.shape
    rows = (T + cols - 1) // cols
    sheet = np.zeros((rows * H, cols * W, 3), np.uint8)
    for i in range(T):
        r, c = divmod(i, cols)
        sheet[r * H:(r + 1) * H, c * W:(c + 1) * W] = frames[i]
    buf = io.BytesIO()
    Image.fromarray(sheet).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def make_handler(lab):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if ctype.startswith("image/") else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._json(lab.state())
            if path.startswith("/sprite/"):
                _, _, key, view = path.split("/")
                b = lab.sprites.get((key, view.removesuffix(".jpg")))
                return self._send(200, b, "image/jpeg") if b else self._send(404, b"", "text/plain")
            if path.startswith("/thumb/"):
                b = lab.thumb(int(path.split("/")[2].removesuffix(".png")))
                return self._send(200, b, "image/png") if b else self._send(404, b"", "text/plain")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path == "/api/resynth":
                try:
                    req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    return self._json(lab.resynth(req["key"]))
                except Exception as e:
                    return self._json(dict(error=f"{type(e).__name__}: {e}"), 400)
            if self.path != "/api/clip":
                return self._send(404, b"", "text/plain")
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                res = lab.clip(int(req["pid"]), req.get("action"), req.get("text") or None,
                               tuple(req.get("channels", ("body", "style", "habit", "look"))), req.get("seed"))
                self._json(res)
            except Exception as e:  # shown in the page as an error block
                self._json(dict(error=f"{type(e).__name__}: {e}"), 400)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--kimodo", action="store_true")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    lab = Lab(a.data, kimodo=a.kimodo, llm=a.llm)
    threading.Thread(target=lab.prerender_thumbs, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(lab))
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Identity Lab on {url}", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()
