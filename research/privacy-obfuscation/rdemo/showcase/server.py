"""Showcase web page: every method side by side on prepared samples or an uploaded video.

    bash rdemo/demo/run_local.sh showcase.server             # laptop, http://localhost:8790
    PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.showcase.server   # GPU VM (tunnel 8790)

Samples are pre-computed by `rdemo.showcase.process --samples` into $RDEMO_SHOWCASE/out/<id>/ (instant to show);
uploads are processed here, one at a time, into $RDEMO_SHOWCASE/jobs/<id>/ (stays on this machine). Standard
library only. Binds 127.0.0.1 and refuses requests whose Host is not its own.
"""

import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import methods as M

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser(os.environ.get("RDEMO_SHOWCASE", "~/rdemo_local/showcase"))
SAMPLES, OUT, JOBS = (os.path.join(ROOT, d) for d in ("samples", "out", "jobs"))
PORT = int(os.environ.get("RDEMO_PORT", 8790))
MAX_BYTES = 300 * 1024 * 1024
SECONDS = float(os.environ.get("RDEMO_SECONDS", 12))
FILES = {f"{m['key']}.mp4" for m in M.METHODS} | {"poster.jpg"}
TYPES = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".json": "application/json"}

_lock, _jobs = threading.Lock(), {}


def _meta(d):
    p = os.path.join(d, "meta.json")
    return json.load(open(p)) if os.path.exists(p) else None


def state():
    man = json.load(open(os.path.join(SAMPLES, "manifest.json")))["samples"] if os.path.exists(os.path.join(SAMPLES, "manifest.json")) else []
    samples = []
    for s in man:
        m = _meta(os.path.join(OUT, s["id"]))
        samples.append(dict(s, kind="sample", ready=m is not None, meta=_slim(m)))
    jobs = []
    for j in sorted(os.listdir(JOBS)) if os.path.isdir(JOBS) else []:
        st = _jobs.get(j) or ({"state": "done"} if _meta(os.path.join(JOBS, j)) else None)
        if st and st.get("state") == "done":
            jobs.append(dict(id=j, kind="job", title="Your video", source="Upload", ready=True,
                             meta=_slim(_meta(os.path.join(JOBS, j)))))
    return dict(methods=M.METHODS, chance=M.CHANCE, samples=samples, uploads=jobs[::-1])


def _slim(m):
    if not m:
        return None
    return {k: m.get(k) for k in ("seconds", "size", "actions", "people", "process_s", "realtime_factor", "open_vocab", "max_people")}


def run_job(job, path):
    from .process import process

    def progress(f, stage):
        _jobs[job].update(progress=round(f, 3), stage=stage)
    try:
        _jobs[job] = dict(state="queued", progress=0.0, stage="Waiting for the previous video")
        with _lock:  # one pipeline at a time (and the models are built once, inside)
            _jobs[job].update(state="processing")
            process(path, os.path.join(JOBS, job), SECONDS, progress=progress)
        _jobs[job] = dict(state="done", progress=1.0, stage="Done")
    except Exception as e:  # report, never crash the server
        _jobs[job] = dict(state="error", progress=0.0, stage="Failed", error=f"{type(e).__name__}: {e}"[:300])


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _ok_host(self):
        return self.headers.get("Host", "") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def _send(self, code, body, ctype="application/json", extra=None):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "max-age=3600" if ctype.startswith(("video/", "image/")) else "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b)

    def _file(self, path):
        """Static file with HTTP Range support (video seeking needs 206 Partial Content)."""
        size = os.path.getsize(path)
        ctype = TYPES.get(os.path.splitext(path)[1], "application/octet-stream")
        rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        start, end = 0, size - 1
        if rng and (rng.group(1) or rng.group(2)):
            if rng.group(1):
                start = int(rng.group(1))
                end = min(int(rng.group(2)), size - 1) if rng.group(2) else size - 1
            else:
                start = max(0, size - int(rng.group(2)))
            if start > end:
                return self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(end - start + 1)
        extra = {"Accept-Ranges": "bytes"}
        if rng and (rng.group(1) or rng.group(2)):
            extra["Content-Range"] = f"bytes {start}-{end}/{size}"
            return self._send(206, data, ctype, extra)
        return self._send(200, data, ctype, extra)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._ok_host():
            return self._send(403, "{}")
        p = self.path.split("?")[0]
        if p == "/":
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if p == "/api/state":
            return self._send(200, json.dumps(state()))
        m = re.fullmatch(r"/api/job/([a-f0-9]{12})", p)
        if m:
            st = _jobs.get(m.group(1)) or ({"state": "done", "progress": 1.0} if _meta(os.path.join(JOBS, m.group(1))) else {"state": "unknown"})
            return self._send(200, json.dumps(st))
        m = re.fullmatch(r"/media/(sample|job)/([A-Za-z0-9_]+)/([a-z0-9_]+\.(?:mp4|jpg))", p)
        if m:
            kind, sid, name = m.groups()
            if name == "source.mp4" and kind == "sample":
                path = os.path.join(SAMPLES, sid + ".mp4")
            elif name in FILES:
                path = os.path.join(OUT if kind == "sample" else JOBS, sid, name)
            else:
                return self._send(404, "{}")
            return self._file(path) if os.path.exists(path) else self._send(404, "{}")
        return self._send(404, "{}")

    def do_POST(self):
        if not self._ok_host() or self.path != "/api/upload":
            return self._send(403, "{}")
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n <= MAX_BYTES:
            return self._send(413, json.dumps(dict(error="Empty, or larger than 300 MB")))
        job = uuid.uuid4().hex[:12]
        d = os.path.join(JOBS, job)
        os.makedirs(d)
        path = os.path.join(d, "upload.bin")
        with open(path, "wb") as f:
            left = n
            while left:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        _jobs[job] = dict(state="queued", progress=0.0, stage="Queued")
        threading.Thread(target=run_job, args=(job, path), daemon=True).start()
        return self._send(200, json.dumps(dict(job=job)))

    def log_message(self, *a):
        pass


def _warm():
    from .process import obfuscator
    with _lock:
        t = time.time()
        obfuscator()
        print(f"models ready ({time.time() - t:.0f}s)", flush=True)


def main():
    for d in (SAMPLES, OUT, JOBS):
        os.makedirs(d, exist_ok=True)
    # RDEMO_WARM=1: load the models at start (GPU host); otherwise only when a video is uploaded, so browsing the
    # prepared samples on a laptop costs nothing beyond serving files
    if os.environ.get("RDEMO_WARM") == "1":
        threading.Thread(target=_warm, daemon=True).start()  # uploads wait on the lock
    print(f"showcase on http://127.0.0.1:{PORT} ({ROOT})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
