"""Robust-demo web page (A100, ~/percep/venv311 with Kimodo): upload a video, get it disguised.

    cd ~/openlatent/research/privacy-obfuscation && PYTHONPATH=. ~/percep/venv311/bin/python -m rdemo.demo.server
    laptop:  ssh -N -L 8790:localhost:8790 ubuntu@<a100>   then open http://localhost:8790

Binds to 127.0.0.1 only and refuses requests whose Host is not its own. Uploads and outputs stay on the VM under
~/demo_jobs/<job>/ (nothing is published). The models stay loaded, so each upload costs only processing time.

The attack panel shows MEASURED results (rdemo/JOURNAL.md, read from attacks.json): retrained attackers on held-out
clips of known people, for the raw video, the view-free stick of the real motion, and the release. A new person
uploaded here is not in any attacker's gallery, so there is nobody for a live attacker to name; that is why the panel
reports the benchmark, not a guess about this video.
"""

import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.expanduser(os.environ.get("RDEMO_JOBS", "~/demo_jobs"))
PORT = int(os.environ.get("RDEMO_PORT", 8790))
MAX_BYTES = 200 * 1024 * 1024

_ob, _lock, _status = None, threading.Lock(), {}
_init = threading.Lock()


def obfuscator():
    """The models, built once. Locked: an upload that arrives while the startup thread is still loading must wait for
    it, not build a second copy (two concurrent builds collide in Warp: 'entering a tape while one is already active')."""
    global _ob
    with _init:
        if _ob is None:
            from .pipeline import Obfuscator
            _ob = Obfuscator()
    return _ob


def run_job(job, path):
    from .pipeline import read_video, write_video
    d = os.path.join(JOBS, job)
    try:
        _status[job] = dict(state="reading")
        t0 = time.time()
        frames, fps = read_video(path)
        _status[job] = dict(state="processing", seconds=len(frames) / 25.0)
        with _lock:  # one GPU pipeline at a time
            t1 = time.time()
            real, rel, windows = obfuscator()(frames)
            proc = time.time() - t1
        for name, v in (("original", frames), ("stick_real", real), ("release", rel)):
            write_video(os.path.join(d, name + ".mp4"), v)
        res = dict(state="done", seconds=len(frames) / 25.0, process_s=proc, read_s=t1 - t0,
                   realtime_factor=(len(frames) / 25.0) / proc, windows=windows)
        json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
        _status[job] = res
    except Exception as e:  # report, never crash the server
        _status[job] = dict(state="error", error=f"{type(e).__name__}: {e}")


class H(BaseHTTPRequestHandler):
    def _ok_host(self):
        return self.headers.get("Host", "") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if not self._ok_host():
            return self._send(403, "{}")
        p = self.path.split("?")[0]
        if p == "/":
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if p == "/attacks.json":
            return self._send(200, open(os.path.join(HERE, "attacks.json"), "rb").read())
        if p.startswith("/status/"):
            return self._send(200, json.dumps(_status.get(p.split("/")[2], dict(state="unknown"))))
        if p.startswith("/out/"):
            _, _, job, name = p.split("/", 3)
            if not (job.isalnum() and name in ("original.mp4", "stick_real.mp4", "release.mp4")):
                return self._send(404, "{}")
            f = os.path.join(JOBS, job, name)
            if not os.path.exists(f):
                return self._send(404, "{}")
            return self._send(200, open(f, "rb").read(), "video/mp4")
        return self._send(404, "{}")

    def do_POST(self):
        if not self._ok_host() or self.path != "/upload":
            return self._send(403, "{}")
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n <= MAX_BYTES:
            return self._send(413, json.dumps(dict(error="empty or larger than 200 MB")))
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
        _status[job] = dict(state="queued")
        threading.Thread(target=run_job, args=(job, path), daemon=True).start()
        return self._send(200, json.dumps(dict(job=job)))


def main():
    os.makedirs(JOBS, exist_ok=True)
    threading.Thread(target=obfuscator, daemon=True).start()  # load models while the page opens
    print(f"robust demo on http://127.0.0.1:{PORT} (tunnel: ssh -N -L {PORT}:localhost:{PORT} <host>)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
