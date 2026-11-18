"""CPU renderer for skinned SOMA meshes: vectorised z-buffer rasteriser, flat Lambert shading, floor with blob shadow.

The camera has a fixed metric scale (pixels per metre at the subject's distance never depends on who is filmed), so a
tall persona really is taller on screen. Framing pans horizontally to follow the person, like a camera operator.

    frames = render_clip(verts, faces, face_colors, cam)   # (T, H, W, 3) uint8
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    H: int = 120
    W: int = 160
    ss: int = 2                 # supersampling factor
    fov_deg: float = 40.0       # vertical
    distance: float = 4.0       # metres from the subject's track
    height: float = 1.0         # camera height
    azimuth_deg: float = 0.0    # 0 = side view looking along -z at a person moving along x
    elevation_deg: float = 4.0  # looking slightly down
    light_dir: tuple = (-0.4, 0.8, 0.45)
    wall: tuple = (205, 205, 198)
    floor: tuple = (150, 145, 135)
    follow: bool = True
    texture_amp: float = 0.0    # realism: world-anchored wall/floor texture amplitude (0-255 units), 0 = plain
    texture_seed: int = 0


def _look(cam, target):
    az, el = np.deg2rad(cam.azimuth_deg), np.deg2rad(cam.elevation_deg)
    off = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)]) * cam.distance
    eye = np.array([target[0], cam.height, target[2]]) + off
    eye[1] = cam.height + cam.distance * np.sin(el)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return eye, np.stack([right, up, -fwd])  # rows: camera axes in world


def _project(p, eye, Rcw, f, H, W):
    q = (p - eye) @ Rcw.T  # camera coords, looking down -z
    z = -q[..., 2]
    x = f * q[..., 0] / np.maximum(z, 1e-3) + W / 2
    y = -f * q[..., 1] / np.maximum(z, 1e-3) + H / 2
    return np.stack([x, y], -1), z


def rasterize(xy, z, faces, H, W, kmax=24):
    """Face-id and depth buffers. xy (V,2) pixels, z (V,) depth (>0 in front)."""
    tri = xy[faces]
    tz = z[faces]
    lo = np.floor(tri.min(1)).astype(np.int64)
    hi = np.ceil(tri.max(1)).astype(np.int64)
    ok = (hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H) & (tz.min(1) > 0.05)
    fid = np.nonzero(ok)[0]
    if len(fid) == 0:
        return np.full((H, W), -1), np.full((H, W), np.inf)
    tri, tz, lo = tri[fid], tz[fid], lo[fid]
    k = int(min(kmax, max(1, (hi[fid] - lo).max())))
    oy, ox = np.mgrid[0:k + 1, 0:k + 1]
    px = lo[:, None, 0] + ox.ravel()[None] + 0.5
    py = lo[:, None, 1] + oy.ravel()[None] + 0.5
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    area = np.where(np.abs(area) < 1e-9, 1e-9, area)[:, None]
    w0 = ((b[:, None, 0] - px) * (c[:, None, 1] - py) - (b[:, None, 1] - py) * (c[:, None, 0] - px)) / area
    w1 = ((c[:, None, 0] - px) * (a[:, None, 1] - py) - (c[:, None, 1] - py) * (a[:, None, 0] - px)) / area
    w2 = 1 - w0 - w1
    inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
    depth = w0 * tz[:, None, 0] + w1 * tz[:, None, 1] + w2 * tz[:, None, 2]
    f_i, s_i = np.nonzero(inside)
    pix = (py[f_i, s_i].astype(np.int64)) * W + px[f_i, s_i].astype(np.int64)
    d = depth[f_i, s_i]
    order = np.lexsort((d, pix))
    pix, d, f_i = pix[order], d[order], f_i[order]
    first = np.ones(len(pix), bool)
    first[1:] = pix[1:] != pix[:-1]
    zbuf = np.full(H * W, np.inf)
    ibuf = np.full(H * W, -1)
    zbuf[pix[first]] = d[first]
    ibuf[pix[first]] = fid[f_i[first]]
    return ibuf.reshape(H, W), zbuf.reshape(H, W)


def _background(cam, eye, Rcw, f, H, W, shadow_xz, shadow_r):
    """Wall + floor via per-pixel ray/plane intersection; blob shadow on the floor."""
    ys, xs = np.mgrid[0:H, 0:W] + 0.5
    d_cam = np.stack([(xs - W / 2) / f, -(ys - H / 2) / f, -np.ones_like(xs)], -1)
    d = d_cam @ Rcw  # world directions
    img = np.empty((H, W, 3))
    t = np.where(d[..., 1] < -1e-6, -eye[1] / np.minimum(d[..., 1], -1e-6), np.inf)
    hit = eye + d * t[..., None]
    floor = np.isfinite(t) & (t < 60)
    img[:] = np.array(cam.wall, float)
    # subtle vertical gradient on the wall
    img *= (0.92 + 0.08 * (1 - ys / H))[..., None]
    fl = np.array(cam.floor, float)
    fade = np.clip(1 - t / 40, 0.75, 1)[..., None]
    img[floor] = (fl * fade[floor])
    if shadow_xz is not None:
        dist = np.hypot(hit[..., 0] - shadow_xz[0], hit[..., 2] - shadow_xz[1])
        sh = np.clip(1 - 0.45 * np.exp(-(dist / shadow_r) ** 2), 0, 1)
        img[floor] *= sh[floor][:, None]
    return img


def shade(verts, faces, light):
    n = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    l = np.asarray(light, float)
    l /= np.linalg.norm(l)
    return 0.42 + 0.58 * np.abs(n @ l)  # two-sided: the low-LOD mesh has a few flipped faces


def camera_path(verts, cam=Camera(), track=None):
    """Per-frame (eye, Rcw) of the panning camera, plus focal length in supersampled pixels."""
    H = cam.H * cam.ss
    f = (H / 2) / np.tan(np.deg2rad(cam.fov_deg) / 2)
    T = verts.shape[0]
    if track is None:
        track = verts.mean(1)
    if cam.follow:
        # smooth pan: centred moving average of the horizontal track
        k = 15
        pad = np.pad(track[:, [0, 2]], ((k, k), (0, 0)), mode="edge")
        sm = np.stack([np.convolve(pad[:, i], np.ones(2 * k + 1) / (2 * k + 1), "valid") for i in range(2)], 1)
    else:
        sm = np.repeat(track[:, [0, 2]].mean(0)[None], T, 0)
    return [_look(cam, np.array([sm[t, 0], 0.9, sm[t, 1]])) for t in range(T)], f


def project_path(points, cams, f, cam=Camera()):
    """(T,J,3) world points -> (T,J,2) output pixels along a camera path from camera_path()."""
    H, W = cam.H * cam.ss, cam.W * cam.ss
    return np.stack([_project(points[t], eye, Rcw, f, H, W)[0] / cam.ss for t, (eye, Rcw) in enumerate(cams)]).astype(np.float32)


def render_clip(verts, faces, face_colors, cam=Camera(), track=None, joints=None, extras=False):
    """verts (T,V,3) metres y-up; face_colors (F,3) 0-255. Returns (T,H,W,3) uint8.

    extras=True returns dict(frames, mask (T,H,W) float person coverage, joints2d {name: (T,J,2) pixels}) where `joints`
    is {name: (T,J,3)} of 3D joint sets to project with the same camera path (e.g. the true and a canonical body)."""
    H, W = cam.H * cam.ss, cam.W * cam.ss
    T = verts.shape[0]
    centre = verts.mean(1)
    cams, f = camera_path(verts, cam, track)
    out = np.empty((T, cam.H, cam.W, 3), np.uint8)
    masks = np.empty((T, cam.H, cam.W), np.float32) if extras else None
    tex = None
    if cam.texture_amp > 0:
        from scipy.ndimage import gaussian_filter
        r = np.random.default_rng(cam.texture_seed)
        span = W * 6  # wide enough for the whole pan
        tex = sum(gaussian_filter(r.normal(size=(H, span)), s_) * s_ for s_ in (2, 6, 18))
        tex = (tex - tex.mean()) / (tex.std() + 1e-8) * cam.texture_amp
        px_per_m = f / cam.distance
    for t, (eye, Rcw) in enumerate(cams):
        xy, z = _project(verts[t], eye, Rcw, f, H, W)
        ibuf, _ = rasterize(xy, z, faces, H, W)
        img = _background(cam, eye, Rcw, f, H, W, centre[t, [0, 2]], 0.35)
        if tex is not None:  # slides with the pan, as a real background does
            off = int(round((eye[0] - cams[0][0][0]) * px_per_m)) + tex.shape[1] // 2 - W // 2
            off = int(np.clip(off, 0, tex.shape[1] - W))
            img += tex[:, off:off + W, None]
        m = ibuf >= 0
        lam = shade(verts[t], faces, cam.light_dir)
        img[m] = face_colors[ibuf[m]] * lam[ibuf[m], None]
        img = img.reshape(cam.H, cam.ss, cam.W, cam.ss, 3).mean((1, 3))
        out[t] = np.clip(img, 0, 255).astype(np.uint8)
        if extras:
            masks[t] = m.reshape(cam.H, cam.ss, cam.W, cam.ss).mean((1, 3))
    if extras:
        j2d = {k: project_path(v, cams, f, cam) for k, v in (joints or {}).items()}
        return dict(frames=out, mask=masks, joints2d=j2d)
    return out


def degrade(frames, noise=0.0, jpeg=None, seed=0):
    """Camera realism on (T,H,W,3) uint8: additive Gaussian sensor noise (sigma in 0-255 units) and a JPEG round trip."""
    import io

    from PIL import Image
    r = np.random.default_rng(seed)
    out = frames.astype(np.float32)
    if noise > 0:
        out += r.normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if jpeg:
        for t in range(len(out)):
            buf = io.BytesIO()
            Image.fromarray(out[t]).save(buf, "JPEG", quality=int(jpeg))
            out[t] = np.asarray(Image.open(buf))
    return out


def face_colors(body, look):
    from .body import REGIONS
    pal = np.array([look[r] for r in REGIONS], float)
    return pal[body.face_region]
