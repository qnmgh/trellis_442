"""Step 2: viewing direction of every photo from its silhouette, without intrinsics or a look-at assumption.

Both the photo and every rendering are normalised with the TRELLIS crop (alpha > 0.8 box, square x1.2), so a
camera with unknown focal length and look-at point images the object like a virtual camera at the same centre
looking at the object centre, up to scale and shift. We therefore search the camera centre direction
(yaw, pitch), distance and roll:
  1. rank Fibonacci directions by silhouette IoU of point-splatted voxels (64 px, roll 0, r = 2.5);
  2. refine the best directions after angular suppression with Nelder-Mead on the rasterised MD mesh (256 px).

  python -m seeing_all_sides.estimate_directions --work work/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import minimize

VFOV = 35.0  # virtual rendering focal length; cancels in the crop normalisation


def crop_box(alpha):
    """TRELLIS preprocessing crop on an alpha map: (cx, cy, size) in pixels, or None."""
    ys, xs = torch.where(alpha > .8)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min().item(), xs.max().item(), ys.min().item(), ys.max().item()
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.2


def crop_resize(img, box, out):
    C, H, W = img.shape
    cx, cy, s = box
    lin = (torch.arange(out, device=img.device) + .5) / out - .5
    gx = (cx + lin * s + .5) / W * 2 - 1
    gy = (cy + lin * s + .5) / H * 2 - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing='ij')[::-1], -1)[None]
    return F.grid_sample(img[None], grid, mode='bilinear', padding_mode='zeros', align_corners=False)[0]


def fibonacci(n):
    i = np.arange(n) + .5
    z = 1 - 2 * i / n
    phi = np.pi * (1 + 5 ** .5) * i
    r = np.sqrt(1 - z * z)
    return np.degrees(np.arctan2(r * np.sin(phi), r * np.cos(phi))), np.degrees(np.arcsin(z))


def angle_between(y1, p1, y2, p2):
    def d(y, p):
        y, p = np.deg2rad([y, p])
        return np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    return float(np.degrees(np.arccos(np.clip(d(y1, p1) @ d(y2, p2), -1, 1))))


def virtual_camera(yaw, pitch, roll, r, centre):
    y, p, rl = np.deg2rad([yaw, pitch, roll])
    d = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    eye = centre + r * d
    fwd = -d
    up = np.array([0., 0., 1.]) if abs(pitch) < 89.5 else np.array([-np.cos(y), -np.sin(y), 0.]) * np.sign(pitch)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    Rm = np.stack([right, np.cross(fwd, right), fwd])
    rz = np.array([[np.cos(rl), -np.sin(rl), 0], [np.sin(rl), np.cos(rl), 0], [0, 0, 1]])
    Rm = rz @ Rm
    E = np.eye(4)
    E[:3, :3] = Rm
    E[:3, 3] = -Rm @ eye
    return E


def virtual_intrinsic():
    f = .5 / np.tan(np.deg2rad(VFOV) / 2)
    return np.array([[f, 0, .5], [0, f, .5], [0, 0, 1.]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, required=True, help='output folder of generate.py')
    ap.add_argument('--n-dirs', type=int, default=2000)
    ap.add_argument('--topk', type=int, default=6)
    ap.add_argument('--out', type=Path, default=None, help='default: <work>/directions.json')
    a = ap.parse_args()
    import trimesh
    import nvdiffrast.torch as dr
    from trellis.renderers.mesh_renderer import intrinsics_to_projection
    images = json.loads((a.work/'photos.json').read_text())['images']
    coords = torch.load(a.work/'structure.pt', weights_only=True).cuda().int()
    pts = (coords[:, 1:].float() + .5) / 64 - .5
    centre = ((pts.min(0).values + pts.max(0).values) / 2).cpu().numpy()
    glb = trimesh.load(a.work/'baselines'/'MD.glb', force='mesh')
    to_zup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32).T
    mv = torch.tensor(np.asarray(glb.vertices) @ to_zup, dtype=torch.float32).cuda()
    mf = torch.tensor(np.asarray(glb.faces), dtype=torch.int32).cuda()
    ctx = dr.RasterizeCudaContext()
    K = torch.tensor(virtual_intrinsic(), dtype=torch.float32).cuda()
    proj = intrinsics_to_projection(K, .05, 20.)
    yaws, pitchs = fibonacci(a.n_dirs)

    def mesh_mask(E, res=256):
        clip = torch.cat([mv, torch.ones_like(mv[:, :1])], -1) @ (proj @ E).T
        rast, _ = dr.rasterize(ctx, clip[None].contiguous(), mf, (res, res), grad_db=False)
        return (rast[0, ..., 3] > 0).float()

    def splat_masks(E):
        Bn = E.shape[0]
        cam = torch.einsum('bij,nj->bni', E[:, :3, :3], pts) + E[:, None, :3, 3]
        uv = cam[..., :2] / cam[..., 2:3] * K[0, 0] + .5
        lo, hi = uv.amin(1), uv.amax(1)
        c, s = (lo + hi) / 2, (hi - lo).amax(-1, keepdim=True) * 1.2 + 1.5 / 64
        q = ((uv - c[:, None]) / s[:, None] + .5) * 64
        m = torch.zeros(Bn * 4096, dtype=torch.bool, device='cuda')
        for dx in (0, 1):
            for dy in (0, 1):
                xi = (q[..., 0] - .5 + dx).floor().long().clamp(0, 63)
                yi = (q[..., 1] - .5 + dy).floor().long().clamp(0, 63)
                m[(torch.arange(Bn, device='cuda')[:, None] * 4096 + yi * 64 + xi).flatten()] = True
        return m.view(Bn, 64, 64)

    result = {}
    for i, path in enumerate(images):
        rgba = torch.tensor(np.array(Image.open(path).convert('RGBA')), dtype=torch.float32).cuda().permute(2, 0, 1) / 255
        box = crop_box(rgba[3])
        prem = torch.cat([rgba[:3] * rgba[3:], rgba[3:]])
        t64, t256 = crop_resize(prem, box, 64)[3] > .5, crop_resize(prem, box, 256)
        score = np.zeros(a.n_dirs)
        for i0 in range(0, a.n_dirs, 500):
            idx = np.arange(i0, min(i0 + 500, a.n_dirs))
            E = torch.tensor(np.stack([virtual_camera(yaws[j], pitchs[j], 0, 2.5, centre) for j in idx]),
                             dtype=torch.float32).cuda()
            m = splat_masks(E)
            score[idx] = ((m & t64).flatten(1).sum(1) / (m | t64).flatten(1).sum(1).clamp_min(1)).cpu().numpy()
        keep = []
        for j in np.argsort(-score):
            if all(angle_between(yaws[j], pitchs[j], yaws[k], pitchs[k]) > 10 for k in keep):
                keep.append(j)
            if len(keep) == a.topk:
                break
        tm = t256[3] > .5

        def sil_loss(x):
            E = torch.tensor(virtual_camera(x[0], np.clip(x[1], -89, 89), x[2], np.exp(x[3]), centre),
                             dtype=torch.float32).cuda()
            al = mesh_mask(E, 384)
            bx = crop_box(al)
            if bx is None:
                return 2.
            rm = crop_resize(al[None], bx, 256)[0] > .5
            return 1 - float((rm & tm).sum() / (rm | tm).sum().clamp_min(1))
        cands = []
        for j in keep:
            x0 = np.array([yaws[j], pitchs[j], 0., np.log(2.5)])
            res = minimize(sil_loss, x0, method='Nelder-Mead',
                           options=dict(initial_simplex=np.vstack([x0, x0 + np.diag([6., 6., 6., .25])]),
                                        xatol=.2, fatol=1e-5, maxiter=120))
            cands.append((float(res.fun), res.x))
        cands.sort(key=lambda c: c[0])
        loss, b = cands[0]
        result[f'photo{i}'] = dict(yaw=float(b[0] % 360), pitch=float(b[1]), roll=float(b[2]), r=float(np.exp(b[3])),
                                   silhouette_loss=loss)
        print(f'photo{i}', json.dumps(result[f'photo{i}']), flush=True)
    (a.out or a.work/'directions.json').write_text(json.dumps(dict(centre=centre.tolist(), directions=result), indent=1))


if __name__ == '__main__':
    main()
