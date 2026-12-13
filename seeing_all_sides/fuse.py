"""Step 3: per-face source selection, one-sided opacity, colour harmonisation and texture baking.

  python -m seeing_all_sides.fuse --work work/ [--no-gate] [--no-gains]

Uses <work>/structure.pt, slat/MD.pt, slat/photo<i>_s<seed>.pt (seed from photos.json) and directions.json.
Writes <work>/fused/fused.glb plus the face owners and colour gains.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .common import add_model_args, load_pipeline, decode, bake, GAUSSIANS_PER_VOXEL
from .gaussians import Cloud, one_sided_class, install_camera_hook
from .ownership import face_quality, face_ownership
from .voxels import pca_normals, outward, single_layer


def fit_gains(m, rough, q, basis, q_min, rough_scale, cauchy, ridge):
    """Smooth log-colour gains B(v) beta_b per branch (last branch = multidiffusion fallback).

    For voxels seen by two photos with quality > q_min (or one photo and the fallback, at half weight), fit
    B(beta_a - beta_b) = log m_b - log m_a with Cauchy-weighted least squares and sum_b beta_b = 0.
    Textured voxels are down-weighted by exp(-(rough/rough_scale)^2).
    """
    nb1 = m.shape[0]
    K = basis.shape[1]
    lm = np.log(np.clip(m, 1e-3, None))
    rows, rhs, wts = [], [], []
    tex_w = np.exp(-(rough / rough_scale) ** 2)
    for a in range(nb1):
        for b in range(a + 1, nb1):
            if b == nb1 - 1:
                w, ok = q[a] * .5, q[a] > q_min
            else:
                w, ok = np.minimum(q[a], q[b]), (q[a] > q_min) & (q[b] > q_min)
            ix = np.flatnonzero(ok)
            if not len(ix):
                continue
            X = np.zeros((len(ix), nb1 * K))
            X[:, a * K:(a + 1) * K] = basis[ix]
            X[:, b * K:(b + 1) * K] = -basis[ix]
            rows.append(X)
            rhs.append(lm[b, ix] - lm[a, ix])
            wts.append(w[ix] * tex_w[a, ix] * tex_w[b, ix])
    X, Y, w0 = np.concatenate(rows), np.concatenate(rhs), np.concatenate(wts)
    G = np.zeros((K, nb1 * K))
    for b in range(nb1):
        G[:, b * K:(b + 1) * K] = np.eye(K)
    reg = np.tile(np.r_[1e-3, np.full(K - 1, ridge)], nb1)
    beta = np.zeros((nb1 * K, 3))
    for _ in range(10):
        r = np.linalg.norm(X @ beta - Y, axis=1)
        w = w0 / (1 + (r / cauchy) ** 2)
        A = X.T @ (X * w[:, None]) + 1e4 * G.T @ G + np.diag(reg) * w0.sum() / len(w0)
        beta = np.linalg.solve(A, X.T @ (Y * w[:, None]))
    g = np.stack([basis @ beta[b * K:(b + 1) * K] for b in range(nb1)])
    return np.clip(g, -.5, .5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--directions', type=Path, default=None, help='default: <work>/directions.json')
    ap.add_argument('--out', type=Path, default=None, help='default: <work>/fused')
    ap.add_argument('--spread', type=float, default=6., help='visibility spread around each direction (degrees)')
    ap.add_argument('--smoothness', type=float, default=.35, help='Potts weight lambda')
    ap.add_argument('--k', type=float, default=10., help='sharpness of the one-sided opacity')
    ap.add_argument('--q-min', type=float, default=.15)
    ap.add_argument('--rough-scale', type=float, default=.05)
    ap.add_argument('--cauchy', type=float, default=.05)
    ap.add_argument('--ridge', type=float, default=.05)
    ap.add_argument('--no-gate', action='store_true')
    ap.add_argument('--no-gains', action='store_true')
    add_model_args(ap)
    a = ap.parse_args()
    out = a.out or a.work/'fused'
    out.mkdir(parents=True, exist_ok=True)
    install_camera_hook()

    photos = json.loads((a.work/'photos.json').read_text())
    nb = len(photos['images'])
    dirs = json.loads((a.directions or a.work/'directions.json').read_text())['directions']
    d = np.array([[dirs[f'photo{i}']['yaw'], dirs[f'photo{i}']['pitch']] for i in range(nb)])

    pipe = load_pipeline(a.model, a.dinov2_dir)
    coords = torch.load(a.work/'structure.pt', weights_only=True).cuda().int()
    ijk = coords[:, 1:].cpu().numpy()
    N = len(ijk)
    n_np = outward(ijk, pca_normals(ijk))
    normals = torch.tensor(n_np, device='cuda', dtype=torch.float32)
    centres_np = (ijk + .5) / 64 - .5
    centres = torch.tensor(centres_np, device='cuda', dtype=torch.float32)

    def feats(name):
        return torch.load(a.work/'slat'/name, weights_only=True)['feats']
    md = decode(pipe, feats('MD.pt'), coords, ('gaussian', 'mesh'))
    template, md_mesh = md['gaussian'][0], md['mesh'][0]
    clouds = [Cloud.from_gaussian(decode(pipe, feats(f'photo{i}_s{s}.pt'), coords)['gaussian'][0], normals, i)
              for i, s in enumerate(photos['seeds'])]
    clouds.append(Cloud.from_gaussian(template, normals, nb))

    # face ownership: every voxel has its outward face; single-layer voxels also get the opposite face
    S = np.flatnonzero(single_layer(ijk, n_np))
    qp = face_quality(ijk, normals, centres, d, a.spread)
    qm = face_quality(ijk, -normals, centres, d, a.spread)
    labels, info = face_ownership(np.concatenate([qp, qm[:, S]], 1), np.concatenate([ijk, ijk[S]]),
                                  np.concatenate([n_np, -n_np[S]]), np.concatenate([np.arange(N), S]), a.smoothness)
    front = labels[:N]
    back = front.copy()
    back[S] = labels[N:]
    np.savez(out/'owners.npz', front=front, back=back)

    # colour gains from per-voxel opacity-weighted colours
    union = Cloud.cat(clouds)
    if not a.no_gains:
        m = np.stack([((c.rgb * c.alpha[:, None]).reshape(N, GAUSSIANS_PER_VOXEL, 3).sum(1) /
                       c.alpha.reshape(N, GAUSSIANS_PER_VOXEL).sum(1, keepdim=True).clamp_min(1e-6)).cpu().numpy()
                      for c in clouds])
        pairs = cKDTree(ijk.astype(float)).query_pairs(1.01, output_type='ndarray')
        rough, cnt = np.zeros((nb + 1, N)), np.zeros(N)
        for b in range(nb + 1):
            diff = np.abs(m[b, pairs[:, 0]] - m[b, pairs[:, 1]]).mean(1)
            np.add.at(rough[b], pairs[:, 0], diff)
            np.add.at(rough[b], pairs[:, 1], diff)
        np.add.at(cnt, pairs[:, 0], 1)
        np.add.at(cnt, pairs[:, 1], 1)
        rough /= cnt.clip(1)[None]
        basis = np.c_[np.ones(N), centres_np * 2, n_np]
        g = fit_gains(m, rough, qp, basis, a.q_min, a.rough_scale, a.cauchy, a.ridge)
        np.save(out/'log_gain.npy', g.astype(np.float32))
        gt = torch.tensor(g, device='cuda', dtype=torch.float32)
        corrected = Cloud.cat([union])
        corrected.rgb = (union.rgb * torch.exp(gt[union.branch, union.voxel])).clamp(0, 1)
        union = corrected

    # keep the front owner everywhere and the back owner where it differs; gate both by viewing side
    fr, bk = torch.tensor(front, device='cuda').long(), torch.tensor(back, device='cuda').long()
    cf = union.select(union.branch == fr[union.voxel])
    cb = union.select((union.branch == bk[union.voxel]) & (fr != bk)[union.voxel])
    fused = Cloud.cat([cf, cb]).to_gaussian(template)
    fused.__class__ = one_sided_class(type(template), a.k)
    fused.side = torch.cat([torch.ones(len(cf.voxel), device='cuda'), -torch.ones(len(cb.voxel), device='cuda')])
    if a.no_gate:
        fused.side.zero_()
    fused.side_normal = torch.cat([cf.normal, cb.normal]).float()
    bake(fused, md_mesh).export(out/'fused.glb')
    (out/'summary.json').write_text(json.dumps(dict(
        voxels=N, single_layer=int(len(S)), two_owner_voxels=int((front != back).sum()),
        owners={(f'photo{i}' if i < nb else 'fallback'): int((front == i).sum()) for i in range(nb + 1)},
        gaussians=int(len(fused.side)), labelling=info), indent=1))
    print('fused', out/'fused.glb', flush=True)


if __name__ == '__main__':
    main()
