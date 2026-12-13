"""Voxel normals, outward orientation, ray visibility and single-layer detection."""

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

from .common import GRID


def pca_normals(ijk, r=2.5):
    tree = cKDTree(ijk.astype(np.float64))
    nbrs = tree.query_ball_point(ijk.astype(np.float64), r=r)
    normals = np.zeros((len(ijk), 3))
    for v, nb in enumerate(nbrs):
        pts = ijk[nb].astype(np.float64)
        _, e = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
        normals[v] = e[:, 0]
    return normals


def outward(ijk, normals):
    """Orient normals towards empty cells connected to the grid border."""
    occ = np.zeros((GRID,) * 3, bool)
    occ[tuple(ijk.T)] = True
    lab, _ = ndimage.label(~occ)
    border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                       lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    ext = np.isin(lab, border[border > 0])
    offs = np.array([(a, b, c) for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)
                     if 0 < a * a + b * b + c * c <= 4])
    e = np.zeros((len(ijk), 3))
    for o in offs:
        q = ijk + o
        ok = ((q >= 0) & (q < GRID)).all(1)
        hit = np.zeros(len(ijk), bool)
        hit[ok] = ext[tuple(q[ok].T)]
        e += hit[:, None] * o / np.linalg.norm(o)
    sign = np.sign((normals * e).sum(1))
    sign[sign == 0] = 1
    return normals * sign[:, None]


def visible(ijk, cam, dev, skip):
    """Voxel-ray visibility of every voxel from camera centre cam (unit-cube coordinates)."""
    occ = torch.zeros((GRID,) * 3, dtype=torch.bool, device=dev)
    c = torch.as_tensor(ijk, device=dev).long()
    occ[c[:, 0], c[:, 1], c[:, 2]] = True
    c = c.float()
    d = (torch.as_tensor(cam, device=dev).float() + 0.5) * GRID - 0.5 - c
    d = d / d.norm(dim=1, keepdim=True)
    vis = torch.ones(len(c), dtype=torch.bool, device=dev)
    for t in torch.arange(skip, 2 * GRID, 0.25, device=dev):
        p = torch.round(c + t * d).long()
        inside = ((p >= 0) & (p < GRID)).all(1)
        if not inside.any():
            break
        q = p[inside]
        hit = torch.zeros_like(vis)
        hit[inside] = occ[q[:, 0], q[:, 1], q[:, 2]]
        vis &= ~hit
    return vis


def single_layer(ijk, n):
    """Voxels whose four in-plane neighbours are occupied while cells at +-0.8 and +-1.2 along n are empty."""
    pad = 2
    G = GRID + 2 * pad
    occ = np.zeros((G, G, G), bool)
    occ[tuple((ijk + pad).T)] = True

    def at(off):
        q = np.rint(ijk + pad + off).astype(int).clip(0, G - 1)
        return occ[tuple(q.T)]
    t1 = np.cross(n, np.array([0., 0., 1.]))
    bad = np.linalg.norm(t1, axis=1) < .3
    t1[bad] = np.cross(n[bad], np.array([1., 0., 0.]))
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    four = at(t1) & at(-t1) & at(t2) & at(-t2)
    sides_empty = np.ones(len(ijk), bool)
    for d in (.8, 1.2):
        for s in (1, -1):
            sides_empty &= ~at(s * d * n)
    return four & sides_empty
