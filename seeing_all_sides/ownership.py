"""Photo quality per surface face and Potts face ownership."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from .graph import optimize
from .voxels import visible

UNSEEN = .04        # faces whose best quality is at most this use the multidiffusion fallback
FORBIDDEN = .015    # a photo cannot own a face it sees with quality below this
EDGE_RADIUS = 1.8   # voxels
EDGE_MIN_DOT = .25


def orbit_camera(yaw, pitch, radius=2., fov=35.):
    """Extrinsic looking at the origin from direction (yaw, pitch) in degrees, z up."""
    y, p = np.deg2rad([yaw, pitch])
    eye = torch.tensor([radius * np.cos(y) * np.cos(p), radius * np.sin(y) * np.cos(p), radius * np.sin(p)],
                       device='cuda', dtype=torch.float32)
    forward = F.normalize(-eye, dim=0)
    up = (torch.tensor([0., 0., 1.], device='cuda') if abs(pitch) < 89 else
          torch.tensor([-np.cos(y), -np.sin(y), 0.], device='cuda', dtype=torch.float32))
    right = F.normalize(torch.cross(forward, up, dim=0), dim=0)
    down = torch.cross(forward, right, dim=0)
    e = torch.eye(4, device='cuda')
    e[:3, :3] = torch.stack([right, down, forward])
    e[:3, 3] = -e[:3, :3] @ eye
    return e


def face_quality(ijk, normals, centres, directions, spread):
    """q_b = max(0, n.d_b) at the estimated direction x mean visibility over 7 directions within `spread` degrees."""
    samples = [(0, 0), (-spread, 0), (spread, 0), (0, -spread), (0, spread),
               (-spread * .7, -spread * .7), (spread * .7, spread * .7)]
    out = []
    for yaw, pitch in directions:
        e = orbit_camera(yaw, pitch)
        eye = -e[:3, :3].T @ e[:3, 3]
        facing = (F.normalize(eye[None] - centres, dim=-1) * normals).sum(-1).clamp_min(0)
        vis = torch.zeros(len(ijk), device=centres.device)
        for dy, dp in samples:
            e2 = orbit_camera(yaw + dy, float(np.clip(pitch + dp, -85, 85)))
            eye2 = -e2[:3, :3].T @ e2[:3, 3]
            vis += visible(ijk, eye2.cpu().numpy(), centres.device, 1.5).float()
        out.append(facing * vis / len(samples))
    return torch.stack(out).cpu().numpy()


def face_ownership(q, pos, nrm, face_voxel, strength):
    """q (photos, faces). Returns one label per face; label == number of photos means the multidiffusion fallback."""
    nb = q.shape[0]
    seen = q.max(0) > UNSEEN
    unary = (1 - q / q.max(0).clip(1e-8)).T
    unary[q.T < FORBIDDEN] = 10000
    unary = np.c_[unary, np.where(seen, 10000, 0)]
    unary[~seen, :nb] = 10000
    e = cKDTree(pos.astype(float)).query_pairs(EDGE_RADIUS, output_type='ndarray')
    e = e[face_voxel[e[:, 0]] != face_voxel[e[:, 1]]]
    e = e[seen[e].all(1)]
    dots = (nrm[e[:, 0]] * nrm[e[:, 1]]).sum(1)
    e, w = e[dots > EDGE_MIN_DOT], dots[dots > EDGE_MIN_DOT] ** 2
    deg = np.bincount(e.flatten(), weights=np.repeat(w, 2), minlength=len(pos))
    w = w * .5 * (1 / np.maximum(deg[e[:, 0]], 1e-8) + 1 / np.maximum(deg[e[:, 1]], 1e-8))
    labels, info = optimize(unary.astype(np.float64), e, w, strength, max_cycles=4)
    return np.asarray(labels), dict(seen=float(seen.mean()), edges=int(len(e)), energy=info['energy'][-1])
