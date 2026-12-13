"""Activated Gaussian container used to select and merge Gaussians from several generations."""

import copy

import torch

from .common import GAUSSIANS_PER_VOXEL

C0 = 0.28209479177387814


class Cloud:
    """Activated Gaussian parameters plus the source branch and voxel of every Gaussian."""

    FIELDS = ('xyz', 'scale', 'quat', 'alpha', 'rgb', 'normal', 'branch', 'voxel')

    def __init__(self, xyz, scale, quat, alpha, rgb, normal, branch, voxel):
        self.xyz, self.scale, self.quat, self.alpha, self.rgb = xyz, scale, quat, alpha, rgb
        self.normal, self.branch, self.voxel = normal, branch, voxel

    @staticmethod
    def from_gaussian(g, normal_vox, branch_id):
        n = g.get_xyz.shape[0]
        voxel = torch.arange(n, device=g.get_xyz.device) // GAUSSIANS_PER_VOXEL
        return Cloud(g.get_xyz.float(), g.get_scaling.float(), g.get_rotation.float(),
                     g.get_opacity[:, 0].float(),
                     (0.5 + C0 * g.get_features[:, 0, :].float()).clamp_min(0),
                     normal_vox[voxel], torch.full((n,), branch_id, device=g.get_xyz.device), voxel)

    def select(self, mask):
        return Cloud(*(getattr(self, k)[mask] for k in self.FIELDS))

    @staticmethod
    def cat(clouds):
        return Cloud(*(torch.cat([getattr(c, k) for c in clouds], 0) for k in Cloud.FIELDS))

    def to_gaussian(self, template):
        g = copy.copy(template)
        g.from_xyz(self.xyz)
        kmin = template.mininum_kernel_size
        g.from_scaling(torch.clamp(self.scale, min=kmin * 1.0001 + 1e-8))
        g.from_rotation(self.quat)
        g.from_opacity(self.alpha.clamp(1e-6, 1 - 1e-6)[:, None])
        g._features_dc = ((self.rgb - 0.5) / C0)[:, None, :]
        g._features_rest = None
        return g


def one_sided_class(base, k):
    """Gaussian class whose opacity is multiplied by sigmoid(k * s * n.(c - x)/|c - x|) for camera centre c.

    s = +1 shows a Gaussian from the side its normal points to, s = -1 from the other side, s = 0 disables the gate.
    """
    class OneSidedGaussian(base):
        @property
        def get_opacity(self):
            a = super().get_opacity
            cam = getattr(self, '_cam', None)
            if cam is None:
                return a
            x = self.get_xyz
            v = torch.nn.functional.normalize(cam[None].to(x) - x, dim=-1)
            w = torch.sigmoid(k * self.side * (v * self.side_normal).sum(-1))
            w = torch.where(self.side == 0, torch.ones_like(w), w)
            return a * w[:, None]
    return OneSidedGaussian


def install_camera_hook():
    """Pass the camera centre to one-sided Gaussians whenever TRELLIS renders them (also inside to_glb)."""
    from trellis.renderers import GaussianRenderer
    if getattr(GaussianRenderer.render, '_one_sided_hook', False):
        return
    original = GaussianRenderer.render

    def render(self, g, extr, intr, *args, **kwargs):
        if hasattr(g, 'side'):
            g._cam = (-extr[:3, :3].T @ extr[:3, 3]).float()
        return original(self, g, extr, intr, *args, **kwargs)
    render._one_sided_hook = True
    GaussianRenderer.render = render
