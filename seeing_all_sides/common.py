"""Pipeline loading and shared constants."""

import os

import torch

DEFAULT_MODEL = 'microsoft/TRELLIS-image-large'
GRID = 64
GAUSSIANS_PER_VOXEL = 32


def add_model_args(ap):
    ap.add_argument('--model', default=os.environ.get('TRELLIS_MODEL', DEFAULT_MODEL),
                    help='Hugging Face id or local snapshot of TRELLIS-image-large')
    ap.add_argument('--dinov2-dir', default=os.environ.get('TRELLIS_DINOV2_DIR'),
                    help='optional local copy of facebookresearch/dinov2 for offline use')


def load_pipeline(model=DEFAULT_MODEL, dinov2_dir=None):
    os.environ.setdefault('SPCONV_ALGO', 'native')
    from trellis.pipelines import TrellisImageTo3DPipeline
    if dinov2_dir is None:
        pipe = TrellisImageTo3DPipeline.from_pretrained(str(model))
    else:
        from unittest.mock import patch
        original = torch.hub.load

        def local_hub(repo, *args, **kwargs):
            if repo != 'facebookresearch/dinov2':
                raise ValueError(repo)
            return original(str(dinov2_dir), *args, source='local', **kwargs)
        with patch.object(torch.hub, 'load', local_hub):
            pipe = TrellisImageTo3DPipeline.from_pretrained(str(model))
    pipe.cuda()
    return pipe


def decode(pipe, feats, coords, kinds=('gaussian',)):
    import trellis.modules.sparse as sp
    with torch.no_grad():
        return pipe.decode_slat(sp.SparseTensor(feats=feats.cuda(), coords=coords), list(kinds))


def bake(gaussians, mesh, seed=0):
    """Official TRELLIS texture baking onto the given mesh."""
    import numpy as np
    from trellis.utils import postprocessing_utils
    np.random.seed(seed)
    torch.manual_seed(seed)
    with torch.enable_grad():
        return postprocessing_utils.to_glb(gaussians, mesh, simplify=0.95, texture_size=1024, verbose=False)
