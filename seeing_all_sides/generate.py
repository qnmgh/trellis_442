"""Step 1: shared sparse structure, TRELLIS baselines and one structured latent per photo and seed.

  python -m seeing_all_sides.generate --images a.png b.png c.png --out work/ [--photo-seeds 0 1 2]

Writes
  structure.pt            sparse structure sampled from all photos with multidiffusion (shared by everything below)
  slat/MD.pt, slat/STO.pt second stage on that structure with the two official multi-image modes
  baselines/MD.glb, baselines/STO.glb
  slat/photo<i>_s<seed>.pt second stage from photo i alone, on the same structure
  photos.json             image order and the seed used per photo by the later steps (default: the first seed)
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .common import add_model_args, load_pipeline, decode, bake

MODES = {'MD': 'multidiffusion', 'STO': 'stochastic'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=0, help='seed of the shared structure and the baselines')
    ap.add_argument('--photo-seeds', type=int, nargs='+', default=[0])
    add_model_args(ap)
    a = ap.parse_args()
    (a.out/'slat').mkdir(parents=True, exist_ok=True)
    (a.out/'baselines').mkdir(exist_ok=True)
    pipe = load_pipeline(a.model, a.dinov2_dir)
    ss_steps = pipe.sparse_structure_sampler_params.get('steps', 25)
    sl_steps = pipe.slat_sampler_params.get('steps', 25)
    with torch.no_grad():
        images = [pipe.preprocess_image(Image.open(p)) for p in a.images]
        cond = pipe.get_cond(images)
        cond['neg_cond'] = cond['neg_cond'][:1]
        torch.manual_seed(a.seed)
        with pipe.inject_sampler_multi_image('sparse_structure_sampler', len(images), ss_steps, mode='multidiffusion'):
            coords = pipe.sample_sparse_structure(cond, 1, {})
        torch.save(coords.cpu(), a.out/'structure.pt')
        print('structure', len(coords), 'voxels', flush=True)
        for tag, mode in MODES.items():
            with pipe.inject_sampler_multi_image('slat_sampler', len(images), sl_steps, mode=mode):
                torch.manual_seed(a.seed)
                slat = pipe.sample_slat(cond, coords)
            torch.save({'feats': slat.feats.float().cpu()}, a.out/'slat'/f'{tag}.pt')
            out = decode(pipe, slat.feats.float(), coords, ('gaussian', 'mesh'))
            bake(out['gaussian'][0], out['mesh'][0], a.seed).export(a.out/'baselines'/f'{tag}.glb')
            print('baseline', tag, flush=True)
        coords = coords.cuda().int()
        for i, img in enumerate(images):
            single = pipe.get_cond([img])
            for s in a.photo_seeds:
                torch.manual_seed(s)
                slat = pipe.sample_slat(single, coords)
                torch.save({'feats': slat.feats.float().cpu()}, a.out/'slat'/f'photo{i}_s{s}.pt')
                print('photo', i, 'seed', s, flush=True)
    (a.out/'photos.json').write_text(json.dumps(dict(images=[str(p) for p in a.images],
                                                     seeds=[a.photo_seeds[0]]*len(images)), indent=1))


if __name__ == '__main__':
    main()
