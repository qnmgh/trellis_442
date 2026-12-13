# Seeing All Sides: multi-view fusion of per-photo TRELLIS generations

TRELLIS combines several input photos during sampling. This module instead shares the sparse structure
across photos, generates appearance from each photo separately, and selects a source photo for every surface
face before baking a textured mesh. No camera poses are required: viewing directions are estimated from
silhouettes, and only pretrained TRELLIS weights are used.

## Steps

1. **Generate** (`generate.py`). Sample one sparse structure from all photos with TRELLIS multidiffusion, run
   the official multidiffusion (MD) and stochastic (STO) second stage as baselines, then run the second stage
   once per photo (and per seed) on the same structure.
2. **Estimate directions** (`estimate_directions.py`). Rank 2,000 directions by silhouette IoU of the
   voxels and refine the best candidates on the MD mesh with Nelder-Mead. Images are compared after the TRELLIS
   crop normalisation, so neither intrinsics nor a look-at point are needed.
3. **Fuse** (`fuse.py`).
   - Each surface voxel gets an outward PCA normal. Voxels one cell thick get a second, opposite face.
   - Photo quality per face: facing term at the estimated direction times visibility averaged over nearby
     directions. Faces are labelled with a Potts energy (alpha-expansion); faces no photo sees fall back to MD.
   - A thin voxel whose two faces have different owners keeps both Gaussian sets. Every Gaussian is rendered
     with a one-sided opacity `alpha * sigmoid(k s n.(c - x)/|c - x|)`, so each set is visible only from its side.
   - Smooth per-photo colour gains in log space reduce brightness steps between owners.
   - The result is baked onto the MD mesh with the official `to_glb`.

## Usage

Run from the repository root after installing TRELLIS (see the main README).

```bash
python -m seeing_all_sides.generate --images photo_a.png photo_b.png photo_c.png --out work/
python -m seeing_all_sides.estimate_directions --work work/
python -m seeing_all_sides.fuse --work work/
```

The fused mesh is `work/fused/fused.glb`; the baselines are `work/baselines/MD.glb` and `STO.glb`.

To try several samples per photo, pass `--photo-seeds 0 1 2` to `generate.py` and edit the `seeds` list in
`work/photos.json` to choose one sample per photo before fusing. `fuse.py --no-gate` and `--no-gains`
disable the one-sided opacity and the colour gains.

For offline use, point `--model` (or `TRELLIS_MODEL`) to a local TRELLIS-image-large snapshot and
`--dinov2-dir` (or `TRELLIS_DINOV2_DIR`) to a local copy of `facebookresearch/dinov2`.

## Files

| File | Content |
|---|---|
| `generate.py` | shared structure, baselines, per-photo latents |
| `estimate_directions.py` | silhouette-based viewing directions |
| `fuse.py` | face ownership, one-sided opacity, colour gains, baking |
| `ownership.py` | face quality and Potts labelling |
| `graph.py` | alpha-expansion with max-flow moves |
| `voxels.py` | normals, visibility, single-layer voxels |
| `gaussians.py` | Gaussian selection and the one-sided opacity |
