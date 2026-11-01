"""Execute the official multi-image example with local weights/Scratch output."""
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import torch
from PIL import Image

REPO = Path('/home/shaokai/trellis_442')
ROOT = Path('/scratch/eecs442f26_class_root/eecs442f26_class/shaokai/trellis_442')
OUTPUT = ROOT / 'outputs' / time.strftime('official-multi-%Y%m%d-%H%M%S')
OUTPUT.mkdir(parents=True, exist_ok=False)
original = (REPO / 'example_multi_image.py').read_text()
old_model = 'TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")'
assert original.count(old_model) == 1
assert original.count('"sample_multi.mp4"') == 1
source = original.replace(old_model, f'TrellisImageTo3DPipeline.from_pretrained({str(ROOT / "models/TRELLIS-image-large")!r})')
source = source.replace('"sample_multi.mp4"', repr(str(OUTPUT / 'sample_multi.mp4')))
(OUTPUT / 'executed-example.py').write_text(source)
os.chdir(REPO)
sys.path.insert(0, str(REPO))
print('OUTPUT_DIR', OUTPUT, flush=True)
torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
namespace = {'__name__': '__main__', '__file__': str(REPO / 'example_multi_image.py')}
exec(compile(source, str(REPO / 'example_multi_image.py'), 'exec'), namespace)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
outputs = namespace['outputs']
outputs['gaussian'][0].save_ply(str(OUTPUT / 'gaussian.ply'))
mesh = outputs['mesh'][0]
import trimesh
trimesh.Trimesh(mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy(), process=False).export(OUTPUT / 'mesh.ply')
gs_frames, mesh_frames = namespace['video_gs'], namespace['video_mesh']
indices = [0, len(gs_frames)//4, len(gs_frames)//2, 3*len(gs_frames)//4]
width, height = Image.fromarray(gs_frames[0]).size
preview = Image.new('RGB', (width*4, height*2))
for col, idx in enumerate(indices):
    preview.paste(Image.fromarray(gs_frames[idx]).convert('RGB'), (col*width, 0))
    preview.paste(Image.fromarray(mesh_frames[idx]).convert('RGB'), (col*width, height))
preview.save(OUTPUT / 'preview.png')
summary = {
    'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(),
    'official_example_sha256': hashlib.sha256(original.encode()).hexdigest(),
    'changes_to_example': ['local pretrained model path', 'Scratch video output path'],
    'model_load_generation_and_render_seconds': elapsed,
    'torch_peak_allocated_gib': torch.cuda.max_memory_allocated()/1024**3,
    'gaussian_count': len(outputs['gaussian'][0].get_xyz),
    'mesh_vertices': len(mesh.vertices), 'mesh_faces': len(mesh.faces),
}
(OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary, indent=2), flush=True)
print('OFFICIAL_MULTI_IMAGE_TEST_COMPLETE', flush=True)
