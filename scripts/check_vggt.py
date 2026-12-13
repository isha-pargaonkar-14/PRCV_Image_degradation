"""
Step 1 smoke test: run VGGT on a folder of images and print what comes out.
Usage:
    python check_vggt.py --img_dir path/to/images --max_frames 8
"""
import argparse
import glob
import os

import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

parser = argparse.ArgumentParser()
parser.add_argument("--img_dir", required=True)
parser.add_argument("--max_frames", type=int, default=8)
args = parser.parse_args()

assert torch.cuda.is_available(), "No GPU found - VGGT needs CUDA for reasonable speed."
device = "cuda"
# bfloat16 on Ampere (A100, RTX 30xx) or newer, float16 otherwise
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

exts = ("*.jpg", "*.JPG", "*.jpeg", "*.png", "*.PNG")
paths = sorted(p for e in exts for p in glob.glob(os.path.join(args.img_dir, e)))
paths = paths[: args.max_frames]
assert len(paths) > 0, f"No images found in {args.img_dir}"
print(f"Using {len(paths)} images, first: {os.path.basename(paths[0])}")

model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
images = load_and_preprocess_images(paths).to(device)  # (S, 3, H, W)
print("Input tensor:", tuple(images.shape))

torch.cuda.reset_peak_memory_stats()
with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
    preds = model(images)

print("\nPrediction keys and shapes:")
for k, v in preds.items():
    if torch.is_tensor(v):
        print(f"  {k:22s} {tuple(v.shape)}  {v.dtype}")

extri, intri = pose_encoding_to_extri_intri(preds["pose_enc"], images.shape[-2:])
print("\nExtrinsics (camera-from-world, OpenCV):", tuple(extri.shape))
print("Intrinsics:", tuple(intri.shape))
print("Frame 0 extrinsic (should be ~identity):\n", extri[0, 0].float().cpu().numpy().round(3))
print(f"\nPeak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
