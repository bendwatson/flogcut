"""Downloads the BiRefNet background-removal model (MIT licence) into models/.

  python download_model.py          full model (best quality, ~900MB, slower)
  python download_model.py --lite   lite model (~220MB, faster on normal PCs)
"""
import os, sys, urllib.request

BASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
FULL = "BiRefNet-general-epoch_244.onnx"
LITE = "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx"

name = LITE if "--lite" in sys.argv else FULL
dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "birefnet.onnx")
os.makedirs(os.path.dirname(dest), exist_ok=True)

def progress(n, bs, total):
    if total > 0:
        print(f"\r  {min(n * bs * 100 // total, 100)}%  ({total // 1048576} MB)", end="", flush=True)

print(f"Downloading {name} ...")
urllib.request.urlretrieve(BASE + name, dest + ".part", progress)
os.replace(dest + ".part", dest)
print(f"\nSaved to {dest}. Restart Flogcut to use it.")
