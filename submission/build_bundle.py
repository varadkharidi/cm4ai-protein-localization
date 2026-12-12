"""Pack the weights archive: model (DiT in float16), VAE, vocabulary BLAST db, label map, config, runner code."""
import argparse, hashlib, json, os, shutil, sys, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="checkpoint dir containing unet/")
ap.add_argument("--vae", required=True)
ap.add_argument("--blast", required=True, help="vocabulary BLAST db prefix (as lib.VOCAB_DB)")
ap.add_argument("--config", required=True, help="JSON string")
ap.add_argument("--scalehead", default=None)
ap.add_argument("--labels", required=True, help="JSON file key -> protein label")
ap.add_argument("--guide-ckpt", default=None, help="weaker model for autoguidance (checkpoint dir containing unet/)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

import torch
from proticelli.models.dit import DiTTransformer2DModel

stage = Path(tempfile.mkdtemp(prefix="bundle-"))
dit = DiTTransformer2DModel.from_pretrained(a.ckpt, subfolder="unet").to(torch.float16)
dit.save_pretrained(stage / "model/checkpoint/unet", safe_serialization=True)
shutil.copytree(a.vae, stage / "model/vae")
if a.guide_ckpt:
    g = DiTTransformer2DModel.from_pretrained(a.guide_ckpt, subfolder="unet").to(torch.float16)
    g.save_pretrained(stage / "model/guide/unet", safe_serialization=True)
    del g
(stage / "blast").mkdir()
prefix = Path(a.blast)
for f in prefix.parent.iterdir():
    if f.name.startswith(prefix.name + ".") and f.is_file():
        shutil.copy(f, stage / "blast" / f.name)
shutil.copy(a.labels, stage / "vocab_labels.json")
cfg = json.loads(a.config)
if a.scalehead:
    shutil.copy(a.scalehead, stage / "scalehead.json")
    cfg["scalehead"] = "scalehead.json"
(stage / "config.json").write_text(json.dumps(cfg, indent=1))
(stage / "code").mkdir()
shutil.copy(HERE / "run.py", stage / "code/run.py")

with zipfile.ZipFile(a.out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for f in sorted(stage.rglob("*")):
        if f.is_file() and not f.is_symlink():
            z.write(f, f.relative_to(stage).as_posix())
h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
print(f"bundle {a.out}: {os.path.getsize(a.out) / 1e9:.2f} GB, sha256 {h}")
print("contents:", sorted({p.relative_to(stage).parts[0] for p in stage.rglob('*')}), "config:", cfg)
shutil.rmtree(stage)
