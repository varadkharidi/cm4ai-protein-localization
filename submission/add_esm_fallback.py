"""Add the ESM-2 fallback to an existing weights.zip: for sequences whose best BLAST hit in the model vocabulary is weak
(bitscore < 40), the runner takes the vocabulary protein nearest in ESM-2 (35M) embedding space instead.
See esm_fallback/ for the hide-one-out analysis behind the threshold. Nothing else in the package changes."""
import argparse, hashlib, json, os, shutil, tempfile, zipfile
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True, help="existing weights.zip")
ap.add_argument("--run", required=True, help="new run.py")
ap.add_argument("--out", required=True)
ap.add_argument("--esm", default="facebook/esm2_t12_35M_UR50D")
ap.add_argument("--below", type=float, default=40.0)
a = ap.parse_args()

import torch
from transformers import AutoTokenizer, EsmModel

stage = Path(tempfile.mkdtemp(prefix="patch-"))
with zipfile.ZipFile(a.base) as z:
    z.extractall(stage)
labels = json.loads((stage / "vocab_labels.json").read_text())
gene_of = dict(l.rstrip("\n").split("\t") for l in open(stage / "blast/vocab.tsv") if "\t" in l)
accs, seqs, acc = [], [], None
for line in open(stage / "blast/vocab.fasta"):
    if line.startswith(">"):
        acc = line[1:].split()[0]
        accs.append(acc); seqs.append("")
    elif acc:
        seqs[-1] += line.strip()
keep = [i for i, x in enumerate(accs) if gene_of.get(x) in labels]
print(f"vocabulary: {len(accs)} sequences, {len(keep)} with a model label")

dev = "cuda" if torch.cuda.is_available() else "cpu"
tk = AutoTokenizer.from_pretrained(a.esm)
m = EsmModel.from_pretrained(a.esm, add_pooling_layer=False).float().to(dev).eval()
order = sorted(keep, key=lambda i: len(seqs[i]))
emb = {}
with torch.inference_mode():
    for b in range(0, len(order), 16):
        idx = order[b:b + 16]
        enc = tk([seqs[i][:1022] for i in idx], return_tensors="pt", padding=True).to(dev)
        h = m(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].clone()
        mask[:, 0] = 0
        mask[torch.arange(len(idx)), enc["attention_mask"].sum(1) - 1] = 0
        v = ((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).cpu().numpy()
        for i, e in zip(idx, v):
            emb[i] = e
E = np.stack([emb[i] for i in keep]).astype(np.float32)
mu = E.mean(0)
E = E - mu
E /= np.linalg.norm(E, axis=1, keepdims=True)
d = stage / "esm"
d.mkdir(exist_ok=True)
np.save(d / "vocab_emb.npy", E.astype(np.float16))
np.save(d / "vocab_mean.npy", mu)
(d / "vocab_keys.json").write_text(json.dumps([gene_of[accs[i]] for i in keep]))
m.half().save_pretrained(d / "model", safe_serialization=True)
tk.save_pretrained(d / "model")
cfg = json.loads((stage / "config.json").read_text())
cfg["esm_below_bitscore"] = a.below
cfg["esm_model"] = a.esm
(stage / "config.json").write_text(json.dumps(cfg, indent=1))
shutil.copy(a.run, stage / "code/run.py")

with zipfile.ZipFile(a.out, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for f in sorted(stage.rglob("*")):
        if f.is_file() and not f.is_symlink():
            z.write(f, f.relative_to(stage).as_posix())
h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
print(f"bundle {a.out}: {os.path.getsize(a.out) / 1e9:.2f} GB, sha256 {h}")
print("config:", cfg)
shutil.rmtree(stage)
