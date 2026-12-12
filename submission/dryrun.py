"""End-to-end dry run of the submission exactly as the WDL command runs it, on cells the model never saw.
Inputs get random file names; one record has a nonsense protein sequence, one has a two-record FASTA."""
import argparse, json, os, random, shutil, string, subprocess, sys, time, uuid
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lib
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True)
ap.add_argument("--cells", required=True, help="csv of cells (e.g. bench2/D.csv)")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--work", default="/tmp/dryrun")
a = ap.parse_args()

work = Path(a.work)
shutil.rmtree(work, ignore_errors=True)
(work / "in").mkdir(parents=True)
sub = pd.read_csv(a.cells).head(a.n)
recs, truth = [], {}
for i, r in enumerate(sub.itertuples()):
    pid = uuid.uuid4().hex[:12]
    rec = {"prediction_id": pid}
    for col, src in [("microtubules_image", r.microtubules_path), ("nucleus_image", r.nucleus_path),
                     ("er_image", r.er_path), ("mask_image", r.mask_path)]:
        dst = work / "in" / f"{uuid.uuid4().hex}.png"
        shutil.copy(f"{lib.CELLS}/{src}", dst)
        rec[col] = str(dst)
    fa = work / "in" / f"{uuid.uuid4().hex}.fasta"
    seq = open(f"{lib.CELLS}/{r.sequence_path}").read()
    if i == 0:
        seq = ">nonsense\n" + "".join(random.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(120)) + "\n"
    if i == 1:
        seq = ">decoy\nMMMMMMMMMMMMMMMMMMMMWWWWWWWWWW\n" + seq
    fa.write_text(seq)
    rec["fasta_file"] = str(fa)
    if i % 2:
        rec["mask_image"] = None
    recs.append(rec)
    truth[pid] = r
manifest = work / "inputs.json"
manifest.write_text(json.dumps(recs))
os.chdir(work)
cmd = f'''set -euo pipefail
WEIGHTS_DIR="$(mktemp -d)"
python3 -m zipfile -e "{a.bundle}" "$WEIGHTS_DIR"
python3 "$WEIGHTS_DIR/code/run.py" --inputs-manifest "{manifest}" --weights-dir "$WEIGHTS_DIR" --seed "$(date +%s)" --output predictions'''
t = time.time()
r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
print(r.stdout[-3000:]); print(r.stderr[-3000:])
el = time.time() - t
files = {p.stem: p for p in (work / "predictions").glob("*.png")}
ok = all(pid in files for pid in truth)
shapes = {np.asarray(Image.open(p)).shape for p in files.values()}
dtypes = {str(np.asarray(Image.open(p)).dtype) for p in files.values()}
empty = sum(np.asarray(Image.open(p)).max() == 0 for p in files.values())
preds = [np.asarray(Image.open(files[pid]), np.float32) for pid in truth]
tgts = [lib.png(truth[pid].protein_path).astype(np.float32) for pid in truth]
masks = [lib.png(truth[pid].mask_path) > 0 for pid in truth]
print(f"DRYRUN exit {r.returncode}; {len(files)}/{len(truth)} predictions, all ids present: {ok}; shapes {shapes}; dtypes {dtypes}; "
      f"empty images {empty}; {el:.0f} s total incl. unzip and model load; phase1 (masked) {lib.bench(preds, tgts, masks)['score']}")
