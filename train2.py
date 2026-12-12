"""Round-2 fine-tuning: HPA replay + EMA + cosine LR, optional intensity-normalised ('self') targets."""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib, lib2

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["train", "all"], default="train")
ap.add_argument("--hours", type=float, default=6.0)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--hpa-frac", type=float, default=0.3)
ap.add_argument("--target", choices=["nucleus", "self"], default="nucleus")
ap.add_argument("--snap", default="", help="comma-separated hours at which to save EMA snapshots")
ap.add_argument("--init", default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()

df = lib.have(lib.manifest())
train_df, _ = lib.split(df)
kolf = df if a.split == "all" else train_df
hold = f"{lib.OUT}/bench2/holdout_fov_cells.csv"
if a.split == "train" and os.path.exists(hold):
    kolf = kolf[~kolf.image_key.isin(set(pd.read_csv(hold).image_key))]
kolf = kolf[[os.path.exists(f"{lib.CELLS}/{p}") and os.path.exists(f"{lib.CELLS}/{m}") for p, m in zip(kolf.protein_path, kolf.mask_path)]]
hpa = lib2.hpa_have(pd.read_csv(f"{lib.OUT}/hpa_subset.csv")) if a.hpa_frac > 0 else None
model = lib.load_model(a.init, dtype="float32")
lib.log(f"initialised from {a.init or 'pretrained ProtiCelli'}; {len(kolf)} KOLF cells available")
lib2.train2(model, kolf, hpa, a.out, hours=a.hours, hpa_frac=a.hpa_frac, target=a.target, lr=a.lr,
            snap_hours=[float(h) for h in a.snap.split(",") if h])
