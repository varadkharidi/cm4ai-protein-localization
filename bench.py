"""Internal validation benchmark on held-out KOLF genes, scored with the official cm4ai-evaluate code.

  python bench.py select                       # fix the benchmark cells (once)
  python bench.py predict --tag T [--ckpt DIR] [--part 0 --parts 2]
  python bench.py real                         # reference: other real cells of the same protein
  python bench.py score                        # cm4ai-evaluate on every tag -> summary.json

Benchmark: every antibody whose genes are all held out of training (gene-level split, as the
organizers recommend), up to CELLS_PER_AB cells each from different fields of view, SEEDS
independent predictions per cell (the challenge runs each model several times per cell).
Results are averaged per protein, then across proteins, like the challenge.
"""
import argparse, csv, glob, json, os, subprocess, sys, time
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib

CELLS_PER_AB = 8
SEEDS = 3
BENCH = f"{lib.OUT}/bench"
CELLS_CSV = f"{BENCH}/cells.csv"


def select():
    df = lib.manifest()
    _, val_df = lib.split(df)
    val_df = lib.have(val_df)
    rng = np.random.RandomState(7)
    picks = []
    for ab, g in val_df.groupby("antibody_id"):
        g = g.sample(frac=1, random_state=rng)
        g = g.drop_duplicates("fov_key").head(CELLS_PER_AB) if g.fov_key.nunique() >= CELLS_PER_AB else g.head(CELLS_PER_AB)
        picks.append(g)
    cells = pd.concat(picks)
    os.makedirs(BENCH, exist_ok=True)
    cells.to_csv(CELLS_CSV, index=False)
    lib.log(f"benchmark: {len(cells)} cells, {cells.antibody_id.nunique()} antibodies, {cells.gene_name.nunique()} gene sets")


def cells():
    return pd.read_csv(CELLS_CSV)


def write_png(path, arr):
    Image.fromarray(np.asarray(arr, np.uint8)).save(path)


def predict(tag, ckpt, part, parts, steps, dtype, cfg=1.0, oov="blast"):
    sub = cells()
    sub = sub.iloc[part::parts]
    model = lib.load_model(ckpt, dtype)
    lib.enable_cfg(model, cfg)
    keys = [lib.protein_key(model, g) for g in sub.gene_name]
    if oov == "blast":
        for i, r in enumerate(sub.itertuples()):
            if keys[i] is None:
                keys[i] = lib.blast_key(r.sequence_path)
                lib.log(f"[{tag}] {r.gene_name} not in vocabulary -> nearest by BLAST: {keys[i]}")
    sub = sub.assign(key=keys)
    miss = sub.key.isna().sum()
    if miss:
        lib.log(f"[{tag}] {miss} cells still have no protein; they get an all-zero prediction")
    out_dir = f"{BENCH}/pred/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    ok = sub.dropna(subset=["key"])
    lib.log(f"[{tag}] {len(ok)} cells x {SEEDS} seeds, guidance {cfg}, {steps} steps")
    raw, scales = lib.predict(model, ok, k=SEEDS, steps=steps, seed=int(time.time()) % 100000) if len(ok) else (None, None)
    for i, r in enumerate(ok.itertuples()):
        for j in range(SEEDS):
            write_png(f"{out_dir}/{r.image_key}_s{j}.png", lib.to_uint8(raw[i, j], scales[i]))
    for r in sub[sub.key.isna()].itertuples():
        for j in range(SEEDS):
            write_png(f"{out_dir}/{r.image_key}_s{j}.png", np.zeros((512, 512)))
    lib.log(f"[{tag}] wrote {len(sub) * SEEDS} predictions to {out_dir}")


def real():
    """Upper reference: real images of OTHER cells of the same antibody used as the 'predictions'.
    The challenge calibrates 1.0 to what another real cell of the same protein achieves."""
    df = lib.have(lib.manifest())
    sub = cells()
    out_dir = f"{BENCH}/pred/real_other_cell"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.RandomState(11)
    for r in sub.itertuples():
        pool = df[(df.antibody_id == r.antibody_id) & (df.fov_key != r.fov_key)]
        if len(pool) < SEEDS:
            pool = df[(df.antibody_id == r.antibody_id) & (df.image_key != r.image_key)]
        for j, o in enumerate(pool.sample(SEEDS, random_state=rng, replace=len(pool) < SEEDS).itertuples()):
            write_png(f"{out_dir}/{r.image_key}_s{j}.png", lib.png(o.protein_path))
    lib.log(f"real-other-cell reference written to {out_dir}")


def bench_score(rows):
    """Phase 1 organizer benchmark score, inside the cell masks and on the full image."""
    preds, tgts, masks = [], [], []
    for pred_path, r in rows:
        preds.append(np.asarray(Image.open(pred_path), np.float32))
        tgts.append(lib.png(r.protein_path).astype(np.float32))
        masks.append(lib.png(r.mask_path) > 0)
    full = [np.ones_like(m) for m in masks]
    return {"masked": lib.bench(preds, tgts, masks)["score"], "full": lib.bench(preds, tgts, full)["score"]}


PANEL = ["subcell_pattern_distance", "subcell_energy_score", "brightness_spread_w1", "pearson_r",
         "spearman_r", "ms_ssim", "root_mean_squared_error"]


def score(tags=None):
    sub = cells()
    path = f"{lib.OUT}/summary.json"
    summary = json.load(open(path)) if os.path.exists(path) else {}
    for d in sorted(glob.glob(f"{BENCH}/pred/*")):
        tag = os.path.basename(d)
        if tags and tag not in tags:
            continue
        rows, lines = [], []
        for r in sub.itertuples():
            for j in range(SEEDS):
                p = f"{d}/{r.image_key}_s{j}.png"
                if not os.path.exists(p):
                    continue
                rows.append((p, r))
                lines.append(dict(prediction_id=f"{r.image_key}_s{j}", prediction=p,
                                  ground_truth=f"{lib.CELLS}/{r.protein_path}", mask=f"{lib.CELLS}/{r.mask_path}",
                                  cell_id=r.image_key, group_id=r.antibody_id))
        if not lines:
            continue
        man = f"{d}_manifest.csv"
        with open(man, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lines[0])); w.writeheader(); w.writerows(lines)
        prefix = f"{BENCH}/eval_{tag}"
        lib.log(f"[{tag}] cm4ai-evaluate on {len(lines)} predictions")
        subprocess.run(["cm4ai-evaluate", man, "-o", prefix, "--metrics", os.environ.get("CM4AI_METRICS", "basic,extended,subcell")], check=False,
                       stdout=subprocess.DEVNULL)
        res = {"predictions": len(lines), "phase1_benchmark": bench_score(rows)}
        try:
            groups = list(csv.DictReader(open(f"{prefix}_groups.csv")))
            for col in PANEL:
                vals = [float(g[col]) for g in groups if g.get(col) not in (None, "")]
                if vals:
                    res[col] = round(float(np.mean(vals)), 4)
            res["proteins"] = len(groups)
        except OSError as e:
            res["error"] = str(e)
        summary[tag] = res
        lib.log(tag, json.dumps(res))
    json.dump(summary, open(path, "w"), indent=1)
    print("\nINTERNAL BENCHMARK (per-protein means; lower is better for distances/errors/spread/energy)")
    cols = ["phase1_benchmark"] + PANEL
    print("tag".ljust(22) + "".join(c[:14].rjust(16) for c in cols))
    for tag, res in summary.items():
        vals = [res.get("phase1_benchmark", {}).get("masked")] + [res.get(c) for c in PANEL]
        print(tag.ljust(22) + "".join(("" if v is None else f"{v:.4f}").rjust(16) for v in vals))
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "predict", "real", "score"])
    ap.add_argument("--tag")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--oov", choices=["blast", "zero"], default="blast")
    ap.add_argument("--tags", default=None, help="comma-separated tags to score (default: all)")
    a = ap.parse_args()
    if a.cmd == "predict":
        predict(a.tag, a.ckpt, a.part, a.parts, a.steps, a.dtype, a.cfg, a.oov)
    elif a.cmd == "score":
        score(a.tags.split(",") if a.tags else None)
    else:
        {"select": select, "real": real}[a.cmd]()
