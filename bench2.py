"""Two internal benchmarks, scored with the official cm4ai-evaluate code (one prediction per cell).

  U ("undisclosed-like"): the same 320 cells of 40 held-out genes as before; no KOLF cell of these genes is trained on.
  D ("disclosed-like")  : cells from whole fields of view held out of 40 training antibodies; the protein is trained
                          on, these cells are not. The test set is half each kind (500 disclosed + 400 undisclosed proteins).

  python bench2.py select          (also writes U4/D4: one cell per protein)
  python bench2.py predict --set U --tag T --ckpt DIR [--sampler heun25] [--cfg 1.0] [--target nucleus|self --scalehead F]
  python bench2.py vaert --set U --mode nucleus|self
  python bench2.py real --set U
  python bench2.py score --set U --tags a,b
  python bench2.py pick_sampler
"""
import argparse, csv, glob, json, os, subprocess, sys, time
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib, lib2

BENCH = f"{lib.OUT}/bench2"
SUMMARY = f"{lib.OUT}/summary2.json"
D_PER_AB = 6


def select(which="UD"):
    import bench  # same 320 U cells as rounds 1-2
    os.makedirs(BENCH, exist_ok=True)
    if "U" in which:
        if not os.path.exists(f"{lib.OUT}/bench/cells.csv"):
            bench.select()
        U = pd.read_csv(f"{lib.OUT}/bench/cells.csv")
        U.to_csv(f"{BENCH}/U.csv", index=False)
        lib.log(f"U: {len(U)} cells / {U.antibody_id.nunique()} antibodies")
    if "D" not in which:
        return
    df = lib.have(lib.manifest())
    train_df, _ = lib.split(df)
    hold = lib2.disclosed_holdout(train_df)
    hold.to_csv(f"{BENCH}/holdout_fov_cells.csv", index=False)
    rng = np.random.RandomState(9)
    D = hold.sample(frac=1, random_state=rng).groupby("antibody_id").head(D_PER_AB).sort_values(["antibody_id", "image_key"])
    D.to_csv(f"{BENCH}/D.csv", index=False)
    for name, full in (("U", pd.read_csv(f"{BENCH}/U.csv")), ("D", D)):  # one cell per protein, sampled 4 times
        full.groupby("antibody_id").head(1).to_csv(f"{BENCH}/{name}4.csv", index=False)
    lib.log(f"D: {len(D)} cells / {D.antibody_id.nunique()} "
            f"antibodies from {hold.fov_key.nunique()} held-out fields of view ({len(hold)} cells excluded from training)")


def cells(s):
    return pd.read_csv(f"{BENCH}/{s}.csv")


def write_png(path, arr):
    Image.fromarray(np.asarray(np.rint(np.clip(arr, 0, 255)), np.uint8)).save(path)


def refs_u8(r):
    return np.stack([lib.png(r.microtubules_path), lib.png(r.nucleus_path), lib.png(r.er_path)], -1)


def resolve_labels(model, sub, tag):
    labels, keys = [], []
    for r in sub.itertuples():
        k = lib.protein_key(model, r.gene_name)
        if k is None and os.path.exists(lib.VOCAB_DB + ".tsv"):
            k = lib.blast_key(r.sequence_path)
        keys.append(k)
        labels.append(int(model.protein_map[k]) if k is not None else 0)
    n0 = sum(k is None for k in keys)
    if n0:
        lib.log(f"[{tag}] {n0} cells with no in-vocabulary match -> unconditional sample")
    return labels, keys


def predict(s, tag, ckpt, sampler, cfg, target, scalehead, part, parts, seed, chunk=48, interval=None, guide=None, k=1):
    sub = cells(s).iloc[part::parts]
    model = lib.load_model(ckpt, "float16")
    gdit = None
    if guide:  # autoguidance reference: "pretrained" (ProtiCelli as released) or a checkpoint dir
        gdit = lib.load_model(None if guide == "pretrained" else guide, "float16").model
    labels, keys = resolve_labels(model, sub, tag)
    head = lib2.ScaleHead.load(scalehead) if target == "self" else None
    out_dir = f"{BENCH}/pred/{s}/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    if sampler == "best":
        p = f"{BENCH}/best_sampler.json"
        smp = json.load(open(p))["sampler"] if os.path.exists(p) else "eul50"
    else:
        smp = sampler
    t0 = time.time()
    for j in range(k):  # k independent samples per cell, as the organizers run each model several times per cell
      for b in range(0, len(sub), chunk):
        rows = list(sub.iloc[b:b + chunk].itertuples())
        R = np.stack([refs_u8(r) for r in rows])
        rn, ns = lib.normalize_refs(R)
        pred = lib2.generate(model, rn, labels[b:b + chunk], seed=seed + b + 7919 * j, sampler=smp, cfg=cfg,
                             interval=interval, guide=gdit)
        for i, r in enumerate(rows):
            if head is not None:
                f, _ = lib2.cell_features(R[i], lib2.mask_from_refs(R[i]))
                scale = float(np.exp(head.predict(model, keys[b + i], f))) * float(ns[i])
            else:
                scale = float(ns[i])
            name = r.image_key if k == 1 else f"{r.image_key}__s{j}"
            write_png(f"{out_dir}/{name}.png", pred[i] * scale)
    lib.log(f"[{s}:{tag}] {len(sub)} cells, sampler {smp}, guidance {cfg}, interval {interval}, guide {guide}, target {target}: "
            f"{(time.time() - t0) / max(len(sub) * k, 1):.2f} s/sample, {k} samples per cell")


def vaert(s, mode):
    """Diagnostic ceiling: the real image pushed through the VAE at the given normalisation."""
    sub = cells(s)
    model = lib.load_model(None, "float32")
    tag = f"vaert_{mode}"
    out_dir = f"{BENCH}/pred/{s}/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    for r in sub.itertuples():
        prot = lib.png(r.protein_path)
        if mode == "self":
            denom = lib2.p99_in_mask(prot.astype(np.float32), lib.png(r.mask_path) > 0)
        else:
            denom = float(lib.normalize_refs(refs_u8(r)[None])[1][0])
        write_png(f"{out_dir}/{r.image_key}.png", lib2.vae_roundtrip(model, prot, max(denom, 1.0)))
    lib.log(f"[{s}:{tag}] written")


def real(s):
    df = lib.have(lib.manifest())
    df = df[[os.path.exists(f"{lib.CELLS}/{p}") for p in df.protein_path]]
    sub = cells(s)
    out_dir = f"{BENCH}/pred/{s}/real_other_cell"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.RandomState(11)
    for r in sub.itertuples():
        pool = df[(df.antibody_id == r.antibody_id) & (df.fov_key != r.fov_key) & ~df.image_key.isin({r.image_key})]
        if len(pool) == 0:
            pool = df[(df.antibody_id == r.antibody_id) & (df.image_key != r.image_key)]
        o = pool.sample(1, random_state=rng).iloc[0]
        write_png(f"{out_dir}/{r.image_key}.png", lib.png(o.protein_path))
    lib.log(f"[{s}] real-other-cell reference written")


PANEL = ["subcell_pattern_distance", "subcell_location_divergence", "subcell_energy_score", "brightness_spread_w1",
         "pearson_r", "spearman_r", "ms_ssim", "root_mean_squared_error"]


def score(s, tags):
    sub = cells(s)
    for tag in tags:
        d = f"{BENCH}/pred/{s}/{tag}"
        rows, lines = [], []
        for r in sub.itertuples():
            # one file per cell, or several (<key>__s<j>.png) scored together: the energy score then compares the
            # cell's predictions with each other as well as with the truth, as in the official grading
            preds = [f"{d}/{r.image_key}.png"] if os.path.exists(f"{d}/{r.image_key}.png") else \
                sorted(glob.glob(f"{d}/{r.image_key}__s*.png"))
            for p in preds:
                rows.append((p, r))
                lines.append(dict(prediction_id=os.path.basename(p)[:-4], prediction=p,
                                  ground_truth=f"{lib.CELLS}/{r.protein_path}", mask=f"{lib.CELLS}/{r.mask_path}",
                                  cell_id=r.image_key, group_id=r.antibody_id))
        if not lines:
            lib.log(f"[{s}:{tag}] nothing to score"); continue
        man = f"{d}_manifest.csv"
        with open(man, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(lines[0])); w.writeheader(); w.writerows(lines)
        prefix = f"{BENCH}/eval_{s}_{tag}"
        import fcntl  # one evaluator at a time: two lanes downloading the SubCell weights at once collide
        with open("/tmp/cm4ai_evaluate.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            subprocess.run(["cm4ai-evaluate", man, "-o", prefix, "--metrics", "basic,extended,subcell"],
                           check=False, stdout=subprocess.DEVNULL)
        import bench
        res = {"predictions": len(lines), "phase1_benchmark": bench.bench_score(rows)}
        try:
            groups = list(csv.DictReader(open(f"{prefix}_groups.csv")))
            for col in PANEL:
                vals = [float(g[col]) for g in groups if g.get(col) not in (None, "", "nan")]
                vals = [v for v in vals if np.isfinite(v)]
                if vals:
                    res[col] = round(float(np.mean(vals)), 4)
            res["proteins"] = len(groups)
        except OSError as e:
            res["error"] = str(e)
        import fcntl
        with open(SUMMARY + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            summary = json.load(open(SUMMARY)) if os.path.exists(SUMMARY) else {}
            summary[f"{s}:{tag}"] = res
            json.dump(summary, open(SUMMARY, "w"), indent=1)
        lib.log(f"[{s}:{tag}]", json.dumps(res))
    table()


def table():
    summary = json.load(open(SUMMARY)) if os.path.exists(SUMMARY) else {}
    short = ["pattern", "location", "energy", "bright", "pearson", "spearman", "ms_ssim", "rmse"]
    print("\nINTERNAL BENCHMARK 2 (per-protein means; lower is better for pattern/location/energy/bright/rmse)")
    print("set:tag".ljust(30) + "phase1".rjust(9) + "".join(c.rjust(10) for c in short))
    for tag, res in sorted(summary.items()):
        vals = [res.get("phase1_benchmark", {}).get("masked")] + [res.get(c) for c in PANEL]
        print(tag.ljust(30) + "".join(("" if v is None else f"{v:.4f}").rjust(10 if i else 9) for i, v in enumerate(vals)))
    print("SUMMARY2", json.dumps(summary))


def composite(res, ref):
    """Lower is better: the four things the final score measures (pattern, location, variability/accuracy via the
    energy score, brightness realism), each relative to the real-other-cell reference."""
    keys = ["subcell_pattern_distance", "subcell_location_divergence", "subcell_energy_score", "brightness_spread_w1"]
    return float(np.mean([res[k] / ref[k] for k in keys if k in res and k in ref and ref[k]]))


def pick_sampler():
    summary = json.load(open(SUMMARY))
    ref = summary["U:real_other_cell"]
    cands = {t.split(":")[1].replace("ft4h_", ""): composite(r, ref) for t, r in summary.items()
             if t.startswith("U:ft4h_") and t.replace("U:ft4h_", "") in lib2.SAMPLERS}
    best = min(cands, key=cands.get)
    json.dump({"sampler": best, "composite": cands}, open(f"{BENCH}/best_sampler.json", "w"), indent=1)
    lib.log(f"sampler composite (lower is better): {cands} -> using {best}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "predict", "vaert", "real", "score", "pick_sampler", "table"])
    ap.add_argument("--set", default="U")
    ap.add_argument("--tag")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--sampler", default="eul50")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--target", default="nucleus")
    ap.add_argument("--scalehead", default=None)
    ap.add_argument("--mode", default="nucleus")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--tags", default="")
    ap.add_argument("--interval", default=None, help="lo,hi: apply guidance only for sigma in (lo, hi]")
    ap.add_argument("--k", type=int, default=1, help="samples per cell")
    ap.add_argument("--guide", default=None, help="autoguidance reference model: 'pretrained' or a checkpoint dir")
    a = ap.parse_args()
    if a.cmd == "select":
        select(a.set)
    elif a.cmd == "predict":
        predict(a.set, a.tag, a.ckpt, a.sampler, a.cfg, a.target, a.scalehead, a.part, a.parts,
                a.seed if a.seed is not None else int(time.time()) % 100000,
                interval=tuple(float(v) for v in a.interval.split(",")) if a.interval else None, guide=a.guide, k=a.k)
    elif a.cmd == "vaert":
        vaert(a.set, a.mode)
    elif a.cmd == "real":
        real(a.set)
    elif a.cmd == "score":
        score(a.set, [t for t in a.tags.split(",") if t])
    elif a.cmd == "pick_sampler":
        pick_sampler()
    else:
        table()
