"""CM4AI DREAM, round 2: HPA replay, EMA + cosine schedule, intensity-normalised targets,
second-order / stochastic samplers, and a generation loop that never needs a protein name.

Builds on lib.py (data paths, reference normalisation, scoring helpers).
"""
import copy, io, json, math, os, tarfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

import lib
from lib import log, ROOT, CELLS

HF_ROOT = "https://huggingface.co/datasets/LundbergLab/CM4AI-DREAM/resolve/main"
HPA_CELLS = f"{ROOT}/hpa_cells"
BASES = {"kolf": CELLS, "hpa": HPA_CELLS}


# ---------------------------------------------------------------- HPA data
def hpa_manifest():
    p = f"{ROOT}/hpa_train_manifest.csv.gz"
    if not os.path.exists(p):
        urllib.request.urlretrieve(f"{HF_ROOT}/HPA-train_v1.0/hpa_train_manifest.csv.gz", p)
    return pd.read_csv(p)


HPA_BUDGET_GB = float(os.environ.get("CM4AI_HPA_BUDGET_GB", 10))
_hpa_bytes = [0]
import threading
_hpa_lock = threading.Lock()


def _fetch_hpa(job):
    """Download one antibody tar (HPA by default) and extract only the selected cells' files (the disk is small)."""
    tar_file, keep = job[:2]
    dest = job[2] if len(job) > 2 else HPA_CELLS
    sub = job[3] if len(job) > 3 else "HPA-train_v1.0"
    if all(os.path.exists(f"{dest}/{p}") for p in list(keep)[:3]):
        return True
    with _hpa_lock:
        if dest == HPA_CELLS and _hpa_bytes[0] > HPA_BUDGET_GB * 1e9:
            return False
    url = f"{HF_ROOT}/{sub}/tars/{tar_file[:5]}/{tar_file}"
    base_keep = {os.path.basename(p): p for p in keep}
    for attempt in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=300).read()
            n = 0
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                for m in t.getmembers():
                    b = os.path.basename(m.name)
                    if m.isfile() and b in base_keep:
                        dst = f"{dest}/{base_keep[b]}"
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        with open(dst, "wb") as f:
                            f.write(t.extractfile(m).read())
                        n += m.size
            if dest == HPA_CELLS:
                with _hpa_lock:
                    _hpa_bytes[0] += n
            return True
        except Exception as e:
            log("retry", tar_file, repr(e)[:120])
            time.sleep(5 * (attempt + 1))
    return False


def hpa_subset(hpa, n_antibodies=1000, cells_per_ab=20, seed=3):
    """Random HPA antibodies, at most cells_per_ab cells each (spread over their cell lines)."""
    rng = np.random.RandomState(seed)
    abs_ = rng.choice(sorted(hpa.antibody_id.unique()), n_antibodies, replace=False)
    sub = hpa[hpa.antibody_id.isin(set(abs_))]
    return sub.sample(frac=1, random_state=rng).groupby("antibody_id").head(cells_per_ab)


def download_hpa(sub, workers=8):
    os.makedirs(HPA_CELLS, exist_ok=True)
    cols = ["protein_path", "nucleus_path", "microtubules_path", "er_path", "mask_path"]
    jobs = [(tf, set(g[cols].values.ravel())) for tf, g in sub.groupby("tar_file")]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        ok = sum(ex.map(_fetch_hpa, jobs))
    log(f"HPA: {ok}/{len(jobs)} antibodies, {_hpa_bytes[0] / 1e9:.1f} GB written in {(time.time() - t0) / 60:.0f} min "
        f"(budget {HPA_BUDGET_GB} GB)")


def download_kolf_cells(sub, workers=8):
    """KOLF tars, extracting only the listed cells (keeps total disk use well under Kaggle's ~100 GB)."""
    os.makedirs(CELLS, exist_ok=True)
    cols = ["protein_path", "nucleus_path", "microtubules_path", "er_path", "mask_path", "sequence_path"]
    jobs = [(tf, set(g[cols].values.ravel()), CELLS, "KOLF-train_v1.0") for tf, g in sub.groupby("tar_file")]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        ok = sum(ex.map(_fetch_hpa, jobs))
    log(f"KOLF: {ok}/{len(jobs)} antibodies, {len(sub)} cells in {(time.time() - t0) / 60:.0f} min")


def hpa_have(df):
    return df[[os.path.exists(f"{HPA_CELLS}/{p}") and os.path.exists(f"{HPA_CELLS}/{m}")
               for p, m in zip(df.protein_path, df.mask_path)]]


def img(base, path):
    from PIL import Image
    a = np.array(Image.open(f"{base}/{path}"))
    if a.ndim == 3:
        a = a[..., 0]
    if a.dtype == np.uint16:
        a = (a / 257.0).round().astype(np.uint8)
    return a


def p99_in_mask(x, mask):
    v = x[mask] if mask is not None and mask.any() else x.ravel()
    return float(np.percentile(v, 99.0)) if v.size else 0.0


# ---------------------------------------------------------------- held-out FOVs of training genes ("disclosed" benchmark)
def disclosed_holdout(train_df, n_antibodies=40, seed=5):
    """Pick antibodies of training genes and hold out one whole field of view of each (never trained on).
    Every KOLF antibody was imaged in two fields of view (~100 cells each); the other one stays in training.
    Mirrors the test set's 500 disclosed proteins: same proteins as training, unseen cells."""
    rng = np.random.RandomState(seed)
    rows = []
    for ab in rng.permutation(sorted(train_df.antibody_id.unique())):
        g = train_df[train_df.antibody_id == ab]
        counts = g.fov_key.value_counts()
        if len(counts) < 2 or (counts >= 6).sum() < 2:
            continue
        rows.append(g[g.fov_key == rng.choice(sorted(counts.index))])
        if len(rows) == n_antibodies:
            break
    return pd.concat(rows)


# ---------------------------------------------------------------- training
def cell_line_labels(model, names):
    """Map HPA cell-line names to the model's cell-line labels; None if unknown or the null label."""
    from proticelli.model import _resolve_cell_line
    cmap = model.cellline_map
    lower = {k.lower(): k for k in cmap}
    out = {}
    for n in set(names):
        k = n if n in cmap else _resolve_cell_line(n, cmap, lower)
        out[n] = cmap[k] if k is not None and cmap[k] != 0 else None
    return out


def make_dataset(rows, target="nucleus", hflip=True):
    """rows: list of dicts with base, paths, protein label, cell-line label.
    target 'nucleus': protein / nucleus scale (ProtiCelli's convention).
    target 'self'   : protein / its own in-mask 99th percentile (full dynamic range for dim proteins)."""
    import torch
    from torch.utils.data import Dataset

    class DS(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            r = rows[i]
            b = r["base"]
            refs = np.stack([img(b, r["microtubules_path"]), img(b, r["nucleus_path"]), img(b, r["er_path"])], -1)
            refs, scales = lib.normalize_refs(refs[None])
            refs = refs[0]
            prot = img(b, r["protein_path"]).astype(np.float32)
            if target == "self":
                mask = img(b, r["mask_path"]) > 0
                denom = max(p99_in_mask(prot, mask), 1.0)
            else:
                denom = max(float(scales[0]), 1.0)
            t = np.clip(prot / denom, 0, 1.3) * 2 - 1
            if hflip and np.random.rand() < 0.5:
                refs, t = refs[:, ::-1], t[:, ::-1]
            k = np.random.randint(4)
            refs, t = np.rot90(refs, k, axes=(0, 1)), np.rot90(t, k)
            return (torch.from_numpy(np.ascontiguousarray(refs)).permute(2, 0, 1).float(),
                    torch.from_numpy(np.ascontiguousarray(t))[None].float(), r["label"], r["cell"])

    return DS()


def rows_of(model, df, base, cell_map=None):
    df = df.assign(key=[lib.protein_key(model, g) for g in df.gene_name]).dropna(subset=["key"])
    out = []
    for r in df.itertuples():
        cell = 0
        if cell_map is not None:
            cell = cell_map.get(r.cell_line)
            if cell is None:
                continue
        out.append(dict(base=base, microtubules_path=r.microtubules_path, nucleus_path=r.nucleus_path,
                        er_path=r.er_path, protein_path=r.protein_path, mask_path=r.mask_path,
                        label=int(model.protein_map[r.key]), cell=int(cell)))
    return out


def train2(model, kolf_df, hpa_df, out_dir, hours=6.0, hpa_frac=0.3, target="nucleus", batch_size=4,
           lr=3e-5, lr_min_frac=0.1, warmup=300, label_dropout=0.2, ema_decay=0.9995, snap_hours=(),
           log_every=100, workers=3, max_steps=None, device=None):
    """Fine-tune with HPA replay, cosine LR decay (time-based) and an EMA copy of the weights.
    EMA snapshots are written to out_dir/ema_<h>h/unet at each hour in snap_hours, and at the end."""
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler, ConcatDataset
    from proticelli.config.default_config import EDM_CONFIG
    from proticelli.schedulers.edm_scheduler import create_edm_scheduler
    from proticelli.utils.edm_utils import (edm_clean_image_to_model_input,
                                            edm_model_output_to_x_0_hat, edm_loss_weight)
    try:
        import bitsandbytes as bnb
        make_opt = lambda p: bnb.optim.AdamW8bit(p, lr=lr, betas=(0.95, 0.999), weight_decay=1e-6)
    except Exception:
        make_opt = lambda p: torch.optim.AdamW(p, lr=lr, betas=(0.95, 0.999), weight_decay=1e-6)

    os.makedirs(out_dir, exist_ok=True)
    k_rows = rows_of(model, kolf_df, CELLS)
    h_rows = []
    if hpa_df is not None and len(hpa_df) and hpa_frac > 0:
        cmap = cell_line_labels(model, hpa_df.cell_line.unique())
        dropped = sorted(n for n, v in cmap.items() if v is None)
        if dropped:
            log(f"HPA cell lines without a usable label (skipped): {dropped}")
        h_rows = rows_of(model, hpa_df, HPA_CELLS, cmap)
    parts = [make_dataset(k_rows, target)] + ([make_dataset(h_rows, target)] if h_rows else [])
    ds = ConcatDataset(parts)
    f = hpa_frac if h_rows else 0.0
    weights = [(1 - f) / len(k_rows)] * len(k_rows) + ([f / len(h_rows)] * len(h_rows) if h_rows else [])
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), num_samples=2_000_000, replacement=True)
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=True, num_workers=workers,
                        pin_memory=True, persistent_workers=workers > 0)
    log(f"training: {len(k_rows)} KOLF cells + {len(h_rows)} HPA cells (HPA share {f:.0%}), target={target}, "
        f"{hours} h, lr {lr} cosine to {lr * lr_min_frac:.1e}, EMA {ema_decay}")

    dev = device or model.device
    dit, vae = model.model, model.vae
    dit.to(dev, torch.float32).train().requires_grad_(True)
    vae.eval().requires_grad_(False)
    sf = vae.config.scaling_factor / 4
    # EMA copy kept in CPU memory (float32), updated every EMA_EVERY steps: no extra GPU memory
    ema = copy.deepcopy(dit).to("cpu").eval().requires_grad_(False)
    params = [p for p in dit.parameters()]
    eparams = [p for p in ema.parameters()]
    EMA_EVERY = 8
    sched = create_edm_scheduler(sigma_min=EDM_CONFIG["SIGMA_MIN"], sigma_max=EDM_CONFIG["SIGMA_MAX"],
                                 sigma_data=EDM_CONFIG["SIGMA_DATA"], num_train_timesteps=1000,
                                 prediction_type="epsilon")
    sigmas_all = sched.sigmas.to(dev).float()
    sigmas_all = sigmas_all[sigmas_all > 0]  # the schedule ends with sigma = 0, which gives log(0) / 0-weight NaNs
    opt = make_opt(params)
    cuda = str(dev).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    step, losses = 0, []
    snaps = sorted(float(h) for h in snap_hours)

    def save_ema(name):
        ema.save_pretrained(f"{out_dir}/{name}/unet")
        json.dump({"step": step, "hours": round((time.time() - t_start) / 3600, 2), "target": target,
                   "hpa_frac": f, "loss_recent": float(np.mean(losses[-500:])) if losses else None,
                   "time": time.strftime("%Y-%m-%d %H:%M")}, open(f"{out_dir}/{name}/progress.json", "w"))
        log(f"saved EMA weights {out_dir}/{name} at step {step}")

    t_start = t_log = time.time()
    total = hours * 3600
    done = False
    while not done:
        for cond, gt, lab, cell in loader:
            cond, gt = cond.to(dev, non_blocking=True), gt.to(dev, non_blocking=True)
            lab, cell = lab.to(dev), cell.to(dev)
            with torch.no_grad():
                both = torch.cat([cond, gt.repeat(1, 3, 1, 1)])
                with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                    lat = vae.encode(both).latent_dist.sample().float()
                if not torch.isfinite(lat).all():
                    lat = vae.encode(both).latent_dist.sample().float()
                cond_lat, clean = (lat * sf).chunk(2)
            keep = (torch.rand(lab.shape, device=dev) > label_dropout).long()
            prot = lab * keep  # null protein label 0 = the unconditional branch used for guidance
            sig = sigmas_all[torch.randint(0, len(sigmas_all), (clean.shape[0],), device=dev)].reshape(-1, 1, 1, 1)
            x_noisy = torch.randn_like(clean) * sig + clean
            model_in, t_in = edm_clean_image_to_model_input(x_noisy, sig)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                out = dit(torch.cat([model_in, cond_lat], 1), t_in.flatten(), protein_labels=prot,
                          cell_line_labels=cell, encoder_hidden_states=None).sample
            x0 = edm_model_output_to_x_0_hat(x_noisy, sig, out.float())
            loss = (edm_loss_weight(sig) * (x0 - clean) ** 2).mean()
            if not torch.isfinite(loss):  # never let a bad batch touch the weights or the loss scale
                opt.zero_grad(set_to_none=True)
                n_bad = locals().get("n_bad", 0) + 1
                log(f"skipped non-finite batch at step {step} ({n_bad} so far)")
                continue
            frac = min(1.0, (time.time() - t_start) / total)
            cur = lr * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + math.cos(math.pi * frac)))
            cur *= min(1.0, (step + 1) / warmup)
            for g in opt.param_groups:
                g["lr"] = cur
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % EMA_EVERY == 0:
                d = min(ema_decay, (1 + step) / (10 + step)) ** EMA_EVERY
                with torch.no_grad():
                    torch._foreach_mul_(eparams, d)
                    torch._foreach_add_(eparams, [p.detach().to("cpu", torch.float32) for p in params], alpha=1 - d)
            losses.append(loss.item())
            if step % log_every == 0:
                now = time.time()
                mem = torch.cuda.max_memory_allocated() / 1e9 if cuda else 0
                log(f"step {step} loss {np.mean(losses[-log_every:]):.4f} lr {cur:.2e} {(now - t_log) / log_every:.2f}s/step "
                    f"gpu {mem:.1f}GB elapsed {(now - t_start) / 3600:.2f}h")
                t_log = now
            el = (time.time() - t_start) / 3600
            while snaps and el >= snaps[0]:
                save_ema(f"ema_{snaps.pop(0):g}h")
            if el * 3600 > total or (max_steps and step >= max_steps):
                done = True
                break
    save_ema("ema_final")
    dit.eval().requires_grad_(False)
    return out_dir


# ---------------------------------------------------------------- samplers + generation
SAMPLERS = {
    "eul50": dict(kind="euler", steps=50, churn=0.0),
    "eul50c": dict(kind="euler", steps=50, churn=20.0),
    "heun25": dict(kind="heun", steps=25, churn=0.0),
    "heun25c": dict(kind="heun", steps=25, churn=20.0),
    "heun35": dict(kind="heun", steps=35, churn=0.0),
}


@__import__("torch").no_grad()
def sample(dit, sigmas, refs_lat, labels, cells, gen, kind="euler", churn=0.0, s_tmin=0.05, s_tmax=50.0,
           s_noise=1.0, cfg=1.0, wdt=None, interval=None, guide=None):
    """EDM sampling (Karras et al. 2022, Alg. 2): Euler or Heun, optional stochastic churn, optional
    classifier-free guidance against the null protein label 0. Latents are kept in float32."""
    import torch
    from proticelli.utils.edm_utils import edm_clean_image_to_model_input, edm_model_output_to_x_0_hat
    B = refs_lat.shape[0]
    dev = refs_lat.device
    wdt = wdt or refs_lat.dtype
    refs_lat = refs_lat.to(wdt)
    n = len(sigmas) - 1

    def denoise(x, s):
        sv = torch.full((B, 1, 1, 1), float(s), device=dev)
        mi, t = edm_clean_image_to_model_input(x, sv)
        inp = torch.cat([mi.to(wdt), refs_lat], 1)
        t = t.flatten().to(wdt)
        # guidance weight at this noise level: only inside the interval (lo, hi] if one is given
        # (Kynkaenniemi et al. 2024); the reference is the unconditional branch (classifier-free guidance)
        # or, with `guide`, a weaker model's conditional prediction (autoguidance, Karras et al. 2024)
        g = cfg if (interval is None or interval[0] < float(s) <= interval[1]) else 1.0
        if g != 1.0 and guide is None:
            out = dit(torch.cat([inp, inp]), torch.cat([t, t]),
                      protein_labels=torch.cat([labels, torch.zeros_like(labels)]),
                      cell_line_labels=torch.cat([cells, cells]), encoder_hidden_states=None).sample.float()
            c, u = out[:B], out[B:]
            out = u + g * (c - u)
        elif g != 1.0:
            c = dit(inp, t, protein_labels=labels, cell_line_labels=cells, encoder_hidden_states=None).sample.float()
            u = guide(inp, t, protein_labels=labels, cell_line_labels=cells, encoder_hidden_states=None).sample.float()
            out = u + g * (c - u)
        else:
            out = dit(inp, t, protein_labels=labels, cell_line_labels=cells, encoder_hidden_states=None).sample.float()
        return edm_model_output_to_x_0_hat(x, sv, out)

    x = torch.randn((B, 16, refs_lat.shape[2], refs_lat.shape[3]), generator=gen, device=dev, dtype=torch.float32)
    x = x * float(sigmas[0])
    for i in range(n):
        s, s_next = float(sigmas[i]), float(sigmas[i + 1])
        gamma = min(churn / n, 2 ** 0.5 - 1) if (churn > 0 and s_tmin <= s <= s_tmax) else 0.0
        s_hat = s * (1 + gamma)
        if gamma > 0:
            x = x + torch.randn(x.shape, generator=gen, device=dev, dtype=x.dtype) * s_noise * (s_hat ** 2 - s ** 2) ** 0.5
        d = (x - denoise(x, s_hat)) / s_hat
        x_next = x + (s_next - s_hat) * d
        if kind == "heun" and s_next > 0:
            d2 = (x_next - denoise(x_next, s_next)) / s_next
            x_next = x + (s_next - s_hat) * 0.5 * (d + d2)
        x = x_next
    return x


def sigmas_for(model, steps):
    import torch
    sch = model.scheduler
    sch.set_timesteps(steps)
    s = sch.sigmas.detach().float().cpu()
    if len(s) == steps:
        s = torch.cat([s, torch.zeros(1)])
    return s[: steps + 1]


@__import__("torch").no_grad()
def generate(model, refs_norm, labels, seed, sampler="eul50", cfg=1.0, batch_size=8, cells=None, interval=None,
             guide=None):
    """refs_norm: [N,512,512,3] float in [-1,1] (lib.normalize_refs). labels: protein label ints (0 = unconditional).
    Returns decoded predictions [N,512,512] float32 in [0, 1.3] (ProtiCelli units)."""
    import torch
    cfg_s = SAMPLERS[sampler] if isinstance(sampler, str) else sampler
    dit, vae = model.model, model.vae
    dev = model.device
    wdt = next(dit.parameters()).dtype
    vae.to(torch.float32)  # ProtiCelli decodes in float32; keep the VAE there
    sf = vae.config.scaling_factor / 4
    sig = sigmas_for(model, cfg_s["steps"])
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    out = np.zeros((len(refs_norm), 512, 512), np.float32)
    for b in range(0, len(refs_norm), batch_size):
        r = torch.from_numpy(np.ascontiguousarray(refs_norm[b:b + batch_size])).permute(0, 3, 1, 2).float().to(dev)
        lab = torch.tensor(labels[b:b + batch_size], device=dev, dtype=torch.long)
        cl = torch.tensor(cells[b:b + batch_size] if cells is not None else [0] * len(lab), device=dev, dtype=torch.long)
        vdt = torch.float32
        ref_lat = vae.encode(r.to(vdt)).latent_dist.sample(generator=gen).float() * sf
        lat = sample(dit, sig, ref_lat, lab, cl, gen, kind=cfg_s["kind"], churn=cfg_s["churn"], cfg=cfg, wdt=wdt,
                     interval=interval, guide=guide)
        for i in range(0, lat.shape[0], 4):
            z = lat[i:i + 4, :16].float() * 4 / vae.config.scaling_factor
            dec = vae.decode(z).sample.float()
            dec = (dec / 2 + 0.5).clamp(0, 1.3).mean(dim=1)
            out[b + i:b + i + len(dec)] = dec.cpu().numpy()
    return out


@__import__("torch").no_grad()
def vae_roundtrip(model, prot_u8, denom):
    """Encode -> decode a real protein image at a given normalisation (diagnostic: the VAE's ceiling)."""
    import torch
    vae = model.vae
    vdt = next(vae.parameters()).dtype
    t = np.clip(prot_u8.astype(np.float32) / max(denom, 1.0), 0, 1.3) * 2 - 1
    x = torch.from_numpy(t)[None, None].repeat(1, 3, 1, 1).to(model.device, vdt)
    z = vae.encode(x).latent_dist.mode()
    dec = vae.decode(z).sample.float()
    dec = (dec / 2 + 0.5).clamp(0, 1.3).mean(dim=1)[0].cpu().numpy()
    return np.rint(np.clip(dec * denom, 0, 255))


# ---------------------------------------------------------------- scale head for intensity-normalised models
def cell_features(refs_u8, mask):
    """refs_u8 [512,512,3] (MT, nucleus, ER) uint8 -> small vector of intensity features."""
    _, ns = lib.normalize_refs(refs_u8[None])
    ns = max(float(ns[0]), 1.0)
    m = mask if mask is not None and mask.any() else np.ones(refs_u8.shape[:2], bool)
    f = [np.log(ns)]
    for c in range(3):
        v = refs_u8[..., c][m].astype(np.float32)
        f += [np.log1p(np.percentile(v, 99)) - np.log(ns), np.log1p(v.mean()) - np.log(ns)]
    f.append(np.log(m.sum() + 1.0))
    return np.array(f, np.float32), ns


def mask_from_refs(refs_u8):
    """The runner is not guaranteed a mask; use a nucleus/ER/MT foreground proxy for features."""
    s = refs_u8.astype(np.float32).sum(-1)
    thr = np.percentile(s, 50)
    return s > thr


class ScaleHead:
    """Predicts log(protein in-mask p99 / nucleus scale) from reference-channel features plus a per-protein
    offset (learned from training cells) or, for proteins without KOLF cells, a ridge regression on the
    model's protein embedding."""

    def __init__(self, d):
        self.d = d

    @staticmethod
    def fit(model, df, n_cells=20000, seed=0, workers=4):
        from concurrent.futures import ProcessPoolExecutor
        sub = df.sample(min(n_cells, len(df)), random_state=seed)
        sub = sub.assign(key=[lib.protein_key(model, g) for g in sub.gene_name]).dropna(subset=["key"])
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_scale_row, [(r.microtubules_path, r.nucleus_path, r.er_path, r.protein_path, r.mask_path)
                                           for r in sub.itertuples()], chunksize=64))
        X = np.stack([r[0] for r in res]); y = np.array([r[1] for r in res])
        keys = np.array(sub.key)
        # within-protein regression on cell features
        mu_y = pd.Series(y).groupby(keys).transform("mean").values
        Xm = pd.DataFrame(X).groupby(keys).transform("mean").values
        A = X - Xm; b = y - mu_y
        coef = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ b)
        resid = y - X @ coef
        mu = pd.Series(resid).groupby(keys).agg(["mean", "count"])
        glob = float(resid.mean())
        shrink = mu["count"] / (mu["count"] + 5.0)
        mu_s = glob + shrink * (mu["mean"] - glob)
        emb = protein_embedding_table(model)
        E = np.stack([emb[model.protein_map[k]] for k in mu_s.index])
        Em, Es = E.mean(0), E.std(0) + 1e-6
        Z = (E - Em) / Es
        t = mu_s.values - glob
        best = None
        for alpha in [10, 30, 100, 300, 1000, 3000]:  # 5-fold CV over proteins
            idx = np.random.RandomState(1).permutation(len(Z)); folds = np.array_split(idx, 5); err = 0
            for fo in folds:
                tr = np.setdiff1d(idx, fo)
                w = np.linalg.solve(Z[tr].T @ Z[tr] + alpha * np.eye(Z.shape[1]), Z[tr].T @ t[tr])
                err += ((Z[fo] @ w - t[fo]) ** 2).sum()
            if best is None or err < best[0]:
                best = (err, alpha)
        alpha = best[1]
        w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ t)
        r2_cv = 1 - best[0] / max(((t - t.mean()) ** 2).sum(), 1e-9)
        log(f"scale head: {len(y)} cells, {len(mu_s)} proteins; cell-feature fit R2 "
            f"{1 - ((b - A @ coef) ** 2).sum() / ((b ** 2).sum() + 1e-9):.2f}; protein-embedding ridge (alpha {alpha}) CV R2 {r2_cv:.2f}")
        return ScaleHead(dict(coef=coef.tolist(), glob=glob, mu={k: float(v) for k, v in mu_s.items()},
                              emb_mean=Em.tolist(), emb_std=Es.tolist(), w=w.tolist(), alpha=alpha, cv_r2=float(r2_cv)))

    def offset(self, model, key, emb=None):
        d = self.d
        if key in d["mu"]:
            return d["mu"][key]
        if key is None:
            return d["glob"]
        emb = protein_embedding_table(model) if emb is None else emb
        z = (emb[model.protein_map[key]] - np.array(d["emb_mean"])) / np.array(d["emb_std"])
        return d["glob"] + float(z @ np.array(d["w"]))

    def predict(self, model, key, feats):
        return float(np.asarray(feats) @ np.array(self.d["coef"]) + self.offset(model, key))

    def save(self, path):
        json.dump(self.d, open(path, "w"))

    @staticmethod
    def load(path):
        return ScaleHead(json.load(open(path)))


def _scale_row(args):
    mt, nu, er, pr, mk = args
    refs = np.stack([img(CELLS, mt), img(CELLS, nu), img(CELLS, er)], -1)
    f, ns = cell_features(refs, mask_from_refs(refs))
    prot = img(CELLS, pr).astype(np.float32)
    mask = img(CELLS, mk) > 0
    return f, float(np.log(max(p99_in_mask(prot, mask), 1.0) / ns))


_EMB = {}


def protein_embedding_table(model):
    key = id(model.model)
    if key not in _EMB:
        t = model.model.emb_protein_labels.class_embedder.embedding_table.weight.detach().float().cpu().numpy()
        _EMB[key] = t
    return _EMB[key]
