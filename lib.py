"""CM4AI DREAM: shared helpers (data, pipeline-matched normalization, scoring, fine-tuning)."""
import os, io, json, time, random, tarfile, shutil, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

ROOT = os.environ.get("CM4AI_ROOT", "/tmp/cm4ai")
OUT = os.environ.get("CM4AI_OUT", "/kaggle/working")
HF = "https://huggingface.co/datasets/LundbergLab/CM4AI-DREAM/resolve/main/KOLF-train_v1.0"
CKPT = f"{ROOT}/proticelli_ckpt"
CELLS = f"{ROOT}/cells"
os.makedirs(ROOT, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd):
    log("$", cmd)
    subprocess.run(cmd, shell=True, check=True)


# ---------------------------------------------------------------- data
def get_checkpoints():
    from proticelli import Model
    if not os.path.isdir(f"{CKPT}/checkpoint/unet"):
        Model.download_checkpoints(dest_dir=CKPT)


def manifest():
    p = f"{ROOT}/kolf_train_manifest.csv.gz"
    if not os.path.exists(p):
        urllib.request.urlretrieve(f"{HF}/kolf_train_manifest.csv.gz", p)
    return pd.read_csv(p)


def split(df, n_val_genes=40, seed=0):
    """Gene-level split: every gene of a multi-target antibody lands on the same side."""
    genes = sorted({g for s in df.gene_name.astype(str) for g in s.split(";")})
    val_genes = set(random.Random(seed).sample(genes, n_val_genes))
    is_val = df.gene_name.astype(str).map(lambda s: any(g in val_genes for g in s.split(";")))
    return df[~is_val], df[is_val]


def _fetch(tar_file):
    if os.path.isdir(f"{CELLS}/{tar_file[:-4]}"):
        return True
    url = f"{HF}/tars/{tar_file[:5]}/{tar_file}"
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=600).read()
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                ok = [m for m in t.getmembers() if m.isfile() and ".." not in m.name and not m.name.startswith("/")]
                t.extractall(CELLS, members=ok)
            return True
        except Exception as e:
            log("retry", tar_file, e)
            time.sleep(5 * (attempt + 1))
    return False


def download(tar_files, keep_free_gb=12, workers=8):
    """Download antibody tars until the disk would drop below keep_free_gb free."""
    os.makedirs(CELLS, exist_ok=True)
    todo = list(dict.fromkeys(tar_files))
    got = []
    for i in range(0, len(todo), workers):
        if shutil.disk_usage(ROOT).free / 1e9 < keep_free_gb:
            log(f"disk limit reached after {len(got)} antibodies")
            break
        chunk = todo[i:i + workers]
        with ThreadPoolExecutor(workers) as ex:
            for t, ok in zip(chunk, ex.map(_fetch, chunk)):
                if ok:
                    got.append(t)
        if (i // workers) % 10 == 0:
            log(f"{len(got)}/{len(todo)} antibodies, {shutil.disk_usage(ROOT).free / 1e9:.0f} GB free")
    return got


def have(df):
    """Rows whose antibody tar has been extracted."""
    return df[df.tar_file.map(lambda t: os.path.isdir(f"{CELLS}/{t[:-4]}"))]


def png(path):
    from PIL import Image
    return np.array(Image.open(f"{CELLS}/{path}"))


# ---------------------------------------------------------------- pipeline-matched normalization
def normalize_refs(refs):
    """refs [N,512,512,3] uint8 (MT, nucleus, ER) -> [-1,1] refs + nucleus scales.
    Mirrors normalize_inputs in the organizers' blast-proticelli-example image."""
    from proticelli.data.preprocessing import ImageNormalizer
    normalizer = ImageNormalizer(bit_depth=8)
    stack = np.zeros((*refs.shape[:-1], 4), dtype=np.float32)
    stack[..., [0, 2, 3]] = refs
    scales = []
    for image in stack:
        clip = min(float(np.percentile(image[..., 2], normalizer.percentile)), 255.0)
        if clip <= 0:
            clip = min(float(image.max()), 255.0)
        scale = float(np.clip(image, 0, clip)[..., 2].max())
        if scale <= 0 and clip > 0:
            scale = max(float(np.clip(image, 0, clip).max()), 1.0)
        scales.append(scale)
    return normalizer.transform(stack)[..., [0, 2, 3]], np.asarray(scales, np.float32)


def refs_of(r):
    return np.stack([png(r.microtubules_path), png(r.nucleus_path), png(r.er_path)], -1)


def protein_key(model, gene_names):
    for g in str(gene_names).split(";"):
        try:
            return model._resolve_protein_name(g)
        except Exception:
            pass
    return None


def load_model(ckpt_dir=None, dtype="float16"):
    from proticelli import Model
    return Model(checkpoint_dir=ckpt_dir or f"{CKPT}/checkpoint", vae_dir=f"{CKPT}/vae", dtype=dtype)


def val_cells(val_df, n_per_antibody=2, seed=1):
    return val_df.groupby("antibody_id", group_keys=False).apply(
        lambda g: g.sample(min(len(g), n_per_antibody), random_state=seed))


def predict(model, sub, k=4, steps=50, batch_size=8, seed=1):
    """k independent samples per cell, as raw float predictions in model units (multiply by scale for 0-255)."""
    refs, scales = normalize_refs(np.stack([refs_of(r) for r in sub.itertuples()]))
    keys = list(sub.key)
    out = np.zeros((len(sub), k, 512, 512), np.float16)
    for j in range(k):
        t0 = time.time()
        res = model.predict(list(refs), protein_names=keys, num_inference_steps=steps,
                            batch_size=batch_size, seed=seed + 1000 * j, show_progress=False)
        out[:, j] = np.stack([np.asarray(p, np.float32).squeeze() for p in res.images])
        log(f"sample {j + 1}/{k}: {(time.time() - t0) / len(sub):.2f} s/cell")
    return out, scales


# ---------------------------------------------------------------- scoring (organizer benchmark, masked)
def _sums(p, t):
    d = p - t
    return np.array([np.abs(d).sum(), (d * d).sum(), (p * t).sum(), (p * p).sum(), (t * t).sum(), p.size]), np.abs(d).max()


def bench(pred_imgs, targets, masks):
    """Organizer benchmark score over pixels inside the masks (0-1, higher is better)."""
    S, mx = np.zeros(6), 0.0
    for p, t, m in zip(pred_imgs, targets, masks):
        s, x = _sums(p[m], t[m])
        S += s; mx = max(mx, x)
    a, sq, dot, pp, tt, n = S
    trms = np.sqrt(tt / n)
    comp = dict(mae=1 / (1 + (a / n) / trms), rmse=1 / (1 + np.sqrt(sq / n) / trms),
                maxerr=1 / (1 + mx / trms), cosine=(1 + dot / (np.sqrt(pp) * np.sqrt(tt) + 1e-12)) / 2)
    comp["score"] = float(np.mean(list(comp.values())))
    return {k: round(float(v), 4) for k, v in comp.items()}


def to_uint8(raw, scale, alpha=1.0):
    return np.rint(np.clip(raw.astype(np.float32) * np.float32(scale) * alpha, 0, 255))


# ---------------------------------------------------------------- fine-tuning
GRAD_CKPT = False


def make_dataset(rows, labels):
    import torch
    from torch.utils.data import Dataset

    class KolfDataset(Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            r = rows[i]
            refs, scales = normalize_refs(refs_of(r)[None])
            refs = refs[0]
            target = np.clip(png(r.protein_path).astype(np.float32) / max(float(scales[0]), 1.0), 0, 1.3) * 2 - 1
            if np.random.rand() < 0.5:
                refs, target = refs[:, ::-1], target[:, ::-1]
            k = np.random.randint(4)
            refs, target = np.rot90(refs, k, axes=(0, 1)), np.rot90(target, k)
            return (torch.from_numpy(np.ascontiguousarray(refs)).permute(2, 0, 1).float(),
                    torch.from_numpy(np.ascontiguousarray(target))[None].float(), labels[i])

    return KolfDataset()


def train(model, train_df, out_dir, hours=3.0, batch_size=4, lr=2e-5, warmup=200, label_dropout=0.2,
          save_every_min=30, log_every=100, workers=3):
    import torch
    import bitsandbytes as bnb
    from torch.utils.data import DataLoader
    from proticelli.config.default_config import EDM_CONFIG
    from proticelli.schedulers.edm_scheduler import create_edm_scheduler
    from proticelli.utils.edm_utils import (edm_clean_image_to_model_input,
                                            edm_model_output_to_x_0_hat, edm_loss_weight)

    os.makedirs(out_dir, exist_ok=True)
    train_df = train_df.assign(key=[protein_key(model, g) for g in train_df.gene_name]).dropna(subset=["key"])
    rows = list(train_df.itertuples())
    labels = [model.protein_map[k] for k in train_df.key]
    loader = DataLoader(make_dataset(rows, labels), batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=workers, pin_memory=True, persistent_workers=True)
    log(f"training on {len(rows)} cells / {train_df.antibody_id.nunique()} antibodies for up to {hours} h")

    dev = model.device
    dit, vae = model.model, model.vae
    dit.to(torch.float32).train().requires_grad_(True)
    dit.gradient_checkpointing = GRAD_CKPT
    vae.eval().requires_grad_(False)
    sf = vae.config.scaling_factor / 4
    sched = create_edm_scheduler(sigma_min=EDM_CONFIG["SIGMA_MIN"], sigma_max=EDM_CONFIG["SIGMA_MAX"],
                                 sigma_data=EDM_CONFIG["SIGMA_DATA"], num_train_timesteps=1000,
                                 prediction_type="epsilon")
    sigmas_all = sched.sigmas.to(dev)
    opt = bnb.optim.AdamW8bit(dit.parameters(), lr=lr, betas=(0.95, 0.999), weight_decay=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    step, losses = 0, []

    def save(tag):
        dit.save_pretrained(f"{out_dir}/unet")
        json.dump({"step": step, "tag": tag, "loss_recent": float(np.mean(losses[-500:])) if losses else None,
                   "cells": len(rows), "time": time.strftime("%Y-%m-%d %H:%M")}, open(f"{out_dir}/progress.json", "w"))
        log(f"saved {out_dir}/unet at step {step} ({tag})")

    t_start = t_log = t_save = time.time()
    done = False
    while not done:
        for cond, gt, lab in loader:
            cond, gt, lab = cond.to(dev, non_blocking=True), gt.to(dev, non_blocking=True), lab.to(dev)
            with torch.no_grad():  # fp16 VAE encode; fall back to fp32 if it overflows
                both = torch.cat([cond, gt.repeat(1, 3, 1, 1)])
                with torch.autocast("cuda", dtype=torch.float16):
                    lat = vae.encode(both).latent_dist.sample().float()
                if not torch.isfinite(lat).all():
                    lat = vae.encode(both).latent_dist.sample().float()
                cond_lat, clean = (lat * sf).chunk(2)
            prot = lab * (torch.rand(lab.shape, device=dev) > label_dropout).long()
            cell = torch.zeros_like(lab)
            sig = sigmas_all[torch.randint(0, 1000, (clean.shape[0],), device=dev)].reshape(-1, 1, 1, 1).float()
            x_noisy = torch.randn_like(clean) * sig + clean
            model_in, t_in = edm_clean_image_to_model_input(x_noisy, sig)
            with torch.autocast("cuda", dtype=torch.float16):
                out = dit(torch.cat([model_in, cond_lat], 1), t_in.squeeze(), protein_labels=prot,
                          cell_line_labels=cell, encoder_hidden_states=None).sample
            x0 = edm_model_output_to_x_0_hat(x_noisy, sig, out.float())
            loss = (edm_loss_weight(sig) * (x0 - clean) ** 2).mean()
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / warmup)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            step += 1
            losses.append(loss.item())
            if step % log_every == 0:
                now = time.time()
                log(f"step {step} loss {np.mean(losses[-log_every:]):.4f} {(now - t_log) / log_every:.2f}s/step "
                    f"gpu {torch.cuda.max_memory_allocated() / 1e9:.1f}GB elapsed {(now - t_start) / 3600:.2f}h")
                t_log = now
            if time.time() - t_save > save_every_min * 60:
                save("periodic"); t_save = time.time()
            if time.time() - t_start > hours * 3600:
                done = True
                break
    save("final")
    dit.eval().requires_grad_(False)
    return out_dir


# ---------------------------------------------------------------- guidance + unknown-protein fallback
def enable_cfg(model, w):
    """Classifier-free guidance: out = uncond + w * (cond - uncond); uncond = protein label 0 (as in training dropout)."""
    import types, torch
    dit = model.model
    if not hasattr(dit, "_orig_forward"):
        dit._orig_forward = dit.forward
    orig = dit._orig_forward
    if w == 1.0:
        dit.forward = orig
        return

    def forward(x, t, protein_labels=None, cell_line_labels=None, **kw):
        if protein_labels is None:
            return orig(x, t, protein_labels=protein_labels, cell_line_labels=cell_line_labels, **kw)
        n = x.shape[0]
        t2 = t.repeat(2) if t.dim() > 0 and t.shape[0] == n else t
        cl = torch.cat([cell_line_labels, cell_line_labels]) if cell_line_labels is not None else None
        out = orig(torch.cat([x, x]), t2, protein_labels=torch.cat([protein_labels, torch.zeros_like(protein_labels)]),
                   cell_line_labels=cl, **kw).sample
        c, u = out[:n], out[n:]
        return types.SimpleNamespace(sample=u + w * (c - u))

    dit.forward = forward


VOCAB_DB = f"{ROOT}/vocab_blast/vocab"


def build_vocab_db(model):
    """BLAST database of reviewed human UniProt proteins whose gene name is in the model vocabulary."""
    import gzip, re
    if os.path.exists(VOCAB_DB + ".tsv"):
        return
    os.makedirs(os.path.dirname(VOCAB_DB), exist_ok=True)
    raw = f"{ROOT}/vocab_blast/uniprot_human.fasta.gz"
    if not os.path.exists(raw):
        urllib.request.urlretrieve("https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=fasta"
                                   "&query=%28organism_id%3A9606%29+AND+%28reviewed%3Atrue%29", raw)
    keep, gene_of = [], {}
    with gzip.open(raw, "rt") as f:
        header, seq = None, []
        for line in list(f) + [">END"]:
            if line.startswith(">"):
                if header:
                    m = re.search(r" GN=(\S+)", header)
                    acc = header[1:].split()[0].split("|")[1] if "|" in header else header[1:].split()[0]
                    key = protein_key(model, m.group(1)) if m else None
                    if key:
                        keep.append(f">{acc}\n{''.join(seq)}\n"); gene_of[acc] = key
                header, seq = line.strip(), []
            else:
                seq.append(line.strip())
    open(VOCAB_DB + ".fasta", "w").write("".join(keep))
    sh(f"makeblastdb -in {VOCAB_DB}.fasta -dbtype prot -out {VOCAB_DB} > /dev/null")
    with open(VOCAB_DB + ".tsv", "w") as f:
        f.writelines(f"{a}\t{k}\n" for a, k in gene_of.items())
    log(f"vocab BLAST db: {len(gene_of)} reviewed human proteins whose gene is in the model vocabulary")


_BLAST_CACHE = {}


def blast_key(sequence_path):
    """Nearest in-vocabulary protein by BLAST (best bitscore). Never fails: permissive e-value."""
    if sequence_path in _BLAST_CACHE:
        return _BLAST_CACHE[sequence_path]
    gene_of = dict(l.rstrip("\n").split("\t") for l in open(VOCAB_DB + ".tsv"))
    out = subprocess.run(["blastp", "-query", f"{CELLS}/{sequence_path}", "-db", VOCAB_DB, "-evalue", "1000",
                          "-max_target_seqs", "5", "-outfmt", "6 sseqid bitscore pident", "-num_threads", "2"],
                         capture_output=True, text=True).stdout.split("\n")
    best = None
    for line in out:
        if line.strip():
            acc = line.split("\t")[0].split("|")[1] if "|" in line.split("\t")[0] else line.split("\t")[0]
            if acc in gene_of:
                best = gene_of[acc]; break
    _BLAST_CACHE[sequence_path] = best
    return best
