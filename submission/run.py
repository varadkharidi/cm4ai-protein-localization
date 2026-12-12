"""CM4AI DREAM Challenge - Protein Localization Prediction: submission runner.

Runs inside the organizers' public ProtiCelli image (Python, torch, diffusers, proticelli, BLAST+).
Everything specific to this entry travels in the weights archive next to this file:

  config.json                 sampler / guidance / target settings
  model/checkpoint/unet/      fine-tuned ProtiCelli DiT
  model/vae/                  ProtiCelli VAE
  blast/vocab.*               BLAST db of reviewed human proteins whose gene is in the model vocabulary
  blast/vocab.tsv             accession -> vocabulary key
  vocab_labels.json           vocabulary key -> protein label
  scalehead.json              (only for intensity-normalised models)

Contract: one <prediction_id>.png (512x512 uint8) for every input record, always. A record whose protein
cannot be matched gets an unconditional sample; a record that cannot be read gets an empty image.
File names are never parsed; the protein comes only from the FASTA sequence.
"""
import argparse, json, math, os, re, shutil, subprocess, sys, tempfile, time, traceback
from pathlib import Path

import numpy as np
from PIL import Image


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- inputs
def read_manifest(path):
    items = json.loads(Path(path).read_text())
    if isinstance(items, dict):
        items = items.get("inputs", items.get("records", []))
    return items


def read_gray(path):
    p = Path(path)
    if p.suffix.lower() in (".tif", ".tiff"):
        try:
            import tifffile
            a = np.asarray(tifffile.imread(str(p)))
        except Exception:
            a = np.asarray(Image.open(p))
    else:
        a = np.asarray(Image.open(p))
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (1, 3, 4) else a[0]
    if a.dtype == np.uint16:
        a = np.rint(a / 257.0)
    elif a.dtype != np.uint8:
        a = np.clip(a, 0, 255)
    a = a.astype(np.uint8)
    if a.shape != (512, 512):
        a = np.asarray(Image.fromarray(a).resize((512, 512), Image.BILINEAR))
    return a


def read_fasta(path):
    seqs, cur = [], None
    for line in Path(path).read_text(errors="ignore").splitlines():
        line = line.strip()
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
            cur = []
        elif line:
            if cur is None:
                cur = []
            cur.append(re.sub(r"[^A-Za-z*]", "", line).upper())
    if cur:
        seqs.append("".join(cur))
    return [s.rstrip("*") for s in seqs if s.rstrip("*")]


# ---------------------------------------------------------------- reference normalisation (exactly as in training)
def normalize_refs(refs):
    """refs [N,512,512,3] uint8 (MT, nucleus, ER) -> refs in [-1,1] and nucleus scales.
    Identical to the code the model was fine-tuned with (ProtiCelliDream ImageNormalizer, 8-bit,
    percentile 99.95 of the MT channel, per-channel fallback), independent of the installed package."""
    out = np.zeros((*refs.shape[:-1], 3), np.float32)
    scales = []
    for n, r in enumerate(refs):
        img = np.zeros((512, 512, 4), np.float32)
        img[..., [0, 2, 3]] = r
        # nucleus scale, as the organizers' normalize_inputs
        clip = min(float(np.percentile(img[..., 2], 99.95)), 255.0)
        if clip <= 0:
            clip = min(float(img.max()), 255.0)
        scale = float(np.clip(img, 0, clip)[..., 2].max())
        if scale <= 0 and clip > 0:
            scale = max(float(np.clip(img, 0, clip).max()), 1.0)
        scales.append(scale)
        # ImageNormalizer._normalize_one
        ref_clip = min(float(np.percentile(img[..., 0], 99.95)), 255.0)
        for c in range(4):
            img[..., c] = np.clip(img[..., c], 0, ref_clip)
        maxes = np.array([img[..., c].max() for c in range(4)], np.float32)
        mt = maxes[0]
        use_global = mt > 0 and all(maxes[c] >= 0.1 * mt for c in range(4))
        sc = np.full(4, mt, np.float32) if use_global else np.where(maxes > 0, maxes, 1.0).astype(np.float32)
        for c in range(4):
            img[..., c] /= sc[c]
        img = img * 2.0 - 1.0
        out[n] = img[..., [0, 2, 3]]
    return out, np.asarray(scales, np.float32)


# ---------------------------------------------------------------- protein lookup
class ProteinLookup:
    def __init__(self, wdir, threads=8):
        self.wdir = Path(wdir)
        self.labels = json.loads((self.wdir / "vocab_labels.json").read_text())
        self.gene_of = dict(l.rstrip("\n").split("\t") for l in open(self.wdir / "blast/vocab.tsv") if "\t" in l)
        self.vocab_seqs = {}
        acc = None
        for line in open(self.wdir / "blast/vocab.fasta"):
            if line.startswith(">"):
                acc = line[1:].split()[0]
                self.vocab_seqs[acc] = []
            elif acc:
                self.vocab_seqs[acc].append(line.strip())
        self.vocab_seqs = {a: "".join(s) for a, s in self.vocab_seqs.items()}
        self.exact = {}
        for a, s in self.vocab_seqs.items():
            self.exact.setdefault(s, a)
        self.threads = threads
        try:
            self.esm_below = float(json.loads((self.wdir / "config.json").read_text()).get("esm_below_bitscore", 0.0))
        except Exception:
            self.esm_below = 0.0
        self.db = self._database()

    def _blast_bin(self, name):
        p = shutil.which(name)
        if p:
            return p
        for c in sorted(Path("/opt").glob(f"ncbi-blast-*/bin/{name}")):
            return str(c)
        return None

    def _database(self):
        blastp = self._blast_bin("blastp")
        if not blastp:
            log("blastp not found: using k-mer similarity for unknown proteins")
            return None
        db = str(self.wdir / "blast/vocab")
        test = subprocess.run([blastp, "-query", "-", "-db", db, "-outfmt", "6 sseqid", "-max_target_seqs", "1"],
                              input=">t\nMSTNPKPQRKTKRNTNRRPQDVKFPGG\n", capture_output=True, text=True)
        if test.returncode == 0:
            return db
        mk = self._blast_bin("makeblastdb")
        if mk:
            tmp = tempfile.mkdtemp(prefix="vocabdb-")
            r = subprocess.run([mk, "-in", str(self.wdir / "blast/vocab.fasta"), "-dbtype", "prot",
                                "-out", f"{tmp}/vocab"], capture_output=True, text=True)
            if r.returncode == 0:
                log("rebuilt the vocabulary BLAST database with the installed makeblastdb")
                return f"{tmp}/vocab"
        log("packaged BLAST database unusable: using k-mer similarity for unknown proteins")
        return None

    def resolve(self, sequences):
        """sequence -> (vocabulary key or None, score)."""
        out = {}
        todo = []
        for s in sequences:
            if s in self.exact and self.exact[s] in self.gene_of:
                out[s] = (self.gene_of[self.exact[s]], 1e9)
            else:
                todo.append(s)
        if todo and self.db:
            try:
                q = "".join(f">q{i}\n{s}\n" for i, s in enumerate(todo))
                r = subprocess.run([self._blast_bin("blastp"), "-query", "-", "-db", self.db, "-evalue", "1000",
                                    "-max_target_seqs", "10", "-max_hsps", "1", "-num_threads", str(self.threads),
                                    "-outfmt", "6 qseqid sseqid bitscore"], input=q, capture_output=True, text=True,
                                   timeout=3600)
                for line in r.stdout.splitlines():
                    f = line.split("\t")
                    if len(f) < 3:
                        continue
                    i = int(f[0][1:])
                    acc = f[1].split("|")[1] if "|" in f[1] else f[1]
                    key = self.gene_of.get(acc)
                    if key and (todo[i] not in out or float(f[2]) > out[todo[i]][1]):
                        out[todo[i]] = (key, float(f[2]))
            except Exception:
                traceback.print_exc()
        for s in todo:
            if s not in out:
                out[s] = self._kmer(s)
        # weak or no homolog: take the vocabulary protein nearest in ESM-2 protein-language-model space instead
        weak = [s for s in todo if out[s][1] < self.esm_below]
        if weak:
            near = self._esm_nn(weak)
            for s, k in near.items():
                out[s] = (k, max(out[s][1], 1e-3))
            if near:
                log(f"ESM-2 neighbour used for {len(near)} of {len(weak)} sequences without a close BLAST homolog")
        return out

    def _esm_nn(self, seqs):
        d = self.wdir / "esm"
        if not (d / "model").is_dir():
            return {}
        try:
            import torch
            from transformers import AutoTokenizer, EsmModel
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            tk = AutoTokenizer.from_pretrained(str(d / "model"))
            m = EsmModel.from_pretrained(str(d / "model"), add_pooling_layer=False).float().to(dev).eval()
            V = np.load(d / "vocab_emb.npy").astype(np.float32)
            mu = np.load(d / "vocab_mean.npy").astype(np.float32)
            keys = json.loads((d / "vocab_keys.json").read_text())
            out = {}
            with torch.inference_mode():
                for s in seqs:
                    enc = tk([s[:1022]], return_tensors="pt").to(dev)
                    h = m(**enc).last_hidden_state[0, 1:-1].float().mean(0).cpu().numpy()
                    h = h - mu
                    h /= np.linalg.norm(h) + 1e-9
                    out[s] = keys[int(np.argmax(V @ h))]
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()
            return out
        except Exception:
            traceback.print_exc()
            return {}

    def _kmer(self, s, k=3):
        try:
            def grams(x):
                return {x[i:i + k] for i in range(len(x) - k + 1)}
            g = grams(s)
            if not g:
                return (None, 0.0)
            best, score = None, 0.0
            for acc, v in self.vocab_seqs.items():
                h = grams(v)
                j = len(g & h) / math.sqrt(len(g) * len(h) + 1e-9)
                if j > score:
                    best, score = acc, j
            return (self.gene_of.get(best), score) if score > 0.05 else (None, score)
        except Exception:
            return (None, 0.0)


# ---------------------------------------------------------------- model
def load(wdir, device, dtype):
    import torch
    from diffusers import AutoencoderKL
    from proticelli.models.dit import DiTTransformer2DModel
    from proticelli.schedulers.edm_scheduler import create_edm_scheduler
    dit = DiTTransformer2DModel.from_pretrained(str(Path(wdir) / "model/checkpoint"), subfolder="unet")
    dit.to(device, dtype=dtype).eval().requires_grad_(False)
    vae = AutoencoderKL.from_pretrained(str(Path(wdir) / "model/vae"))
    vae.to(device, dtype=torch.float32).eval().requires_grad_(False)
    sched = create_edm_scheduler(sigma_min=0.002, sigma_max=80.0, sigma_data=0.5, num_train_timesteps=1000,
                                 prediction_type="epsilon")
    guide = None
    if (Path(wdir) / "model/guide/unet").is_dir():  # weaker model for autoguidance (optional)
        guide = DiTTransformer2DModel.from_pretrained(str(Path(wdir) / "model/guide"), subfolder="unet")
        guide.to(device, dtype=dtype).eval().requires_grad_(False)
    return dit, vae, sched, guide


def sigmas_for(sched, steps):
    import torch
    sched.set_timesteps(steps)
    s = sched.sigmas.detach().float().cpu()
    if len(s) == steps:
        s = torch.cat([s, torch.zeros(1)])
    return s[: steps + 1]


def sample(dit, sigmas, refs_lat, labels, cells, gen, kind="euler", churn=0.0, s_tmin=0.05, s_tmax=50.0,
           s_noise=1.0, cfg=1.0, wdt=None, interval=None, guide=None):
    import torch
    from proticelli.utils.edm_utils import edm_clean_image_to_model_input, edm_model_output_to_x_0_hat
    B = refs_lat.shape[0]
    dev = refs_lat.device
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


def generate(dit, vae, sched, refs_norm, labels, gen, smp, cfg, device, interval=None, guide=None):
    import torch
    with torch.no_grad():
        wdt = next(dit.parameters()).dtype
        sf = vae.config.scaling_factor / 4
        r = torch.from_numpy(np.ascontiguousarray(refs_norm)).permute(0, 3, 1, 2).float().to(device)
        lab = torch.tensor(labels, device=device, dtype=torch.long)
        cl = torch.zeros_like(lab)
        ref_lat = vae.encode(r).latent_dist.sample(generator=gen).float() * sf
        lat = sample(dit, sigmas_for(sched, smp["steps"]), ref_lat, lab, cl, gen, kind=smp["kind"],
                     churn=smp.get("churn", 0.0), cfg=cfg, wdt=wdt, interval=interval, guide=guide)
        out = []
        for i in range(0, lat.shape[0], 4):  # decode in small batches (faster than one by one, bounded memory)
            z = lat[i:i + 4, :16].float() * 4 / vae.config.scaling_factor
            dec = (vae.decode(z).sample.float() / 2 + 0.5).clamp(0, 1.3).mean(dim=1)
            out.extend(dec.cpu().numpy())
        return np.stack(out)


# ---------------------------------------------------------------- scale head (intensity-normalised models only)
def cell_features(refs_u8, ns):
    s = refs_u8.astype(np.float32).sum(-1)
    m = s > np.percentile(s, 50)
    ns = max(float(ns), 1.0)
    f = [np.log(ns)]
    for c in range(3):
        v = refs_u8[..., c][m].astype(np.float32)
        f += [np.log1p(np.percentile(v, 99)) - np.log(ns), np.log1p(v.mean()) - np.log(ns)]
    f.append(np.log(m.sum() + 1.0))
    return np.array(f, np.float32)


def scale_offset(head, key, label, emb):
    if key in head["mu"]:
        return head["mu"][key]
    if key is None or label == 0:
        return head["glob"]
    z = (emb[label] - np.array(head["emb_mean"])) / np.array(head["emb_std"])
    return head["glob"] + float(z @ np.array(head["w"]))


# ---------------------------------------------------------------- main
def write_png(path, arr):
    Image.fromarray(np.asarray(np.rint(np.clip(arr, 0, 255)), np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-manifest", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output", default="predictions")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    seed = a.seed if a.seed is not None else int(time.time())
    items = read_manifest(a.inputs_manifest)
    ids = [str(it.get("prediction_id")) for it in items]
    log(f"{len(items)} records; seed {seed}")
    done = set()
    try:
        import torch
        wdir = Path(a.weights_dir)
        cfg = json.loads((wdir / "config.json").read_text())
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if (device == "cuda" and cfg.get("dtype", "float16") == "float16") else torch.float32
        log(f"device {device}, {torch.cuda.get_device_name(0) if device == 'cuda' else ''}, dtype {dtype}, config {cfg}")
        lookup = ProteinLookup(wdir, threads=os.cpu_count() or 4)
        seqs = {}
        for it in items:
            try:
                seqs[it["prediction_id"]] = read_fasta(it["fasta_file"])
            except Exception:
                seqs[it["prediction_id"]] = []
        uniq = sorted({s for v in seqs.values() for s in v})
        hits = lookup.resolve(uniq)
        key_of = {}
        for pid, v in seqs.items():
            best = max((hits.get(s, (None, 0.0)) for s in v), key=lambda h: h[1], default=(None, 0.0))
            key_of[pid] = best[0] if best[1] > 0 else None
        n_none = sum(k is None for k in key_of.values())
        log(f"protein lookup: {len(uniq)} distinct sequences, {n_none} records without a match (unconditional)")
        dit, vae, sched, guide = load(wdir, device, dtype)
        if not cfg.get("guide_model"):
            guide = None
        iv = tuple(cfg["guide_interval"]) if cfg.get("guide_interval") else None
        log(f"guidance {cfg.get('cfg', 1.0)}, interval {iv}, reference {'weaker model' if guide is not None else 'unconditional'}")
        head = json.loads((wdir / cfg["scalehead"]).read_text()) if cfg.get("target") == "self" else None
        emb = dit.emb_protein_labels.class_embedder.embedding_table.weight.detach().float().cpu().numpy() if head else None
        gen = torch.Generator(device=device).manual_seed(int(seed))
        bs = int(cfg.get("batch_size", 8))
        if device == "cuda":
            if torch.cuda.get_device_properties(0).total_memory > 20e9:  # e.g. the L4 (24 GB): bigger batches
                bs = max(bs, int(cfg.get("batch_size_large", 16)))
            log(f"batch size {bs}")
        smp = cfg["sampler"]
        pending = list(items)
        while pending:
            batch, pending = pending[:bs], pending[bs:]
            recs = []
            for it in batch:
                try:
                    refs = np.stack([read_gray(it["microtubules_image"]), read_gray(it["nucleus_image"]),
                                     read_gray(it["er_image"])], -1)
                    key = key_of.get(it["prediction_id"])
                    recs.append((it["prediction_id"], refs, key, int(lookup.labels.get(key, 0)) if key else 0))
                except Exception:
                    traceback.print_exc()
            if not recs:
                continue
            try:
                R = np.stack([r[1] for r in recs])
                rn, ns = normalize_refs(R)
                pred = generate(dit, vae, sched, rn, [r[3] for r in recs], gen, smp, float(cfg.get("cfg", 1.0)), device, iv, guide)
                results = list(zip(recs, pred, ns))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    log(f"out of memory: batch size -> {bs}")
                    pending = batch + pending
                    continue
                results = []
            except Exception:
                traceback.print_exc()
                results = []
                for r in recs:  # retry one by one so one bad record cannot sink its batch
                    try:
                        rn, ns = normalize_refs(r[1][None])
                        p = generate(dit, vae, sched, rn, [r[3]], gen, smp, float(cfg.get("cfg", 1.0)), device, iv, guide)
                        results.append((r, p[0], ns[0]))
                    except Exception:
                        traceback.print_exc()
            for (pid, refs, key, label), p, n in results:
                try:
                    scale = float(n)
                    if head is not None:
                        f = cell_features(refs, n)
                        scale *= float(np.exp(f @ np.array(head["coef"]) + scale_offset(head, key, label, emb)))
                    write_png(out / f"{pid}.png", p * scale)
                    done.add(pid)
                except Exception:
                    traceback.print_exc()
            if len(done) // 200 != (len(done) - len(results)) // 200:
                el = time.time() - t0
                log(f"{len(done)}/{len(items)} written, {el / max(len(done), 1):.2f} s/record")
    except Exception:
        traceback.print_exc()
    missing = [pid for pid in ids if pid not in done]
    for pid in missing:
        try:
            write_png(out / f"{pid}.png", np.zeros((512, 512)))
        except Exception:
            traceback.print_exc()
    log(f"finished: {len(done)} predicted, {len(missing)} written as empty images, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
