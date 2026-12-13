# Protein localization prediction for the CM4AI-AnVIL DREAM Challenge

Generating where a protein sits inside a human stem cell, from three reference stains and the protein's amino-acid sequence.

This repository is my entry to the [CM4AI-AnVIL Cell Map Prediction DREAM Challenge](https://www.synapse.org/Synapse:syn77349038), organized by the Bridge2AI CM4AI project. The task: given a KOLF2.1J stem cell's nucleus, microtubule and ER images plus a protein's sequence, generate a realistic 512×512 image of that protein's location in that cell. The test set includes proteins the model has never been fine-tuned on, identified only by their sequence.

![Real and generated protein images for four proteins held out of fine-tuning](docs/cm4ai_example.jpg)

*Four randomly chosen cells whose proteins were held out of fine-tuning. Left to right: the three input stains, the real protein image, and two independent samples from the model. Cells from the CM4AI KOLF2.1J training set (CC BY 4.0).*

> **Results:** the challenge rules embargo reporting results until the organizers' overview paper is published, so this README describes the method only.

## Approach

**1. Image generator: fine-tuned ProtiCelli.**
- The model starts from [ProtiCelli](https://github.com/CellProfiling/ProtiCelli), a diffusion transformer (DiT) trained on the Human Protein Atlas that works in a VAE latent space with EDM noise scheduling.
- It is fine-tuned on the challenge's KOLF2.1J training cells, about 63k cells across 500 proteins (`train2.py`, `lib2.py`), using:
  - an exponential moving average of the weights (decay 0.9995, kept on the CPU)
  - a cosine learning-rate schedule with an 8-bit AdamW optimizer, in fp16
  - protein-label dropout (0.2), so the model also learns an unconditional mode for guidance
  - flips and 90° rotations as augmentation
  - reference-image normalization reproduced exactly from training at inference time
- Validation splits are by gene, so the benchmark of new proteins really holds those genes out.

**2. Sampling.**
- Heun's 2nd-order sampler, 25 steps.
- Classifier-free guidance at scale 3.0, applied only in the middle of the noise range (σ ∈ (0.28, 5.42]), following Kynkäänniemi et al. 2024. Guidance sharpens protein-specific patterns and intensity realism; limiting it to that interval keeps more cell-to-cell variety and is faster.
- The random seed comes from the clock, so repeated runs give different, equally valid cells. The challenge scores variety across several samples per cell.

**3. From sequence to protein.**
- Test inputs give only a FASTA sequence with a random ID; no gene names are provided, and file names are never parsed. `submission/run.py` maps each sequence to the model's protein vocabulary:
  1. exact sequence match against reviewed human UniProt entries whose gene is in the vocabulary
  2. otherwise, the closest BLAST homolog
  3. **if BLAST finds no real relative (bitscore < 40), the nearest vocabulary protein in [ESM-2](https://github.com/facebookresearch/esm) protein-language-model embedding space**
- A hide-one-out analysis (`esm_fallback/`) showed that, for proteins without a close homolog, BLAST's best hit is about as informative as a random protein. ESM-2 neighbours agree much better with the hidden protein's known subcellular locations.

**4. Packaging.**
- The submission is a WDL workflow plus one weights archive (`submission/build_bundle.py`, `submission/add_esm_fallback.py`) that carries the fp16 model, VAE, BLAST database, ESM-2 model and runner code.
- It runs fully offline on one GPU. A record that can't be read gets a blank image rather than crashing the run.
- `submission/dryrun.py` replays the exact organizer command on held-out cells, with random file names and a deliberately nonsense sequence, before anything is submitted.

## Internal benchmark

`bench2.py` imitates the official scoring with the organizers' own evaluator, [cm4ai-evaluate](https://github.com/cm4ai-anvil-dream-challenge/cm4ai-evaluate). It runs on two held-out sets:
- **U:** cells of 40 genes held out of fine-tuning (new proteins)
- **D:** held-out fields of view of 40 training antibodies (known proteins in new cells)

Each cell is sampled 4 times, as the organizers do. Pattern distance, energy score and brightness-spread distance are reported relative to "another real cell of the same protein". Recipes are compared on that ratio, and a change is only adopted if it wins by a margin.

## Repository layout

| Path | What it is |
|---|---|
| `lib.py`, `lib2.py` | Data download (Hugging Face), normalization, fine-tuning loop, samplers and guidance |
| `download_data.py`, `make_vocab.py` | Data download and the sequence-to-protein lookup tables |
| `train2.py` | Fine-tuning entry point |
| `bench.py`, `bench2.py` | Internal benchmark: prediction, scoring with cm4ai-evaluate, summary table |
| `orchestrate.py` | Runs two GPU work queues in parallel (used on Kaggle 2×T4) |
| `submission/run.py` | The program the organizers run: sequence lookup, sampling, PNG output |
| `submission/workflow.wdl` | Challenge workflow (validated with the organizers' WDL checker) |
| `submission/build_bundle.py`, `add_esm_fallback.py`, `dryrun.py` | Build, extend and test the submission package |
| `esm_fallback/` | Vocabulary build, ESM-2 embeddings and the BLAST-vs-ESM-2 hide-one-out analysis |

## Reproducing

All training and benchmarking ran on free Kaggle notebooks (2× T4 GPUs, about 8 hours per training run).

```bash
pip install -r requirements.txt
sudo apt-get install ncbi-blast+
export CM4AI_ROOT=/tmp/cm4ai CM4AI_OUT=./out

# 1. data, checkpoint and protein lookup
python download_data.py                    # ProtiCelli weights + up to 130 KOLF cells per antibody
python make_vocab.py                       # BLAST database + vocab_labels.json
python bench2.py select                    # held-out benchmark sets U, D, U4, D4

# 2. fine-tune: S holds the benchmark cells out (for testing), F uses all data (for submission)
python train2.py --split train --hours 8 --lr 3e-5 --hpa-frac 0 --out out/S
python train2.py --split all   --hours 8 --lr 3e-5 --hpa-frac 0 --out out/F

# 3. benchmark the held-out model: 4 samples per cell, scored with cm4ai-evaluate
python bench2.py predict --set U4 --tag mine --ckpt out/S/ema_final --sampler heun25 --cfg 3.0 --interval 0.28,5.42 --k 4
python bench2.py score --set U4 --tags mine

# 4. package and test the submission
python submission/build_bundle.py --ckpt out/F/ema_final --vae $CM4AI_ROOT/proticelli_ckpt/vae \
    --blast $CM4AI_ROOT/vocab_blast/vocab --labels vocab_labels.json --out base.zip \
    --config '{"sampler": {"kind": "heun", "steps": 25, "churn": 0.0}, "cfg": 3.0, "guide_interval": [0.28, 5.42], "target": "nucleus", "dtype": "float16", "batch_size": 8}'
python submission/add_esm_fallback.py --base base.zip --run submission/run.py --out weights.zip
python submission/dryrun.py --bundle weights.zip --cells out/bench2/D.csv --n 24
```

The submitted model was trained in several continued runs (`--init` resumes from a checkpoint, with a lower learning rate for later runs). Model weights are not stored in this repository (about 1.2 GB); the steps above rebuild them.

## Data, licences and credits

- **Training data:** the challenge's KOLF2.1J training set (CC BY 4.0, CM4AI) and Human Protein Atlas images (CC BY 4.0; Thul et al., *Science* 2017), downloaded from the organizers' Hugging Face mirror.
- **Base model:** ProtiCelli (MIT licence), from the Lundberg lab.
- **Protein language model:** ESM-2 35M (Lin et al., *Science* 2023; MIT licence).
- **Evaluation:** cm4ai-evaluate and the anvil-dream-participant CLI from the challenge organizers.
- **Guidance interval:** Kynkäänniemi et al., "Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models", NeurIPS 2024.

Code in this repository is released under the MIT licence.
