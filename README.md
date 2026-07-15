# Neural Networks and Deep Learning — CIFAR-10 Classification + Brain Latent Diffusion Fine-Tuning

Coursework for **ECS7026P (Neural Networks and Deep Learning)**, Queen Mary University of London — a two-part deep-learning project completed in a team of three. This README highlights **my contributions**.

- **Part 1 — CIFAR-10:** a Selective-Kernel (SK) attention CNN. I implemented and trained my own baseline of the architecture end-to-end.
- **Part 2 — Beyond CIFAR-10:** cohort-adaptive fine-tuning of a 3D brain **Latent Diffusion Model** (MONAI, UK Biobank → OASIS-3) for Alzheimer's-disease MRI synthesis. **I owned the data pipeline, the evaluation/validation suite, and the full report write-up.**

> Team: Raj Guru Suwalka · Artem Zeleniuk · Yuexin Zhao  
---

## Part 2 — Brain Latent Diffusion Fine-Tuning *(my primary contribution)*

Fine-tuning the pretrained 3D MONAI Brain Latent Diffusion Model (Pinaya 2022, trained on UK Biobank) onto **OASIS-3**, to test whether synthetic MRI volumes improve a downstream Alzheimer's classifier — all on a single GPU.

**What I built and owned:**

- **Data engineering** — downloaded and organised the OASIS-3 dataset (~6,201 NIfTI files, 47 GB), sourced the clinical metadata (gender, age, MMSE, CDR), and set up a Cloudflare R2 mirror for reproducibility.
- **Latent-caching pipeline** — `cache_latents.py` with parallel ANTs workers (rigid registration to MNI152, deterministic VAE encode to latents), the subject-stratified train/val split (1710 / 52, seed 42), and the 4-D conditional-vector construction `[gender, age, MMSE, CDR]`.
- **Evaluation & validation suite** — paired-seed sample-MSE protocol, cross-timestep UNet score probe at *t* ∈ {100, 500, 900}, conditioning-sensitivity analysis, weight-drift tracking, and the EMA-based checkpoint-selection criterion.
- **Report** — drafted the entire Part 1&2 section (Introduction, Models, Dataset, Experimental Protocol, Results, Discussion) and integrated both parts into the final IEEEtran LaTeX document with the consolidated bibliography.

**Results** (team outcome, validated with my evaluation suite): the fine-tune produced a 1.38% weight drift, a measurable distribution shift toward OASIS-3 (ΔFID up to +34), preserved demographic conditioning, and a statistically significant downstream gain — **AD-classifier AUC 0.7153 → 0.7638 (+0.0485, p=0.018, DeLong test)** when 400 synthetic volumes were mixed per batch.

My evaluation probes confirmed all four hypotheses:

| Hypothesis | Metric | Result |
|---|---|---|
| Model genuinely fine-tuned | weight drift ≥ 1% | 1.38% ✓ |
| Generation shifts toward target cohort | paired-seed MSE / ΔFID | MSE 0.0195; ΔFID up to +34 ✓ |
| Conditioning preserved (no collapse) | within-model \|Δε\| | within 5% ✓ |
| Downstream classifier gain | AUC / DeLong | +0.0485, p=0.018 ✓ |

> Teammates: Artem led the generative-model side (UNet fine-tune, latent-space geodesic interpolation); Yuexin built the baseline AD classifier and led the background research.

---

## Part 1 — CIFAR-10 Image Classification

Each team member independently implemented the SK-style intermediate block (`x' = Σ aₗ·Cₗ(x)`, with attention weights `a = FC(GAP(x))`) and trained their own variants, then compared results.

**My model (baseline implementation):**

- 3-stage network, two SK-style blocks per stage, channel widths 64 / 128 / 256, `L = 2` parallel branches (3×3 and 1×1) with a GAP → FC attention path.
- SGD + momentum 0.9, initial LR 0.1 with cosine annealing over 120 epochs, batch size 128, weight decay 5e-4, RandomCrop (4-px reflect pad) + HorizontalFlip.
- Reached **~89.95%** test accuracy after light LR/weight-decay tuning — a working end-to-end implementation that gave me a feel for the block-design trade-offs and set up my Part 2 work.

**Team ensemble:** the strongest single network (98.37% with flip-TTA) anchored a 4-model softmax-averaging ensemble that reached **98.37%** overall.

---

## Tech stack

PyTorch · torchvision · MONAI · ANTs · NumPy · bf16 mixed precision · LaTeX

---

> Academic coursework (ECS7026P, QMUL). CIFAR-10 and OASIS-3 are subject to their respective licences and data-use agreements.

## How to run

Both notebooks are designed for **Google Colab** (GPU runtime recommended:
Runtime → Change runtime type → GPU) but run in any Jupyter environment.

### Requirements

```bash
pip install torch torchvision monai numpy pandas matplotlib scikit-learn tqdm
```

### Part A — CIFAR-10 Attention CNN

1. Open the Part A notebook and run all cells top-to-bottom.
2. CIFAR-10 downloads automatically via `torchvision.datasets` — no manual
   data setup needed.
3. Full training of the ensemble is long on a single GPU; the notebook can be
   run cell-by-cell to train a single model for a quicker reproduction
   (single best model: 98.36% test accuracy).

### Part B — Brain Latent Diffusion (OASIS-3)

1. Requires the **OASIS-3** dataset — free access after registration at
   [oasis-brains.org](https://sites.wustl.edu/oasisbrains/) (not redistributed
   here for licensing reasons).
2. Downloads the pretrained MONAI **Brain Latent Diffusion Model** and
   fine-tunes it on the OASIS-3 cohort, then trains the downstream
   3D DenseNet-121 classifier with and without synthetic volumes.
3. Update the dataset paths in the configuration cell at the top of the
   notebook before running.

### Reproducibility

- Fixed seed (42) and fixed train/validation/test splits as documented in the
  report PDF.
- Key result to reproduce: adding 400 synthetic volumes lifts the classifier's
  AUC from 0.7153 to 0.7638 (+0.0485, p = 0.018, DeLong test) on 292 held-out
  subjects.
