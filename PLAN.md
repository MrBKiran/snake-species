# Snake Species Identifier — Build Plan

Identify a snake's species from one or more photos. The model runs in a simple web app on this laptop and reports the top candidates, a confidence for each, and whether the snake may be venomous.

---

## 1. Goal and definition of done

**Input:** one or more photos of the same snake, plus an optional country.
**Output:** the top 5 species (scientific name, common name, family) with calibrated confidence, a **"possibly venomous"** warning, reference photos, and an honest "not sure" or "no snake detected" answer when that is the case.

Done means:
- The fine-tuned model clearly beats the zero-shot baseline on held-out data (macro-F1 and top-1).
- The **venomous → harmless error rate** is measured, reported on its own, and pushed down by a cost-aware decision rule.
- The app runs locally on this laptop's CPU in under about 3 s per photo.
- The work is reproducible: one notebook trains the model, one command starts the app.

## 2. What this machine can and can't do

| Found | Consequence |
|---|---|
| Intel i7-6500U (2 cores / 4 threads), 12 GB RAM | Fine for data prep, the app and CPU inference. Not enough to train deep models. |
| Intel HD 520 graphics, **no CUDA GPU** | **Training runs on a free cloud GPU** (Kaggle Notebooks, Colab as backup). Inference runs locally through ONNX Runtime. |
| Python 3.11.9, only Pillow installed | Create a fresh virtual environment. |
| ~455 GB free on D: | Room for the full 500 px dataset (~25 GB with extras). |
| Project folder is empty and not a git repo | Start a git repo, and keep data and model weights out of it. |

## 3. Decisions to confirm (recommended defaults first)

| Decision | Recommended | Alternatives |
|---|---|---|
| Species scope | **All 1,784 SnakeCLEF species worldwide**, with an optional country filter in the app | A single region (one country, ~50–300 species): higher accuracy, less data |
| Training compute | **Kaggle Notebooks** (free GPU with a weekly quota; sessions are time-limited, so training checkpoints and resumes) | Google Colab; a paid GPU for faster iteration |
| Backbone | **BioCLIP 2** (ViT-L/14, biology-pretrained), fine-tuned | BioCLIP (ViT-B/16, ~4× cheaper); timm ConvNeXt-V2 / EVA-02. If the course requires training a CNN yourself, swap in ConvNeXt/EfficientNet; the rest of the pipeline stays the same |
| Interface | **Gradio web app** (local, with an optional free Hugging Face Space) | FastAPI + React web app; mobile app |

## 4. Datasets

### Primary: SnakeCLEF 2023 development set
The 2024 challenge reused it. I found no newer public SnakeCLEF training set.

- **103,404 observations, 182,261 photos, 1,784 species, 214 countries**, collected from **iNaturalist** and **HerpMapper**.
- **Heavily long-tailed:** the most common species (*Natrix natrix*) has 1,262 observations (2,079 images); the rarest have just 3 observations.
- Downloads from `https://ptak.felk.cvut.cz/plants/plants/SnakeCLEF2023/`:

| File | Size | Use |
|---|---|---|
| `SnakeCLEF2023-train-small_size.tar.gz` (max side 240 px) | ~4.5 GB | Prototyping, local EDA |
| `SnakeCLEF2023-train-medium_size.tar.gz` (max side 500 px) | ~17 GB | **Final training** |
| `SnakeCLEF2023-trainHMP.tar.gz` (extra images for rare species) | ~5.1 GB | Long-tail boost |
| `SnakeCLEF2023-val-small_size` / `-val-medium_size.tar.gz` | ~0.5 / ~1.5 GB | Validation |
| `SnakeCLEF2023-TrainMetadata-iNat.csv`, `-TrainMetadata-HM.csv`, `-ValMetadata.csv` | small | Labels, observation IDs, country |
| `train-large_size` (full resolution, ~60 GB) | — | Not needed |

- **Update, December 2026:** that server timed out, so the data comes from the Kaggle mirror [raghvender/snakeclef2023hf](https://www.kaggle.com/datasets/raghvender/snakeclef2023hf). It is 35 GB of loose files, each downloadable without signing in, one file per request (about 5 s each).
  - **It has:** the iNaturalist training metadata (154,301 photos, 85,843 observations, all 1,784 species); training photos at 240 px and 500 px; full-size validation and test photos.
  - **It lacks:** the validation metadata, the HerpMapper part and the full-size training photos.
  - **So:**
    - the validation set is held out from the training data;
    - the photos stay on Kaggle, where notebooks attach the mirror;
    - the laptop keeps the metadata and a 200-photo sample.
- **Known issue:** participants reported metadata rows that point to missing images. The cleaning script checks every file and drops broken rows.
- **License:** the challenge page states none, and the photos come from community platforms under mixed licenses. Use them for research and education only. Don't re-host them: the public app links to iNaturalist pages instead.

### Secondary sources
- **iNaturalist / GBIF research-grade observations** (Creative Commons photos without NoDerivatives: CC0, BY, BY-SA, BY-NC, BY-NC-SA), used for:
  1. **topping up every species** (decided December 2026, after the first build showed a median of 27 SnakeCLEF observations per species, 23 of them left for training): up to 300 photos per species, observed from 2023 on. As built in December 2026: 235,262 photos of 177,014 observations; the median species went from 23 training observations to 69, species with fewer than 20 from 825 to 379, and venomous ones among those from 220 to 90;
  2. a **fresh test set**, observed from July 2025, after SnakeCLEF and after BioCLIP 2's pretraining data was collected. This gives a leakage-free final score (see §7). It takes a quarter of each species' observations from that time, at most 10 (16,665 photos of 1,468 species). Its observations, and any other by the same observer on the same day, are kept out of training.

  SnakeCLEF stops in 2022, so the date windows keep the top-up apart from it. Species are searched under iNaturalist's current names, so the labels follow iNaturalist's taxonomy.
- **Venomous status per species:** the challenge metric depends on venom status, so check the download for a venomous-status list. If there isn't one, compile it from the WHO Snakebite Information and Data Platform and The Reptile Database.
- **Names and taxonomy:** The Reptile Database supplies common names, families and **synonyms**. Names change over time through species splits and lumps, so labels from different sources must be normalised before merging.
  - Found in M1: 62 SnakeCLEF classes form 30 groups that iNaturalist treats as one species (renamed, respelled or merged). The species table links each class to the one carrying iNaturalist's name (`canonical_class_id`).
- **Negatives ("not a snake"):** about 5–10k images of look-alikes (legless lizards, caecilians, worms, eels, other lizards) and objects (ropes, hoses, sticks), from iNaturalist and Open Images/COCO. They train the "no snake detected" gate.
- **Optional regional test sets** (small; check each license): [Indian Snakes Dataset](https://www.github.com/arjun921/Indian-Snakes-Dataset) and the [Bangladeshi Venomous Snakes Image Dataset](https://data.mendeley.com/datasets/28r5f3vmrp). These are used to test robustness on a region, not for training.

## 5. Pipeline overview

```
photo(s) + optional country
   │
   ▼
[1] preprocess: resize, centre crop (+ light test-time augmentation)
   │
   ▼
[2] BioCLIP 2 image encoder (fine-tuned) ──► one image embedding
   │                                   │
   │                                   └─► [3] snake / not-snake head ──► "No snake detected"
   ▼
[4] species head ──► 1,784 logits
   │   several photos of the same snake → average their probabilities
   ▼
[5] × country prior p(species | country), then renormalise
   │
   ▼
[6] temperature scaling ──► calibrated top-5 + P(venomous) = sum over venomous species
   │
   ▼
[7] venom-aware rule: warn "possibly venomous" when P(venomous) > threshold, even if the top-1 species is harmless
   │
   ▼
Gradio UI
```

The gate [3] and the species head [4] share one encoder pass, so the gate adds no inference cost.

## 6. Model plan

### Stage 0: zero-shot baseline (no training, ~1 GPU hour)
- Use BioCLIP 2 with text prompts built from each species' taxonomy (for example *"a photo of Reptilia Squamata Elapidae Naja naja"*) and score them on the validation set.
- Run the same check for **BioCLIP (ViT-B/16)** and **BioCLIP 2.5 (ViT-H/14)** to see the accuracy-versus-size trade-off before spending GPU time.
- The app works end to end from day one with this model.

### Stage 1: linear probe (cheap and strong)
- Extract BioCLIP 2 embeddings once for every train and validation image on Kaggle (~2–3 GPU hours). With the top-up that is about 390k × 768 values, about 600 MB in fp16.
- Train a linear or small MLP head with **logit-adjusted cross-entropy** to handle the long tail. Start the head from the zero-shot text embeddings.
- This step is light enough to run on the laptop CPU.

### Stage 2: fine-tuning (the main model, ~20–40 Kaggle GPU hours, rough estimate)
- The top-up raises the training photos from about 135k to about 370k. At about 30 free GPU hours a week, a full run may take more than a week.
- Unfreeze the last 6–8 transformer blocks plus the head, or use LoRA on all blocks.
- Training setup: AdamW, layer-wise LR decay, cosine schedule with warmup, mixed precision, EMA weights, gradient checkpointing, a checkpoint every epoch, and resume across Kaggle sessions.
- Data: the 500 px images, trained at 224 px (the model's native size). Try 336 px later if time allows, since fine scale patterns matter.
- **Augmentation:** random-resized crop (scale 0.35–1), horizontal flip, small rotation, mild brightness and contrast, light RandAugment, random erasing.
  - **No hue shift and no strong colour jitter.** Colour pattern is diagnostic: coral snakes vs. milk snakes and kingsnakes, kraits vs. wolf snakes.
- Long tail: square-root class-balanced sampling or logit adjustment, on top of the iNaturalist top-up (the HerpMapper rare-species images are not on the mirror).
- **Labels:** merge each same-species group into one class (1,784 → 1,753 classes). When scoring against SnakeCLEF's own labels, a prediction of any name in the group counts as correct.
- **Evaluate per observation**: average the probabilities over all photos of one snake.

### Stage 3: calibration, priors, venom-aware decision
- **Temperature scaling** on a held-out split, so that "80 %" really means about 80 %.
- **Country prior** from training counts per country (smoothed; an unknown country gives a uniform prior).
- **Venom rule:** under the challenge's costs, calling a venomous snake harmless costs 5 and the reverse costs 2. Flagging is therefore cheaper on average once P(venomous) > 2/7 ≈ **0.29**. Tune the final threshold on validation.

### Stage 4: export for the laptop
- Export to **ONNX** and apply dynamic **INT8 quantisation** with ONNX Runtime. Check that accuracy drops by less than 1 point.
- Measure latency on this CPU. My estimate is roughly 1–3 s per photo for ViT-L and about 0.2–0.5 s for ViT-B; this needs measuring.
- If it is too slow, **distil** the model into a BioCLIP ViT-B/16 or ConvNeXt-Tiny student, using the fine-tuned BioCLIP 2 as teacher.

## 7. Hard parts and how the plan handles them

| Problem | Handling |
|---|---|
| Long tail (3 to 2,000+ images per species) | Logit adjustment / balanced sampling, an iNaturalist top-up for every species, **macro-F1 as the main metric** |
| Mimics and look-alikes | Keep colour information, use higher-resolution crops, run the country prior, and review the top confusion pairs |
| Leakage between photos of the same snake | Split by **observation ID**, never by image |
| Pretraining leakage: BioCLIP's training data (GBIF/iNaturalist) likely contains some SnakeCLEF photos, so validation scores can be optimistic | A **fresh test set of recent iNaturalist observations** gives the honest final score |
| Taxonomy drift between sources | iNaturalist taxon ids link renamed, respelled and merged species; same-species classes are merged before training |
| Photos without a snake, or with an unusual one | Snake/not-snake gate plus a confidence threshold that returns "I'm not sure" |
| **Safety:** a wrong "harmless" answer can hurt someone | Venom-biased rule, calibrated confidence, and a permanent disclaimer: *not a medical tool; after any bite, seek emergency care whatever the app says* |

## 8. Evaluation

**Test sets:**
- the validation split: 10 % of each species' training observations, because the official validation metadata is not on the mirror;
- the fresh iNaturalist test set: observed from July 2025 and never trained on, at most 10 observations per species; 9,643 observations of 1,468 species (a species with fewer than 4 recent observations has none);
- optional regional test sets.

**Metrics:**
- top-1 and top-5 accuracy, per image and per observation;
- **macro-F1** (primary);
- **venomous → harmless error rate**, always reported on its own;
- the SnakeCLEF 2023 combined score, for comparison with published results;
- calibration (ECE and a reliability plot);
- breakdowns by family and by country, the top confused species pairs, and Grad-CAM examples.

**Ablation table:** zero-shot vs. linear probe vs. fine-tuned; each with and without the country prior, observation averaging, and the venom rule.

## 9. Interface (Gradio)

**Inputs (left side)**
- Drag-and-drop for one or more photos of the same snake, or a webcam capture.
- A country dropdown, defaulting to "Unknown".
- An **Identify** button.

**Results (right side)**
- A red **"Possibly venomous — keep away"** banner whenever the venom rule fires.
- The top-5 list. Each entry shows the scientific and common name, the family, a confidence bar and a venomous badge.
- Reference photos of the predicted species: local training thumbnails with attribution, or links to iNaturalist in the public version.
- Expandable panels: a **Grad-CAM heatmap** ("what the model looked at") and links to The Reptile Database and iNaturalist.
- Honest fallback states: "Not sure — the closest candidates are…" and "No snake detected".
- The disclaimer, always shown in the footer.

**Under the hood**
- One `Predictor` class (ONNX Runtime) serves both the Gradio app and an optional FastAPI `POST /predict` JSON endpoint, which a future web or mobile front-end could use.

**Running it**
- Locally, `python app/app.py` serves the app at http://127.0.0.1:7860.
- Optionally, it can be deployed to a free Hugging Face Space (CPU) for sharing.

## 10. Project layout

```
D:\IMage CLass\
├─ PLAN.md, README.md, requirements.txt, .gitignore
├─ configs\                 one YAML file per experiment
├─ data\                    (gitignored)
│  ├─ raw\                  archives + metadata CSVs
│  ├─ images\               extracted photos
│  └─ processed\            metadata.parquet, splits, species_info.json, country_prior.npy
├─ notebooks\
│  ├─ 01_eda.ipynb
│  └─ kaggle_train.ipynb    Stages 0–2 on the Kaggle GPU
├─ src\snakeid\
│  ├─ data\                 download.py, clean_metadata.py, dataset.py, transforms.py
│  ├─ models\               bioclip.py, heads.py
│  ├─ train.py, evaluate.py (includes the venom-cost metric), calibrate.py
│  ├─ export_onnx.py
│  └─ predictor.py          the inference used by the app
├─ app\
│  ├─ app.py                Gradio UI
│  └─ api.py                optional FastAPI
├─ models\                  exported .onnx + labels (gitignored)
└─ tests\
```

## 11. Milestones (effort is a rough guess)

| # | Milestone | Deliverable | Runs on | Effort |
|---|---|---|---|---|
| M0 | Setup | venv and dependencies (torch CPU, open_clip_torch, timm, onnxruntime, gradio, pandas, scikit-learn), git, a Kaggle account with phone verification for GPU and internet access | Laptop | ½ day |
| M1 | Data | Training metadata from the Kaggle mirror, plus a local photo sample (the full photo set stays on Kaggle); cleaned metadata and splits; species and venom table; country priors; iNaturalist top-up and fresh test set (photo lists); EDA notebook | Laptop | 1–2 days |
| M2 | Baseline + first app | Processed tables uploaded as a private Kaggle dataset; top-up and test photos fetched on Kaggle and saved as a dataset; zero-shot and linear-probe scores; **Gradio app running on the baseline model** | Kaggle + laptop | 1–2 days |
| M3 | Fine-tune | Same-species classes merged; fine-tuned BioCLIP 2 checkpoint | Kaggle (~20–40 GPU h; see Stage 2) | 3–5 days |
| M4 | Evaluate | Metrics report, ablations, error analysis, fresh-test-set score | Kaggle + laptop | 1–2 days |
| M5 | Ship | ONNX INT8 model, latency check, finished app (Grad-CAM, references, disclaimer), README | Laptop | 2 days |
| M6 | Optional | Distilled small model, Hugging Face Space, FastAPI, mobile export | — | — |

## 12. Risks and fallbacks

| Risk | Fallback |
|---|---|
| The CVUT download server is slow or offline | Rebuild the dataset from iNaturalist/GBIF using the SnakeCLEF species list |
| Kaggle GPU quota runs out | Prototype on the 240 px images first, resume from checkpoints, use Colab as backup |
| ViT-L is too slow on this CPU | Use INT8, or distil into ViT-B/16 or ConvNeXt-Tiny |
| Image licensing | Keep photos local, link out in the public app, cite all sources |
| Overconfident mistakes on venomous species | Calibration, the venom-biased rule, and the disclaimer |

## Sources
- SnakeCLEF 2023 (dataset, downloads, metric): https://www.imageclef.org/SnakeCLEF2023
- SnakeCLEF 2024 (reused the 2023 dev data; hosted on Hugging Face): https://sites.google.com/view/fgvc11/competitions/snakeclef2024 · https://arxiv.org/abs/2407.06178
- SnakeCLEF 2023 solution paper (notes on missing images): https://arxiv.org/abs/2307.09748
- BioCLIP 2 (ViT-L/14, MIT license): https://huggingface.co/imageomics/bioclip-2 · paper https://arxiv.org/abs/2505.23883
- BioCLIP (ViT-B/16): https://huggingface.co/imageomics/bioclip · BioCLIP 2.5 (ViT-H/14): https://huggingface.co/imageomics/bioclip-2.5-vith14
- Indian Snakes Dataset: https://www.github.com/arjun921/Indian-Snakes-Dataset
- Bangladeshi Venomous Snakes Image Dataset: https://data.mendeley.com/datasets/28r5f3vmrp
