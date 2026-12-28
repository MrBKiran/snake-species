# Snake species identifier

Identify a snake's species from photos, with a "possibly venomous" warning.
Design, datasets and milestones: [PLAN.md](PLAN.md).

> **Not a medical tool.** After any snakebite, get emergency care whatever this software says.

## Status

| Milestone | State |
|---|---|
| M0 Setup | Done: virtual environment, dependencies, package, tests |
| M1 Data | Done: training metadata from the Kaggle mirror, cleaned and split; species table with venom flags; country priors; a small local photo sample; an iNaturalist top-up for every species (235,262 photos) and a fresh test set (16,665 photos), as lists of photos; EDA notebook. The full photo set stays on Kaggle, where training runs |
| M2 Baseline + app | Done: the app runs with a linear head trained on Kaggle on the SnakeCLEF and iNaturalist top-up photos, scored on the fresh test set (below) and the validation split |

## Baseline results so far

BioCLIP 2 on the whole fresh test set (December 2026): 16,665 photos of 9,643 snakes observed from July 2025,
covering 1,468 species. **Zero-shot** has nothing trained. **Linear head** was trained on 369,802 photos: 134,565
from SnakeCLEF and 235,237 iNaturalist top-up photos.

| | Zero-shot, country unknown | Zero-shot, country given | Linear head, country unknown | Linear head, country given |
|---|---|---|---|---|
| Right species first | 39 % | 57 % | 64 % | 75 % |
| Right species in the top 5 | 67 % | 85 % | 85 % | 93 % |
| Macro-F1 | 0.29 | 0.47 | 0.58 | 0.69 |
| Venomous snake named first as a harmless species | 15 % | 10 % | 10 % | 7 % |
| **Venomous snake with no warning** | 0.7 % | 0.2 % | 1.6 % | **0.5 %** (15 of 2,868) |
| Harmless snake with a warning | 52 % | 54 % | 21 % | 22 % |

- **Not safe to rely on:** even with the country, 1 venomous snake in 190 got no warning (1 in 60 without it).
- **False alarms are the price:** the app warns when P(venomous) passes 5 %, so more than 1 harmless snake in 5 gets
  a warning.
- The accuracy figures are good to about ±1 point.
- Adding the SnakeCLEF photos to the iNaturalist ones (57 % more) raised these figures by about 1 point at most.
- On the SnakeCLEF validation split (8,565 snakes, country given) the head puts the right species first 80 % of the
  time.
- Training and test photos both come from iNaturalist and share no observation. Other photos may score lower.
- The test set takes at most 10 observations per species, so rare species weigh far more here than among the
  snakes people actually photograph.
- "Country given" is the country recorded on iNaturalist. The venom flags are still provisional.

The current head comes from `notebooks/02_kaggle_baseline.ipynb` (below). The commands here repeat the iNaturalist-only
version on a laptop (about 3.5 hours with an RTX 5050 laptop GPU, and more than 10 GB of disk). **They overwrite
`models\linear_head.npz`**, so keep a copy first:

```powershell
.\.venv\Scripts\python -m snakeid.data.fetch_photos data\processed\fresh_test.parquet data\images\fresh_test
.\.venv\Scripts\python -m snakeid.data.fetch_photos data\processed\topup_train.parquet data\images\topup_train
.\.venv\Scripts\python -m snakeid.embed --manifest data\processed\fresh_test.parquet --images data\images\fresh_test --out data\reports\emb\fresh --device cuda --batch-size 64 --workers 8
.\.venv\Scripts\python -m snakeid.embed --manifest data\processed\topup_train.parquet --images data\images\topup_train --out data\reports\emb\topup --device cuda --batch-size 64 --workers 8
.\.venv\Scripts\python -m snakeid.baseline evaluate --device cuda --embeddings data\reports\emb\fresh --manifest data\processed\fresh_test.parquet --report data\reports\zeroshot_fresh.json
.\.venv\Scripts\python -m snakeid.baseline train-head --device cuda --embeddings data\reports\emb\topup --manifest data\processed\topup_train.parquet
.\.venv\Scripts\python -m snakeid.baseline evaluate --device cuda --embeddings data\reports\emb\fresh --manifest data\processed\fresh_test.parquet --head models\linear_head.npz --report data\reports\linear_fresh.json
```

## Setup (Windows PowerShell, from this folder)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python -m pytest
```

With an NVIDIA GPU, install torch from `https://download.pytorch.org/whl/cu130` instead; the app then uses the GPU.

## Running the app

Online: <https://huggingface.co/spaces/Basavkiran/snake-species> (there, photos are processed on Hugging Face's
servers). To update it, sign in with `.\.venv\Scripts\hf auth login` and run `.\.venv\Scripts\python space\deploy.py`.

To run it on this computer, it needs the processed tables (see *Getting the data*) and BioCLIP 2's weights.

1. Download the model once (1.7 GB, MIT licence) into `models/`:
   ```powershell
   .\.venv\Scripts\hf download imageomics/bioclip-2 open_clip_model.safetensors open_clip_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt special_tokens_map.json --local-dir models\bioclip-2
   ```
2. Start it, then open http://127.0.0.1:7860:
   ```powershell
   .\.venv\Scripts\python app\app.py
   ```

It runs on this computer and sends no photo anywhere. The first start computes a text embedding for every species,
which takes several minutes on a laptop CPU; later starts take about half a minute, and a photo a few seconds.

How it decides:

- **Zero-shot:** each species is described by its lineage and common name, and a photo is matched against those
  texts. A trained head saved as `models/linear_head.npz` takes over if present.
- **Several photos** of one snake are averaged.
- **Country** (optional) weighs species by how often SnakeCLEF recorded them there.
- **Venom warning** when the probability of a venomous species passes 5 %. Choosing a country can add a warning but
  never removes one.

It always names a snake, even for a photo without one, and its percentages are not calibrated.

## Getting the data

The SnakeCLEF 2023 dataset covers 1,784 species. Its official server (`ptak.felk.cvut.cz`) did not respond in
December 2026, so the data comes from a community copy on Kaggle,
[raghvender/snakeclef2023hf](https://www.kaggle.com/datasets/raghvender/snakeclef2023hf). Its files can be
downloaded one at a time **without a Kaggle account**.

- **The mirror has:**
  - the iNaturalist training metadata (154,301 photos of 85,843 observations);
  - training photos at 240 px and 500 px;
  - full-size validation and test photos.

  That is 35 GB in 336,000 loose files.
- **It lacks** the validation metadata, the HerpMapper extra photos and the full-size training photos.
  The build therefore holds out its own validation split.
- **Licence:** Kaggle lists it as unknown. The photos come from iNaturalist under each photographer's licence, many
  of them non-commercial. Use them for coursework and research, and don't re-publish them.

Steps:

1. Download the training metadata (13.5 MB):
   ```powershell
   .\.venv\Scripts\python -m snakeid.data.download kaggle --get metadata
   ```
2. Download a photo sample for the notebook and for local tests: one 240 px photo each of 200 species, about
   7 MB, about 5 minutes:
   ```powershell
   .\.venv\Scripts\python -m snakeid.data.download kaggle --sample 200
   ```
   Downloading all 154,301 photos this way would take days, at one request per photo. Training attaches the
   whole mirror inside Kaggle instead.
3. Build the processed tables:
   ```powershell
   .\.venv\Scripts\python -m snakeid.data.build
   ```
   The first run looks up each species on GBIF (about 3 minutes) and on iNaturalist for common names (about 30
   minutes; skip with `--no-inat`). Answers are cached in `data/cache`.
4. Choose the iNaturalist top-up and the fresh test set:
   ```powershell
   .\.venv\Scripts\python -m snakeid.data.topup
   ```
   It searches GBIF twice per species, starting at most one search every 1.5 seconds, so a first run takes an hour
   and a half or more. Answers are cached in `data\cache\gbif_inat`, so an interrupted run resumes where it stopped.
   GBIF sometimes refuses a search (429); the command retries the missing species in up to four passes. If any are
   still missing it writes nothing and says so; run it again. It only lists photos; they are downloaded on Kaggle
   (step 4 of the Kaggle setup). Add `--limit 5` for a trial run that writes nothing.
5. Explore the data:
   ```powershell
   .\.venv\Scripts\jupyter lab notebooks\01_eda.ipynb
   ```
   The notebook shows 12 of the sample photos. Clear its outputs before publishing this repository anywhere,
   because the photo licences don't allow re-publishing.

If the official server comes back, it serves the image archives and the official validation metadata:
`download official --get metadata small`, then `extract --variant small`, then `build --images data\images\small`.
With `--images`, the build also drops rows whose photo is missing, and `--verify-images` decodes every photo.

### What the build produces (`data/processed/`)

| File | Contents |
|---|---|
| `metadata.parquet` | One row per photo: `image_path`, `file`, `split` (train / val / calib), `obs_key`, `class_id`, `binomial_name`, `code` (country), `endemic` |
| `species_info.csv` / `.json` | One row per species: names, family, `venomous`, `venom_basis`, photos and observations per split, top countries, and the same-species groups (`inat_group_size`, `canonical_class_id`, `inat_canonical`) |
| `country_priors.npz` | Training observations per (country, species), for the app's country filter |
| `build_report.json` | Rows dropped and why, how the splits were made, taxonomy match quality, where the venom flags came from |
| `topup_train.parquet` | From `snakeid.data.topup`: one row per iNaturalist photo to add to training: `file`, `photo_id`, `class_id`, `code`, `licence`, `creator` (for attribution), `observed_on` |
| `fresh_test.parquet` | The same for the fresh test set (split `test`) |
| `topup_report.json` | Top-up counts, licences, skipped species, observations per species before and after |

### Data decisions worth knowing

- **Splits are per observation.** All photos of one snake stay in the same split, and every split is chosen by
  hashing, so it comes out the same on every computer.
  - `val`: 10 % of the observations of each species that has at least 5, with at least one per such species.
    Species with fewer than 5 observations keep them all for training.
  - `calib`: 3 % of what remains, taken only from species with at least 10 observations. It is held out to
    calibrate confidence scores later.
- **Country codes are read as text.** Otherwise pandas turns Namibia's code `NA` into a missing value.
- **Taxonomy matches must be squamates.** Genus names are reused across the animal kingdom. The first build matched
  one snake to a ground beetle and another to a moth, so GBIF answers outside Squamata are rejected. Families GBIF
  can't give are taken from the species' iNaturalist ancestry; the `family_source` column says which.
- **Some classes are the same species.** 62 SnakeCLEF classes form 30 groups that iNaturalist treats as one
  species: old and new names (*Chionactis annulata* and *Sonora annulata*), two spellings (*Fowlea asperrimus* and
  *F. asperrima*), or species iNaturalist has since merged (*Crotalus tortugensis* into *C. atrox*).
  - `canonical_class_id` points each class to the one carrying iNaturalist's current name.
  - New photos go only to that class. One group (*Argyrogena fasciolata* and *Lycodon anamallensis*) has no class
    with iNaturalist's name, so it gets none.
  - The plan merges each group into one class before training (M3).
- **The top-up follows iNaturalist.**
  - Each species is searched under the name iNaturalist uses today and the names of its subspecies, through GBIF's
    copy of iNaturalist's research-grade observations.
  - Test photos were observed from July 2025, after BioCLIP 2's training data was collected. If a newer model is
    tried, move the test window past its data too (`RECENT` in `topup.py`).
  - The test set takes a quarter of each species' observations from then, at most 10. A species with fewer than 4
    gives none, so rare species keep what little there is for training.
  - Training photos were observed from 2023 on. SnakeCLEF stops in 2022, so none can be a SnakeCLEF photo. The test
    observations are left out, with any other the same observer made that day, which may show the same snake.
  - As built in December 2026, the median species has 69 training observations instead of 23. 379 species still have
    fewer than 20 (825 before): for many of them GBIF has little more to offer.
  - Only Creative Commons photos are used: CC0, CC BY, CC BY-SA, CC BY-NC and CC BY-NC-SA. NoDerivatives licences
    are left out. Most photos are non-commercial (BY-NC), so the trained model is for non-commercial use, and the
    manifests keep each photo's creator for attribution.
- **The venomous flags are provisional** unless the build report names an official list. The fallback rule flags:
  - every front-fanged snake (Elapidae, Viperidae, Atractaspididae);
  - the rear-fanged genera with recorded deaths (*Dispholidus*, *Thelotornis*, *Rhabdophis*).

  The rule leans towards "venomous" on purpose. It must be checked against an authoritative list before anyone
  relies on the app.

## Kaggle setup (needed from M2 on)

Training uses Kaggle's free GPUs, so it needs a Kaggle account. None of this is needed for M1.

1. **Account and phone verification.** Sign up at kaggle.com, then verify your phone number in your account
   settings. Kaggle requires that before a notebook can use a GPU or the internet.
2. **Sign the command line in, once:**
   ```powershell
   .\.venv\Scripts\kaggle auth login
   ```
   This opens your browser. Alternatively, create a token at https://www.kaggle.com/settings/api ("Generate New
   Token") and save it in `%USERPROFILE%\.kaggle\access_token`. Treat the token like a password.
3. **Upload the code and the processed tables** as one private dataset, for example `snakeid-data`. On the
   website, choose *Create → New Dataset* and drag in the `src` and `data\processed` folders. Alternatively, use
   `kaggle datasets create` once signed in.
4. **Run the M2 baselines.** Import `notebooks/02_kaggle_baseline.ipynb` as a Kaggle notebook, add `snakeid-data`
   and `snakeclef2023hf` with *Add Input*, set a GPU accelerator, turn the internet on and run all cells. It:
   - fetches the top-up and test photos (about 252,000, roughly 10.5 GB, estimated from a sample) into
     `/kaggle/temp`, which is not saved;
   - embeds every photo once with BioCLIP 2;
   - scores the zero-shot baseline, trains the linear head and scores it, on the validation split and the fresh
     test set.

   Save it with *Save Version*, then download `linear_head.npz` into `models/` so the app uses it. The notebook has
   run on Kaggle once, taking about 2.5 hours on two T4 GPUs.
5. **For fine-tuning (M3)** the photos themselves must be kept between sessions. The 20 GB output limit is enough,
   but saving 252,000 loose files may not work; pack them into archives if it fails.
6. **GPU time is limited** per week and per session; Kaggle shows what's left.

## Layout

```
src/snakeid/
  paths.py            data locations (override with the SNAKEID_DATA environment variable)
  data/sources.py     where the data lives: official server, Kaggle mirror layout
  data/download.py    Kaggle mirror files and photo samples; resumable official downloads
  data/extract.py     safe archive extraction (official archives)
  data/metadata.py    load, check and clean the metadata; image paths; splits
  data/taxonomy.py    GBIF and iNaturalist lookups, cached
  data/venom.py       venomous status (official list, or the provisional rule)
  data/species.py     per-species table
  data/priors.py      country priors
  data/build.py       runs the whole data pipeline
  data/topup.py       iNaturalist top-up and fresh test set: chooses the photos (through GBIF), cached
  data/more.py        lists up to 1,000 training photos a species, beyond the top-up (not used by the current head)
  data/fetch_photos.py  downloads and shrinks the chosen photos (run on Kaggle)
  labels.py           the predicted species: same-species classes merged, their text prompts
  bioclip.py          BioCLIP 2, loaded from models/
  predictor.py        probabilities, country prior, venom warning
  render.py           the app's result panel
  embed.py            embeds a list of photos, resumable
  baseline.py         zero-shot and linear-probe scores
  metrics.py          accuracy, macro-F1, venom mistakes
app/app.py            the web app
tests/                unit tests on small made-up data (no network, no model)
notebooks/01_eda.ipynb  exploratory analysis of the built data
notebooks/02_kaggle_baseline.ipynb  the M2 baselines, for a Kaggle GPU
```
