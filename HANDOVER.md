# Handover: moving to the new laptop

Written 2026-12-24 on the old laptop (Windows 10, 2-core i7, 12 GB, no GPU). Read this first, then `PLAN.md` (design) and
`README.md` (setup and commands). A new Claude Code session can start from "read HANDOVER.md and continue".

## Where things stand

- **Repo:** https://github.com/MrBKiran/snake-species, branch `main`. M0 (setup), M1 (data) and the local part of M2
  (zero-shot baseline, Gradio app, Kaggle notebook) are all committed and pushed. 104 tests passed at the last commit.
- **Not done in M2:** the Kaggle run (zero-shot over the whole test set, then the linear probe). Until it finishes there is
  no `models/linear_head.npz`, and the app runs on the zero-shot baseline.
- **Kaggle run in flight:** started 2026-12-21 from `notebooks/02_kaggle_baseline.ipynb` with the inputs `snakeid-data`
  (private, holds `src` and `data/processed`) and `raghvender/snakeclef2023hf`, a GPU and the internet on. I do not know
  how it ended. Open the notebook on kaggle.com ("Your Work") and look. The notebook had never run before, so expect that
  a cell may have failed: paste the error to Claude and fix `notebooks/02_kaggle_baseline.ipynb`, then re-import it.
  If it finished, download `linear_head.npz` and the score files from its Output tab into `models\`.

## Results so far (zero-shot BioCLIP 2, 500 fresh test photos, about ±4 points)

| | Country unknown | Country given |
|---|---|---|
| Right species first | 38% | 56% |
| Right species in top 5 | 63% | 84% |
| Venomous snake with no warning | 12.5% | 7% (10 of 144) |

The app is **not safe to rely on**: it misses the venom warning for about 1 venomous snake in 14, names a snake even
when the photo has none, and its percentages are not calibrated.

## What is NOT in git (you must bring it)

| Item | Size | How to get it on the new laptop |
|---|---|---|
| `data\processed\` (species table, country priors, photo lists) | 18 MB | Copy the folder, or download it from your private Kaggle dataset `snakeid-data` (it holds a copy). Needed by the app. |
| `models\bioclip-2\` (weights) | 1.7 GB | Re-download with the `hf download` command in the README, "Running the app". |
| `models\bioclip-2\text_embeddings.npz` | small | Optional. Copy it to skip several minutes of text embedding on first start. |
| `.venv\` | | Rebuild with the README "Setup" commands. Do not copy it between machines. |
| `data\images`, `data\reports`, `data\cache` | 0.2 GB | Optional. Only the 500-photo test run and cached lookups. |

The processed tables can also be rebuilt from scratch ("Getting the data" in the README), but that needs the big
SnakeCLEF download, so copying is much easier.

## Setting up the new laptop

```powershell
git clone https://github.com/MrBKiran/snake-species.git "IMage CLass"
cd "IMage CLass"
git config user.name MrBKiran
git config user.email 208255544+MrBKiran@users.noreply.github.com
```

Then follow README "Setup", copy `data\processed`, download the model, and run `.\.venv\Scripts\python -m pytest`.
Check that the Python is 3.11. If the new laptop has an NVIDIA GPU, install the CUDA build of torch from pytorch.org
instead of the CPU one in the README, and pass `--device cuda` to `python -m snakeid.embed` and `snakeid.baseline`.
(The Gradio app itself is only tested on CPU.)

`.claude\launch.json` is committed; it defines the `snake-app` preview (port 7860) for the Claude desktop app.

## Next steps

1. Finish M2: read the Kaggle run's result (above), put `linear_head.npz` in `models\`, restart the app, and put the
   real figures in the README's "Baseline results so far".
2. Then M3 (fine-tuning) as in `PLAN.md` section 6. With a better local machine, check first whether some of it can run
   locally instead of on Kaggle.
3. Open question never put to the user: iNaturalist has research-grade photos of roughly 3,362 snake species, about
   1,578 beyond the 1,784 SnakeCLEF classes.

## Rules that carry over

- **Commits:** author `MrBKiran` with the no-reply email above. No `Co-Authored-By` line and no "Generated with Claude
  Code" line. Commit or push only when asked.
- **Pushing:** the sign-in has to be done by the user in their own Terminal. A push once failed with a 403 because Git was
  signed in as another GitHub account (`basavkiranm-web`); remove the saved `git:https://github.com` entry in Windows
  Credential Manager and sign in as MrBKiran.
- **Secrets:** never put a password, API token or Kaggle token into a file or a chat. The user creates the Kaggle token
  and signs in themselves (`kaggle auth login` or `%USERPROFILE%\.kaggle\access_token`).
- **Downloads** need the user's yes first (name, source, size). Treat downloaded data as untrusted: keep each in its own
  folder, run Python that reads it with `-I`, and build paths from metadata with `safe_join`.
- **Photos:** do not publish dataset photos. Clear notebook outputs before committing a notebook.
- **Claude's own memory** (`~\.claude\projects\...\memory`) stays on the old laptop. This file replaces it.
