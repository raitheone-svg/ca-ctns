# CA-CTNS — Censoring-Aware Continuous-Time Neural Survival

Reference implementation for the manuscript *"Continuous-Time Neural Survival
Learning for Time-to-Failure Prediction from Irregular Operational Traces under
Right Censoring."* Pure PyTorch + NumPy. Runs on CPU; set up for GitHub Codespaces.

The contribution over prior continuous-time neural survival models (SODEN,
Bleistein et al. 2024) is isolated in the code:
1. **Informative / dependent censoring** — the observation-censoring intensity is
   modelled jointly with the event hazard on the shared NCDE latent state.
2. **Calibration- and uncertainty-first** training — an IPCW integrated-Brier term
   in the objective plus conformalized time-to-failure lower bounds.

## Layout
```
ca_ctns/        model + baselines, losses, metrics, conformal, training, synthetic benchmark
scripts/
  run_synthetic.py        synthetic benchmark (no download needed)
  run_real_backblaze.py   real experiment on Backblaze Drive Stats
  get_backblaze.sh        downloads one quarter of Backblaze Drive Stats (MIT-licensed)
.devcontainer/            Codespaces: Python 3.11 + CPU PyTorch 2.2.2 + deps
requirements.txt          numpy / pandas / scikit-learn / scipy / tqdm (torch installed separately, CPU)
results/, results_abl/    committed SYNTHETIC results from an earlier reduced-scale run (illustrative)
```

## Quick start in GitHub Codespaces
1. Push this repo to GitHub (see "Commit & push" below).
2. On the repo page: **Code → Codespaces → Create codespace on main**. The
   devcontainer installs CPU PyTorch + deps automatically (first build ~2–3 min).
3. **Synthetic benchmark** (no data, ~1 min, validates everything):
   ```bash
   python scripts/run_synthetic.py --smoke
   python scripts/run_synthetic.py --ablations     # full synthetic grid
   ```
4. **Real data (Backblaze Drive Stats — public, MIT License, cite Backblaze):**
   ```bash
   bash scripts/get_backblaze.sh Q1 2025 ST16000NM001G   # filters to one model -> tens of MB
   python scripts/run_real_backblaze.py --data_dir data/backblaze --model ST16000NM001G
   ```
   If the model name isn't present, the script prints the most common models in
   that quarter — pick one and re-run. Results go to `results_backblaze/metrics.json`.

## Local (macOS / Linux, no Codespace)
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/run_synthetic.py --smoke
```

## Commit & push (you do this; set your own identity)
```bash
cd <this folder>
git init && git add . && git commit -m "CA-CTNS: survival model + Codespaces + Backblaze"
git branch -M main
git remote add origin https://github.com/<you>/ca-ctns.git   # create the empty repo on GitHub first
git push -u origin main
```

## Honesty notes
- The named baselines are mechanistic reimplementations in a shared harness, not
  the original authors' code; compare against pycox / SODEN / the Bleistein repo too.
- `results/` holds a reduced-scale **synthetic** run (illustrative); real-data
  numbers come only from running `run_real_backblaze.py` on downloaded data.
- Backblaze Drive Stats is free under the MIT License; cite Backblaze if you use it.
