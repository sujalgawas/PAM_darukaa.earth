# 🐦 BioDCASE 2026 — Acoustic Bird Population Counting

> Estimate the population count of bird species in zoo aviaries using only passive acoustic recordings.

[![HuggingFace Models](https://img.shields.io/badge/🤗_Models-sujalgawas/avial--count--prediction-blue)](https://huggingface.co/sujalgawas/avial-count-prediction)
[![Dataset](https://img.shields.io/badge/🤗_Dataset-Emreargin/BioDCASE2026-green)](https://huggingface.co/datasets/Emreargin/BioDCASE2026_Bird_Counting)
[![Python](https://img.shields.io/badge/Python-3.9+-yellow)](https://python.org)

---

## 📋 Overview

This repository implements a four-stage pipeline for the [BioDCASE 2026 Bird Counting Challenge](https://huggingface.co/datasets/Emreargin/BioDCASE2026_Bird_Counting). Given thousands of 3-second audio clips from zoo aviaries, the system predicts how many individuals of each target species are present.

**Target Species:**

| Species | Scientific Name |
|---|---|
| Greater Flamingo | *Phoenicopterus roseus* |
| Red-billed Quelea | *Quelea quelea* |
| Hadada Ibis | *Bostrychia hagedash* |

**Pipeline at a glance:**

```
Raw Audio → Species Detection (ARIA) → Feature Extraction → Calibration → Population Estimate
```

![Pipeline Diagram](pipeline_diagram.png)

---

## 🗂️ Project Structure

```
.
├── run_pipeline.py            # Main orchestrator — run everything from here
├── config.py                  # Central configuration (species, thresholds, paths)
├── data_loader.py             # Stage 0: Download & stream audio from HuggingFace
├── detect_species.py          # Stage 1: ARIA / BirdNET species detection
├── feature_extraction.py      # Stage 2: Detection stats, bout analysis, MAAD indices
├── calibrate_and_evaluate.py  # Stage 3: Ridge regression calibration + LOO-CV
├── submission.py              # Format & validate submission CSV
├── requirements.txt           # Python dependencies
├── technical_report.md        # Full technical report (methodology, results, limitations)
├── pipeline_diagram.png       # Visual pipeline flowchart
│
├── data/
│   ├── ground_truth.csv       # Aviary-level population counts (dev set)
│   ├── recording_info.csv     # Recording metadata
│   ├── detections/            # Stage 1 output (auto-generated)
│   ├── features/              # Stage 2 output (auto-generated)
│   └── raw/                   # Downloaded audio (temporary, deleted in disk-safe mode)
│
├── models/                    # Fitted regression models (.pkl) + detector assets
└── submissions/               # Final prediction CSVs (auto-generated)
```

---

## ⚙️ Setup

### Prerequisites

- **Python 3.9+** (3.10 or 3.11 recommended)
- **~50 GB free disk space** (or use `--disk-safe` mode with ~5 GB)
- **HuggingFace account** with an access token for downloading the dataset

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/biodcase-bird-counting.git
cd biodcase-bird-counting
```

### Step 2: Create a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs:

| Package | Purpose |
|---|---|
| `aria-inference` | ARIA ensemble species detector (primary) |
| `birdnetlib` | BirdNET detector + embeddings (optional alternative) |
| `huggingface_hub`, `datasets` | Download audio and metadata from HuggingFace |
| `pandas`, `numpy` | Data manipulation |
| `scikit-learn` | Ridge regression, LOO-CV, StandardScaler |
| `hdbscan` | Embedding clustering for distinct caller estimation |
| `scikit-maad` | Acoustic complexity indices (ACI, NDSI, BI, etc.) |
| `soundfile`, `scipy` | Audio I/O |
| `tqdm` | Progress bars |
| `joblib` | Model serialisation |

### Step 4: Authenticate with HuggingFace

```bash
huggingface-cli login
```

Enter your HuggingFace access token when prompted. This is required to download the dataset.

> **Note:** Alternatively, you can set the `HF_TOKEN` environment variable:
> ```bash
> export HF_TOKEN="hf_your_token_here"   # Linux/macOS
> $env:HF_TOKEN="hf_your_token_here"     # Windows PowerShell
> ```

---

## 🚀 Execution

### Quick Start (Recommended)

The fastest way to run the full pipeline end-to-end:

```bash
python run_pipeline.py --stage all --fast --disk-safe
```

This takes **~4–5 hours** and:
- Downloads metadata
- Subsamples 12% of clips per aviary (stratified by time)
- Runs batch species detection with ARIA
- Extracts features (detection stats + bout analysis)
- Calibrates per-species models
- Processes all 10 eval aviaries
- Generates `submissions/submission.csv`
- Uploads models to HuggingFace

---

### Stage-by-Stage Execution

For more control, run each stage individually:

#### Stage 0: Download Metadata

```bash
python run_pipeline.py --stage metadata
```

Downloads `ground_truth.csv` and `recording_info.csv` (~KBs, instant).

#### Stage 1: Species Detection

**Disk-safe mode** (recommended if free disk < 45 GB):
```bash
python run_pipeline.py --stage detect --disk-safe
```

**Batch mode** (requires ~40 GB free for all dev aviaries):
```bash
python run_pipeline.py --stage download
python run_pipeline.py --stage detect
```

#### Stage 2: Feature Extraction

```bash
python run_pipeline.py --stage features
```

Reads detections from `data/detections/` and writes feature table to `data/features/features.csv`.

#### Stage 3: Calibration

```bash
python run_pipeline.py --stage calibrate
```

Fits per-species Ridge regression models, evaluates with LOO-CV, and saves models to `models/`.

#### Stage 4: Eval Inference

```bash
python run_pipeline.py --stage eval
```

Processes all 10 eval aviaries incrementally and writes `submissions/submission.csv`.

---

### Command Reference

| Flag | Description | Default |
|---|---|---|
| `--stage` | Pipeline stage: `metadata`, `download`, `detect`, `features`, `calibrate`, `eval`, `all` | *required* |
| `--detector` | Species detector: `aria` or `birdnet` | `aria` |
| `--disk-safe` | Process incrementally (download → detect → delete). Use if free disk < 45 GB | off |
| `--fast` | ★ Subsample clips + batch detection (~10–20× faster) | off |
| `--sample-ratio` | Fraction of clips to process in fast mode | `0.12` |
| `--batch-size` | Clips per batch in disk-safe mode | `500` |
| `--audio-root` | Root directory for audio files | `data/raw` |
| `--upload-hf` | Force upload models to HuggingFace | off (auto on `calibrate`/`all`) |

### Example Commands

```bash
# Fast mode with 15% sampling (slightly more accurate, slightly slower):
python run_pipeline.py --stage all --fast --disk-safe --sample-ratio 0.15

# Use BirdNET detector instead of ARIA:
python run_pipeline.py --stage all --fast --disk-safe --detector birdnet

# Only re-calibrate (after tweaking features):
python run_pipeline.py --stage calibrate

# Only run eval (models must already exist):
python run_pipeline.py --stage eval --fast --disk-safe

# Run eval with full data (no subsampling, slow but precise):
python run_pipeline.py --stage eval --disk-safe
```

---

## 📊 Output

### Submission Format

The final submission CSV (`submissions/submission.csv`) follows the challenge format:

```csv
aviary_id,species,predicted_count
eval_aviary_1,Greater Flamingo,87
eval_aviary_1,Red-billed Quelea,0
eval_aviary_1,Hadada Ibis,12
...
```

### Inspecting Results

```bash
# Pretty-print the submission:
python submission.py

# Or specify a path:
python submission.py submissions/submission.csv
```

### Key Output Files

| File | Description |
|---|---|
| `data/detections/all_target_detections.csv` | All target-species detections across dev aviaries |
| `data/features/features.csv` | Feature vectors per (aviary, species) pair |
| `models/*_model.pkl` | Fitted Ridge regression models (one per species) |
| `submissions/submission.csv` | Final predictions for eval aviaries |

---

## 🔧 Configuration

All tuneable parameters are in [`config.py`](config.py):

| Parameter | Default | Description |
|---|---|---|
| `DETECTION_CONF_THRESHOLD` | `0.50` | Minimum confidence to keep a detection |
| `HIGH_CONF_THRESHOLD` | `0.70` | Threshold for "high-confidence" feature computation |
| `BOUT_GAP_SECONDS` | `6.0` | Max gap between detections in the same bout |
| `CLIP_SAMPLE_RATIO` | `0.12` | Fraction of clips sampled in `--fast` mode |
| `BATCH_SIZE_CLIPS` | `500` | Clips per download batch in disk-safe mode |
| `MAX_DISK_GB` | `45` | Abort download if free disk is below this |
| `MAAD_ENABLED` | `True` | Enable scikit-maad acoustic index computation |

---

## ❓ Troubleshooting

### "Disk space critically low" error

Use `--disk-safe` and/or `--fast` mode. These process audio in small batches and delete clips after detection, keeping peak disk usage under ~2 GB.

```bash
python run_pipeline.py --stage all --fast --disk-safe
```

### "aria-inference not installed" error

Install the ARIA detector:

```bash
pip install aria-inference
```

Or use BirdNET as a fallback:

```bash
pip install aria-inference-birdnet
python run_pipeline.py --stage all --fast --disk-safe --detector birdnet
```

### "No detections found across any aviary"

1. Verify the detector is installed: `python -c "import aria_inference; print('OK')"`
2. Check that HuggingFace authentication is working: `huggingface-cli whoami`
3. Ensure you have network access to download audio clips.

### "merge produced empty table" during calibration

This means the feature table couldn't be matched with ground truth. Run the metadata stage first:

```bash
python run_pipeline.py --stage metadata
```

Then re-run calibration:

```bash
python run_pipeline.py --stage calibrate
```

### Slow processing (~28s per clip)

You're likely running disk-safe mode without `--fast`. Each clip incurs model initialisation overhead. Switch to fast mode:

```bash
python run_pipeline.py --stage detect --fast --disk-safe
```

### Models not uploading to HuggingFace

Ensure you're logged in and the repo exists:

```bash
huggingface-cli login
huggingface-cli repo create sujalgawas/avial-count-prediction --type model
```

---

## 📄 Documentation

- **[Technical Report](technical_report.md)** — Full methodology, experiments, evaluation results, failure cases, and future improvements (4 pages).

---

## 📜 License

This project is developed for the BioDCASE 2026 Bird Counting Challenge.

---

*Built by Sujal Gawas at Darukaa Earth.*
