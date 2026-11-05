# Transformer-Based Multiclass Software Defect Prediction

An AI-powered software defect prediction system leveraging **transformer-based models**,
with **CodeBERT** as the primary model, to classify source code into multiple software
defect categories.

> **Status:** 🚧 In development: M0–M8 complete (tag `v0.9-evaluation`). A CodeBERT 9-class
> classifier is trained and evaluated (test macro-F1 0.355; see `reports/evaluation_report.md`).
> M9 (prediction system integration) is next. Full roadmap: `MASTER_IMPLEMENTATION_PLAN.md`.

---

## Problem Statement

Traditional software defect prediction relies on handcrafted software metrics and binary
classification (defective vs. non-defective). These approaches fail to capture the semantics
of source code and cannot identify the *type* of defect present.

This project analyses source code directly using transformer models to perform **multiclass
software defect prediction**, helping developers identify specific defect categories.

## Objectives

- Develop a transformer-based multiclass defect prediction framework
- Fine-tune CodeBERT for defect-type classification
- Compare against alternative code encoders
- Provide explainable, token-level defect analysis
- Serve predictions through a working web interface

## Planned Approach

| Component | Technology |
|---|---|
| Dataset | IBM Project CodeNet (C++ submissions) |
| Primary model | CodeBERT |
| Comparison models | UniXcoder, GraphCodeBERT, RoBERTa *(planned)* |
| Backend | FastAPI |
| Frontend | Streamlit |
| Framework | PyTorch + Hugging Face Transformers |
| Headline metric | Macro-F1 (chosen for class imbalance) |

## Project Structure

Current state of the repository:

```text
transformer-defect-prediction/
├── app/            # Streamlit frontend
├── configs/        # YAML configuration
├── docs/           # Design documentation
├── src/sdp/        # Main package
│   ├── api/        # FastAPI service
│   └── model/      # Model implementations
├── tests/          # Test suite
├── pyproject.toml
└── requirements.txt
```

Additional modules (`data/`, `training/`, `evaluation/`) will be added as milestones complete.

## Setup

Requires **Python 3.12**.

```bash
git clone https://github.com/<your-username>/transformer-defect-prediction.git
cd transformer-defect-prediction

# Windows
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate

# PyTorch is installed CPU-only; training runs on Colab GPU
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

## Roadmap

Full detail, rationale and exit criteria for every milestone live in
`MASTER_IMPLEMENTATION_PLAN.md` (current: v3). Completed milestones are documented in `docs/`
and their results in `reports/`.

| | Milestone | Status |
|---|---|---|
| M0 | Project skeleton + walking skeleton | ✅ `v0.1-skeleton` |
| M1 | Dataset acquisition & EDA | ✅ `v0.2-dataset` |
| M2 | Label engineering, dedup, leakage-safe split | ✅ `v0.3-labels` |
| M3 | Tokenization & training data pipeline | ✅ `v0.4-tokenized` |
| M4 | Tier 2 label derivation (SYNTAX/SEMANTIC/LINKER) | ✅ `v0.5-tier2` |
| M5 | Tier 3 label derivation (SIGSEGV/SIGFPE/SIGABRT/NZEC) | ✅ `v0.6-tier3` |
| M6 | Unified 9-class dataset assembly | ✅ `v0.7-dataset9` |
| M7 | CodeBERT fine-tuning (9-class) | ✅ `v0.8-model` |
| M8 | Evaluation & error analysis | ✅ `v0.9-evaluation` |
| M9 | Prediction system integration | ⏳ next |
| M10 | System testing, docs, repo polish | ⏳ |
| M11 | Report, paper draft, presentation, viva prep | ⏳ |

Optional extensions after M11 (Master Plan v3, section 4): a model comparison study,
explainability (attention heatmaps) and deployment polish. The M8 evidence points to an input
window that also covers the end of a file as the most useful model improvement
(`reports/evaluation_report.md`, section 9.2).

## Current Limitations

**Implemented:** dataset acquisition and labelling (nine defect classes derived from judge
verdicts, g++ diagnostics and sandboxed execution), a leakage-safe problem-level split,
tokenization, CodeBERT fine-tuning, and a full test-split evaluation
(`reports/evaluation_report.md`).

**Not yet implemented:** the trained model is not connected to the API and web UI, which still
return placeholder scores (M9); final repository documentation and a clean-clone check (M10);
the final report, paper draft and viva preparation (M11).

**Model limitations (measured in M8):** test macro-F1 is 0.355; LINKER performance is very weak;
compile errors beyond the 512-token input window are almost never found; ERROR_FREE and LOGICAL
are close to indistinguishable; confidence scores are overconfident. Labels come from one
toolchain (g++ 15.2.0). Details and evidence: `reports/evaluation_report.md`, section 8.

## Team

**BE Final Year Project · Group 42**
Department of Computer Engineering, Sinhgad Institute of Technology
Savitribai Phule Pune University · AY 2026–27

**Guide:** Prof. V. M. Chavan

**Members:** Prashant More · Swagat Tonage · Omkar Wadle · Vidya Shinde

## License

MIT — see [LICENSE](LICENSE).
