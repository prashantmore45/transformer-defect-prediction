# M8: Evaluation and error analysis (9-class)

**Status:** complete. **Scope:** every number on this page is a TEST result computed from
saved predictions of the M7 model. The test split was run through the model once; every later
number comes from that saved file. The full write-up, with every table and figure, is
`reports/evaluation_report.md`.

Evaluated model: `runs/codebert-9class-v1/best.pt` (tag `v0.8-model`; its SHA-256 is recorded in
`reports/m8/m8_1_provenance.json`). Evaluation code, tables and figures are at tag
`v0.9-evaluation`.

## 1. What was done

- **M8.1, predictions.** One-time dump of the model's scores for the validation and test splits
  (`scripts/predict_split.py`). Before the test split was read, the pipeline had to reproduce the
  validation macro-F1 stored in the checkpoint (difference 0.00000); checkpoint, manifest and
  every dump are hash-verified.
- **M8.2, headline metrics.** Accuracy, per-class precision/recall/F1 and macro-F1 (the headline
  metric), 9x9 and parent-level confusion matrices. Intervals: percentile bootstrap that
  resamples whole problems (2,000 draws, seed 42, 95%), because files from one problem are
  correlated.
- **M8.3, baselines.** Majority class, stratified random, length-only (the M7.1 models, now on
  test) and a TF-IDF + logistic regression model on the same 512-token window. Differences to
  CodeBERT use paired intervals (same resampled problems).
- **M8.4, slices and examples.** File length, confidence, whether the first compile error lies
  inside the model's window, author overlap with the training set, and the input used to label
  runtime classes; each also run for the TF-IDF baseline as a control. Fifteen randomly drawn
  examples were read.
- **M8.5, random-split comparison.** A second model trained on a submission-level random split
  shows what leakage would have done to the reported score.
- **M8.6, report and figures.** `reports/evaluation_report.md`; eight figures in
  `reports/figures/m8/`.

## 2. Deviations from Master Plan v3 (the plan itself is unchanged)

- The plan treated the random-split comparison as an evaluation of existing splits. Evaluating
  one model on both would be invalid (a model trained on the random split has seen the test
  problems), so M8.5 trained a second model, `codebert-9class-random-split-v1`, with the M7
  recipe (its config differs from `configs/train.yaml` only in run name and cache directory; a
  test enforces this).
- A TF-IDF + logistic regression baseline was added (the plan listed the length-only baseline;
  a classical text model was an optional extension). It was revised once after its first run
  (it hit the solver's iteration limit and its best C sat at the edge of the search grid); the
  decision used validation diagnostics only. See `reports/m8/m8_3_revision_note.md`.
- Slice analyses, the first-error visibility measurement and the author-overlap check go beyond
  the plan's qualitative error analysis; they were added to test specific hypotheses.
- The hierarchical-head follow-up was decided from the evidence: no (section 4).

## 3. Run facts

- Predictions: one pass over a split takes about 1.5 minutes on the RTX 3050 laptop GPU (bf16,
  eval batch 8). The comparison model R trained on 2026-10-20 (14:33 to 16:20, 1 h 47 min,
  5 epochs, best epoch 5, validation macro-F1 0.4064).
- Work dates: predictions and headline metrics 2026-10-17, baselines 2026-10-18, slice
  analyses 2026-10-19, random-split model 2026-10-20, leakage comparison 2026-10-24,
  figures 2026-10-25.
- The full test suite had 557 tests passing at the end of M8.4; M8.5 and M8.6 added more.

## 4. Results (test split, 9,139 files from 1,251 problems)

| system | accuracy | macro-F1 |
|---|---|---|
| CodeBERT (M7) | 0.378 [0.368, 0.389] | **0.355** [0.332, 0.375] |
| TF-IDF + logistic regression | 0.344 [0.334, 0.354] | 0.264 [0.240, 0.288] |
| Stratified random | 0.227 [0.219, 0.235] | 0.113 [0.107, 0.119] |
| Length only | 0.173 [0.166, 0.180] | 0.077 [0.070, 0.084] |
| Majority class | 0.328 [0.318, 0.337] | 0.055 [0.054, 0.056] |

- CodeBERT minus TF-IDF: macro-F1 +0.091 [0.063, 0.118]; the gain is concentrated in short files
  and the runtime classes and vanishes above 1,024 tokens.
- Per-class F1: ERROR_FREE 0.350, SYNTAX 0.418, SEMANTIC 0.444, LINKER 0.076, SIGSEGV 0.237,
  SIGFPE 0.271, SIGABRT 0.371, NZEC 0.681, LOGICAL 0.348. LINKER performance is very weak
  (3 of 54 test files correct).
- Compile errors beyond the 512-token window are almost never found (SYNTAX recall 0.02,
  SEMANTIC 0.15, against 0.28 and 0.38 for visible errors in files of the same length);
  55.3% of test files are truncated.
- ERROR_FREE and LOGICAL are fallback classes (the model separates them only 55.2% of the
  time); confidence scores are overconfident; author overlap does not inflate the results.
- A random split reported macro-F1 0.443 against 0.355 (+0.088 [0.058, 0.117]), but on the
  1,739 files in both test sets the difference is +0.020 [-0.012, 0.052]; leakage is visible in
  exact duplicates and same-author resubmissions.
- Decision: **no hierarchical head.** Only 7.2% of errors stay inside the correct parent class
  against 15.8% expected if errors ignored the hierarchy.

## 5. Exit criteria and decisions

| Criterion (Master Plan v3, M8) | Evidence |
|---|---|
| All headline numbers computed for all 9 classes | `reports/m8/test_overall.csv`, `reports/m8/test_per_class.csv` |
| Split-leakage comparison and length-only baseline both reported | report sections 5 and 7; `reports/m8/compare_test_systems.csv`, `reports/m8/random_split/compare_*.csv` |
| Clear yes/no on the hierarchical-head follow-up, with reasoning | report section 9.1 (D1); `reports/m8/test_parent_stats.csv` |

Decisions (report section 9.1):

- **D1.** No hierarchical head.
- **D2.** Head-only truncation is kept for the delivered system; head-plus-tail input is future
  work.
- **D3.** The M7 checkpoint (tag `v0.8-model`) goes to M9 unchanged; nothing was tuned or
  retrained after the test numbers were seen.
- **D4.** For M9: show confidence as a model score, not a probability, and warn when the input
  exceeds 512 tokens.

## 6. Limitations

Each item is marked as a measured finding or an untested hypothesis in report section 8.

- One training run per model (seed 42): intervals cover test-set sampling only, so run-to-run
  variance is not measured.
- Thin rare classes: LINKER 54, NZEC 66 and SIGFPE 110 test files; LINKER F1 has an interval of
  [0.000, 0.167].
- No correction for multiple comparisons; marginal results (for example SEMANTIC +0.025 over
  TF-IDF) should not be relied on.
- Labels are tied to one toolchain (g++ 15.2.0, -O0) and, for runtime classes, to the sample
  input; ERROR_FREE and LOGICAL overlap heavily (the model separates them 55.2% of the time).
- The 512-token window hides compile errors beyond it (measured); explanations such as
  insensitivity to one-token syntax errors are untested hypotheses.
- The random-split comparison has one run per model and different test sets, so its headline
  gap cannot be attributed to leakage alone.

## 7. Artifacts and reproduction

| File | Content |
|---|---|
| `reports/evaluation_report.md` | the full report |
| `reports/m8/val_predictions.parquet`, `reports/m8/test_predictions.parquet` | the one-time prediction dumps (scores per file) |
| `reports/m8/test_overall.csv`, `test_per_class.csv`, `test_parent_stats.csv`, `test_confusion_9x9.csv` | headline results with intervals |
| `reports/m8/compare_test_*.csv` | CodeBERT against the baselines (paired) |
| `reports/m8/slices/` | slice analyses (length, confidence, visibility, author overlap, input source) |
| `reports/m8/random_split/` | random-split model: prediction dumps, training record, comparison tables |
| `reports/figures/m8/` | the eight figures with their input hashes |
| `reports/m8/*provenance.json` | input hashes for each step |
| `runs/codebert-9class-v1/best.pt` | evaluated weights (about 0.5 GB, git-ignored) |

Reproduce at tag `v0.9-evaluation`; the command for every step is in report section 9.3. Runs
are reproducible from the seed up to GPU nondeterminism. `reports/m8_examples/` is deliberately
not in git (source excerpts; the license for redistributing snippets is to be confirmed).
