# M9: Prediction system integration

**Status:** complete (tag `v0.10-app`). **Scope:** the M7 model, unchanged, served through the
FastAPI backend and the Streamlit page. Nothing about the model, its configuration or the data
changed in M9 (decision D3); this page covers how the trained weights are loaded, run and shown.

Served model: `runs/codebert-9class-v1/best.pt` (tag `v0.8-model`, SHA-256
`a8eb6254c41536b99d32c3e921f1bab53f3d07a183b6a58a916c7af719aafddd`, the value recorded in
`reports/m8/m8_1_provenance.json`). The API refuses to start if the file's hash differs.

## 1. What was done

- **M9.1a, app taxonomy.** The class list the API used (`src/sdp/taxonomy.py`) was still a
  six-class placeholder from the M0 skeleton, so a real prediction could not even be returned
  through the schema. It is now a re-export of `sdp.data.taxonomy`, so the API, the placeholder
  predictor and the tests share the model's class names and order. Also added: blank code is
  rejected, the response gained optional truncation and device fields, an `SDP_CONFIG`
  environment variable can select another config file, and the tests force the placeholder
  predictor (`configs/app_test.yaml`).
- **M9.1b, predictor.** `CodeBERTPredictor` (`src/sdp/model/codebert.py`) implements the existing
  `Predictor` Protocol. It checks the checkpoint hash, loads the model with the M8 loader
  (`sdp.evaluation.predictions.load_model`), tokenizes the way the M3 cache was built (head
  truncation to 512 tokens), runs one unpadded sequence, and returns softmax scores in class-ID
  order. `build_predictor` gained a `codebert` branch that imports torch lazily.
- **M9.2, verification.** `scripts/verify_serving.py` compares the serving path with the M3 and
  M8 artifacts on validation files only (section 4).
- **M9.3, API.** The predictor is built once at start-up. If that fails (wrong hash, missing
  checkpoint) the server stops; it never falls back to the placeholder. `/health` reports the
  model, device, precision and verified checkpoint hash; `/predict` returns a generic 500 on an
  unexpected failure.
- **M9.4, UI.** `app/streamlit_app.py` labels the output "model score", shows a long-input banner,
  adds short captions for LINKER, SIGFPE and NZEC, and shows device and precision.
- **M9.5, tests.** `tests/test_api_codebert.py` (section 5).
- A Windows-only import-order fix (pandas before torch) removes a pyarrow traceback in pytest.

## 2. Deviations from Master Plan v3 (the plan itself is unchanged)

- The plan described M9 as a drop-in replacement of `DummyPredictor`. It also needed the
  taxonomy migration in M9.1a, because the API still carried the skeleton's six-class list.
- M9.2 (serving verification against the M3 and M8 evidence) is not in the plan; it was added so
  that "the app reproduces the evaluation" is measured, not assumed.
- The start-up hash check is an addition that enforces decision D3 in code.
- The plan's open question about the serving device is settled as `device: auto` (section 3).
- The plan said to "consider" a caveat for thin classes; it is a static caption for LINKER,
  SIGFPE and NZEC (decision D4 itself covers the model-score wording and the truncation warning).
- Not done, on purpose: score calibration (it would change the model's outputs, against D3),
  batching or queues, containers, and language detection of the input.

## 3. How it fits together

```text
Streamlit page (app/streamlit_app.py)
   --HTTP-->  FastAPI (src/sdp/api/main.py)  /health  /predict
                 --> CodeBERTPredictor (src/sdp/model/codebert.py)
                        --> load_model (src/sdp/evaluation/predictions.py) --> best.pt
```

The page knows nothing about models or the `sdp` package; it only calls the API.

`configs/app.yaml`, section `predictor:`

| key | meaning |
|---|---|
| `type` | `codebert` (default) or `dummy` (random placeholder scores) |
| `name` | model name reported in every response |
| `checkpoint_path` | path to `best.pt`, relative to the repository root |
| `expected_sha256` | the checkpoint must hash to this value or start-up fails |
| `device` | `auto`: CUDA if a GPU is available (bf16 autocast when the GPU supports it, otherwise fp32), else CPU in fp32; `cuda`: the same, but an error if there is no GPU; `cpu`: CPU in fp32 |

Requests: 1 to 50,000 characters of code; blank or oversized input is rejected with 422 before
the model is called. Responses: `predicted_class`, `confidence`, `probabilities` (nine scores in
class-ID order), `model_name`, `is_placeholder`, `truncated`, `tokens_total`, `tokens_read`,
`device`. The field names `confidence` and `probabilities` are kept for API stability; the values
are uncalibrated model scores (D4).

## 4. Serving verification (M9.2, validation files only)

Sample: 829 validation files (up to 100 per class, seed 42). Output: `reports/m9/`. The sample
is stratified by class, so rates below describe this sample, not the class mix of the test split.

| check | result |
|---|---|
| token IDs equal the M3 cache | 829 of 829 identical (all sampled files were UTF-8 with LF) |
| predicted class equals the M8 validation dump | 826 of 829 (99.64%) |
| the 3 disagreements | near-ties in the M8 dump: top-2 logit margins 0.0, 0.0156 and 0.0 |
| logit difference to the dump | median 0.0156, 95th percentile 0.031, maximum 0.14 |
| CPU (fp32) against CUDA (bf16), 180 files | same class for 99.4%; logit difference median 0.014, maximum 0.058 |
| time per request: tokenize, forward pass, copy of the logits to the CPU | CUDA median 14.1 ms (p95 16.8); CPU median 248.9 ms (p95 263.8) |
| start-up (hash check, load, warm-up) | 9 s in three runs and 32 s in one (2026-12-26 14:40) |

- The time per request excludes softmax, HTTP and the Streamlit page.
- The logit differences and the three class changes are consistent with bf16 rounding (the M8
  dump was made in padded batches of 8, the server runs one unpadded sequence); rounding was not
  separately proven. The effect on the test metrics was not measured: the test split was not
  re-run in M9, by design.
- The 32 s start-up is probably a cold disk cache (the file is hashed and then loaded); this was
  not tested. Hardware: RTX 3050 Laptop GPU; CPU timings are from the same laptop.

## 5. Tests (628 passing at the end of M9; 43 added)

`tests/test_api_codebert.py` has 19 tests: 6 always run (a tiny random-weight predictor behind the
real API) and 13 need the checkpoint and the M6/M8 artifacts (they skip when absent: 6 passed,
5 skipped without them).

| case (report Table 7.4) | test | result |
|---|---|---|
| TC-15 health after start-up, model loaded | `test_health_reports_trained_model` | pass |
| TC-16 valid program: class and nine scores summing to 1 | `test_valid_program_returns_nine_scores`, `test_api_reports_real_predictor_not_placeholder` | pass |
| TC-17 empty input: clear error, model not called | `test_invalid_input_never_reaches_predictor` (empty, whitespace, oversized) | pass |
| TC-18 over 512 tokens: truncation flag set | `test_api_sets_truncation_flag` (512 and 513 tokens), `test_long_input_is_truncated_and_flagged` | pass |
| TC-19 same class as the offline evaluation | `test_matches_offline_evaluation` (the most confident validation file for each of the 9 predicted classes) | pass |
| TC-20 `is_placeholder` is false | `test_health_reports_trained_model`, `test_api_reports_real_predictor_not_placeholder` | pass |

The warning shown to the user in TC-18 (the banner) was checked by hand (screenshots below); the
tests check the flag that drives it. A CRLF input is tested only for a valid response.

Manual checks of the page: real prediction on the default sample; long-input banner (a synthetic
program of 400 declarations, 402 lines, 2,808 tokens, 512 read); empty input message; placeholder
warning and the LINKER, SIGFPE and NZEC captions (using the placeholder config); backend-unreachable
state.

![Real prediction](screenshots/m9_real_prediction.png)

![Long-input banner](screenshots/m9_long_input_banner.png)

The long input is a synthetic program of 400 declarations (402 lines). The screenshot shows the
banner, not accuracy: the page predicts SYNTAX. A 40-declaration version that fits in the window
(288 tokens, closing brace visible) was also predicted SYNTAX (61.7%, SEMANTIC 33.0%), so the
missing closing brace after truncation does not explain it. Inputs like these have no includes or
input and output and probably look unlike the training files (not tested).

![LINKER caption, placeholder predictor](screenshots/m9_placeholder_linker_caption.png)

The last image is produced with the placeholder predictor, so its scores are random; it only
shows the caption.

## 6. Exit criteria and decisions

| Criterion (Master Plan v3, M9) | Evidence |
|---|---|
| `CodeBERTPredictor` conforms to the `Predictor` Protocol and the API loads it at start-up | `src/sdp/model/codebert.py`, `src/sdp/api/main.py`; `test_implements_predictor_protocol` |
| The page shows real 9-class scores; `is_placeholder` is false | section 5 screenshots; `/health` and `/predict` tests |
| Input validation and truncation handling | 422 on blank or oversized input; `truncated`, `tokens_total`, `tokens_read` |
| Integration tests through `/predict` | section 5 |

- **D3.** The M7 checkpoint is used unchanged; the hash check at start-up enforces it, and a
  one-digit change to the expected hash was shown to stop the server.
- **D4.** The page calls the output a model score (not a probability), repeats the M8 finding that
  scores are overconfident, and warns when the input exceeds 512 tokens.

## 7. Limitations

- The model is the M8 model: test macro-F1 0.355, LINKER performance very weak, compile errors
  beyond the 512-token window almost never found (`reports/evaluation_report.md`). Single demo
  predictions are examples, not evidence; cite the M8 numbers.
- Single examples, not tested further: a synthetic program of 400 declarations was predicted
  SYNTAX at 81.4% and a 40-declaration version at 61.7%. Inputs unlike contest submissions may be
  classified as compile errors.
- Not measured: the sampled files in M9.2 contained no CRLF or non-UTF-8 files, so how often CRLF
  input changes the tokens is unknown. The pasted text is tokenized as given, with no
  line-ending normalization, to match training.
- Measured on samples: bf16 on CUDA and fp32 on CPU can pick a different class on a near-tie
  (1 of 180 files between the two devices; 3 of 829 against the M8 dump).
- The API accepts concurrent requests, but the predictor serializes tokenization and the forward
  pass with a lock; there is no batching. GPU memory use of the server was not measured.
- The server accepts any text up to the size limit; there is no check that the input is C++.
- A fresh machine needs two things that are not in git: the checkpoint at
  `runs/codebert-9class-v1/best.pt` (about 0.5 GB) and the `microsoft/codebert-base` files in the
  local Hugging Face cache, because the loader works offline.
- Expected harmless log lines: a notice that the base model's pooler weights are unused (the
  classifier has no pooler by design) and, once per process, a tokenizer warning that a sequence is
  longer than 512 tokens (the predictor truncates it).
- Dependency alerts reported by GitHub (30 at the time of writing) are reviewed in M10.

## 8. Artifacts and reproduction

| File | Content |
|---|---|
| `src/sdp/model/codebert.py` | `CodeBERTPredictor`, `resolve_device` |
| `src/sdp/model/__init__.py` | `build_predictor` with the `codebert` branch |
| `src/sdp/api/main.py`, `src/sdp/schemas.py`, `src/sdp/taxonomy.py`, `src/sdp/config.py` | API, contracts, class list, config loading |
| `app/streamlit_app.py` | the page |
| `configs/app.yaml`, `configs/app_test.yaml` | real and placeholder configuration |
| `scripts/verify_serving.py`, `reports/m9/` | serving verification and its output |
| `tests/test_codebert_predictor.py`, `tests/test_api_codebert.py`, `tests/test_app_taxonomy.py` | new tests |
| `docs/screenshots/` | the three screenshots |

Run (two terminals; no `--reload`, which would reload the 0.5 GB model on every file save):

```bash
python -m uvicorn sdp.api.main:app --host 127.0.0.1 --port 8000
python -m streamlit run app/streamlit_app.py
```

Placeholder mode without the checkpoint (PowerShell; on Linux use `export SDP_CONFIG=...`):

```powershell
$env:SDP_CONFIG = "$PWD\configs\app_test.yaml"
python -m uvicorn sdp.api.main:app --host 127.0.0.1 --port 8000
```

Verify: `python scripts/verify_serving.py` (needs the checkpoint, the corpus and the base model
cache) and `python -m pytest -q`. Work dates (verification runs): M9.1a 2026-12-20, M9.2
2026-12-22, M9.3 2026-12-24, M9.4 2026-12-25, M9.5 2026-12-26.
