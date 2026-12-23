"""M9.2: verify the serving path against the M8 evidence (validation split only).

Checks, on a stratified sample of validation files:
  1. Tokenization parity: the predictor's token IDs equal the cached `input_ids`.
     HARD GATE for UTF-8, LF-only files; other files are reported separately.
  2. Agreement with the M8 validation dump (logits and predicted class). Reported only.
  3. CUDA (bf16) versus CPU (fp32) on a smaller subset. Reported only.
  4. Single-request latency (tokenize + forward pass) per device.

Run (needs the real checkpoint, the corpus on disk, and codebert-base in the local
Hugging Face cache; `predictor.expected_sha256` in configs/app.yaml must be set):

    python scripts/verify_serving.py

Writes reports/m9/serving_parity_per_file.csv and reports/m9/serving_verification.json.
Exits non-zero if the tokenization gate fails.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sdp.config import PROJECT_ROOT, load_config
from sdp.data.dataset import MANIFEST_9CLASS_PATH, SOURCES_DIR, TOKENIZED_9CLASS_DIR
from sdp.data.taxonomy import ID_TO_LEAF, LEAF_ORDER
from sdp.data.tokenization import _decode
from sdp.evaluation.predictions import LOGIT_COLUMNS, read_dump
from sdp.model.codebert import CodeBERTPredictor

VAL_DUMP_PATH = PROJECT_ROOT / "reports" / "m8" / "val_predictions.parquet"
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports" / "m9"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=100, help="max files per class")
    parser.add_argument("--cpu-per-class", type=int, default=20, help="files per class on CPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def sample_validation(manifest: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Up to `per_class` validation files per class, reproducible from `seed`."""
    needed = {"submission_id", "rel_path", "leaf_id", "split"}
    if needed - set(manifest.columns):
        raise SystemExit(f"manifest is missing columns: {needed - set(manifest.columns)}")
    val = manifest[manifest["split"] == "val"]
    parts = [
        group.sample(n=min(len(group), per_class), random_state=seed)
        for _, group in val.groupby("leaf_id")
    ]
    return pd.concat(parts).sort_values(["leaf_id", "submission_id"]).reset_index(drop=True)


def load_predictor(predictor_config: dict, device: str) -> CodeBERTPredictor:
    checkpoint = Path(predictor_config["checkpoint_path"])
    if not checkpoint.is_absolute():
        checkpoint = PROJECT_ROOT / checkpoint
    return CodeBERTPredictor.from_checkpoint(
        checkpoint,
        expected_sha256=str(predictor_config["expected_sha256"]),
        device=device,
        name=predictor_config.get("name", "codebert-9class-v1"),
    )


def load_sources(sample: pd.DataFrame) -> tuple[dict[str, str], dict[str, tuple[bool, bool]]]:
    """Decode each file exactly as the M3 cache build did; flag UTF-8 and CR characters."""
    texts: dict[str, str] = {}
    flags: dict[str, tuple[bool, bool]] = {}
    for row in sample.itertuples():
        raw = (SOURCES_DIR / row.rel_path).read_bytes()
        try:
            raw.decode("utf-8")
            is_utf8 = True
        except UnicodeDecodeError:
            is_utf8 = False
        texts[row.submission_id] = _decode(raw)
        flags[row.submission_id] = (is_utf8, b"\r" in raw)
    return texts, flags


def percentiles(values: pd.Series) -> dict[str, float]:
    return {
        "median": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def main() -> None:
    args = parse_args()
    predictor_config = load_config()["predictor"]

    manifest = pd.read_parquet(MANIFEST_9CLASS_PATH)
    sample = sample_validation(manifest, args.per_class, args.seed)
    ids = sample["submission_id"].tolist()
    print(
        f"Sample: {len(ids)} validation files (up to {args.per_class} per class, seed {args.seed})"
    )

    cache = pd.read_parquet(TOKENIZED_9CLASS_DIR / "val.parquet").set_index("submission_id")
    dump = read_dump(VAL_DUMP_PATH).set_index("submission_id")
    missing = [i for i in ids if i not in cache.index or i not in dump.index]
    if missing:
        raise SystemExit(
            f"{len(missing)} sampled files missing from the cache or dump: {missing[:5]}"
        )

    texts, flags = load_sources(sample)

    print("Loading predictor (device=auto)...")
    primary = load_predictor(predictor_config, "auto")
    primary_label = f"{primary.device_name} ({primary.precision})"
    print(f"  resolved: {primary_label}")

    # --- Checks 1, 2, 4 on the primary device -------------------------------
    rows = []
    primary_logits: dict[str, np.ndarray] = {}
    for sid, leaf_id in zip(ids, sample["leaf_id"], strict=True):
        text = texts[sid]
        token_ids, total = primary.encode(text)
        cached = np.asarray(cache.at[sid, "input_ids"]).tolist()
        start = time.perf_counter()
        raw = primary.logits(text)
        latency_ms = (time.perf_counter() - start) * 1000.0
        primary_logits[sid] = raw.logits
        dump_logits = dump.loc[sid, list(LOGIT_COLUMNS)].to_numpy(dtype=np.float32)
        rows.append(
            {
                "submission_id": sid,
                "leaf": ID_TO_LEAF[int(leaf_id)].value,
                "utf8": flags[sid][0],
                "has_cr": flags[sid][1],
                "token_match": token_ids == cached,
                "tokens_total": total,
                "pred": int(np.argmax(raw.logits)),
                "dump_pred": int(dump.at[sid, "y_pred"]),
                "max_abs_logit_diff": float(np.abs(raw.logits - dump_logits).max()),
                "latency_ms": latency_ms,
            }
        )
    per_file = pd.DataFrame(rows)
    per_file["pred_matches_dump"] = per_file["pred"] == per_file["dump_pred"]

    # --- Check 3: CPU (fp32) versus the primary path on a subset -------------
    cpu_summary: dict | str
    if primary.device_name == "cpu":
        cpu_summary = "primary path is already the CPU; no separate CPU pass"
    else:
        print("Loading CPU predictor for the device comparison...")
        cpu = load_predictor(predictor_config, "cpu")
        subset = sample.groupby("leaf_id").head(args.cpu_per_class)["submission_id"].tolist()
        cpu_rows = []
        for sid in subset:
            start = time.perf_counter()
            raw = cpu.logits(texts[sid])
            latency_ms = (time.perf_counter() - start) * 1000.0
            cpu_rows.append(
                {
                    "submission_id": sid,
                    "cpu_pred": int(np.argmax(raw.logits)),
                    "cpu_vs_primary_logit_diff": float(
                        np.abs(raw.logits - primary_logits[sid]).max()
                    ),
                    "cpu_latency_ms": latency_ms,
                }
            )
        cpu_df = pd.DataFrame(cpu_rows)
        per_file = per_file.merge(cpu_df, on="submission_id", how="left")
        both = per_file.dropna(subset=["cpu_pred"])
        cpu_summary = {
            "files": len(both),
            "argmax_agreement_with_primary": float((both["cpu_pred"] == both["pred"]).mean()),
            "cpu_agreement_with_dump": float((both["cpu_pred"] == both["dump_pred"]).mean()),
            "logit_diff_vs_primary": percentiles(both["cpu_vs_primary_logit_diff"]),
            "latency_ms": percentiles(both["cpu_latency_ms"]),
        }

    # --- Summary -------------------------------------------------------------
    clean_mask = per_file["utf8"] & ~per_file["has_cr"]
    clean = per_file[clean_mask]
    other = per_file[~clean_mask]
    token_ok = per_file["token_match"]
    summary = {
        "checkpoint_sha256_verified": str(predictor_config["expected_sha256"]).lower(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "primary_device": primary_label,
        "sample_size": len(per_file),
        "per_class": args.per_class,
        "seed": args.seed,
        "token_parity": {
            "clean_files": len(clean),
            "clean_matched": int(clean["token_match"].sum()),
            "other_files_utf8_lf_excluded": len(other),
            "other_matched": int(other["token_match"].sum()),
            "mismatched_submission_ids": per_file.loc[~token_ok, "submission_id"].tolist(),
        },
        "agreement_with_m8_dump": {
            "overall": float(per_file["pred_matches_dump"].mean()),
            "files_with_matching_tokens": float(per_file.loc[token_ok, "pred_matches_dump"].mean()),
            "max_abs_logit_diff": percentiles(per_file["max_abs_logit_diff"]),
        },
        "latency_ms_primary": percentiles(per_file["latency_ms"]),
        "cpu_vs_primary": cpu_summary,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_file.to_csv(args.out_dir / "serving_parity_per_file.csv", index=False)
    (args.out_dir / "serving_verification.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n=== Agreement with the M8 validation dump, by class ===")
    by_class = (
        per_file.groupby("leaf")["pred_matches_dump"]
        .agg(agreement="mean", files="size")
        .reindex([c.value for c in LEAF_ORDER])
    )
    print(by_class.to_string())
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))

    gate_ok = int(clean["token_match"].sum()) == len(clean)
    print(f"\n[{'PASS' if gate_ok else 'FAIL'}] token IDs identical for all UTF-8, LF-only files")
    raise SystemExit(0 if gate_ok else 1)


if __name__ == "__main__":
    main()
