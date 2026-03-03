from __future__ import annotations

import csv
import re
from pathlib import Path
from time import perf_counter

import numpy as np

import model

CSV_PATH = Path(__file__).with_name("known_exploited_vulnerabilities.csv")
MODEL_PATH = Path(__file__).with_name("exploit_model.npz")

FEATURE_DIM = 2048
EPOCHS = 32
LR = 0.85
L2 = 1e-6
TEST_RATIO = 0.2
SEED = 42
THRESHOLD = 0.5
BENCH_EPOCHS = 56

CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)


def normalize_cve(value: str) -> str:
    text = value.strip().upper()
    match = CVE_RE.search(text)
    return match.group(0).upper() if match else text


def pick(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        if key in row and row[key]:
            return row[key].strip()
    return ""


def load_kev_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV has no header row")
        rows: list[dict[str, str]] = []
        for raw in reader:
            normalized: dict[str, str] = {}
            for k, v in raw.items():
                key = (k or "").strip().lower()
                if not key:
                    continue
                normalized[key] = (v or "").strip()
            rows.append(normalized)
        return rows


def build_positive_samples(rows: list[dict[str, str]]):
    cve_to_text: dict[str, str] = {}
    cve_to_summary: dict[str, str] = {}

    for row in rows:
        cve = normalize_cve(
            pick(
                row,
                "cveid",
                "cve_id",
                "cve",
            )
        )
        if not cve or not cve.startswith("CVE-"):
            continue

        vendor = pick(row, "vendorproject", "vendor")
        product = pick(row, "product")
        vuln_name = pick(row, "vulnerabilityname", "name")
        short_desc = pick(row, "shortdescription", "description")
        notes = pick(row, "notes")

        text = " ".join(
            p
            for p in [cve, vendor, product, vuln_name, short_desc, notes]
            if p
        ).strip()
        if not text:
            continue

        cve_to_text[cve] = text
        cve_to_summary[cve] = " | ".join(p for p in [vendor, product, vuln_name, short_desc] if p)

    cves = sorted(cve_to_text.keys())
    texts = [cve_to_text[cve] for cve in cves]
    summaries = [cve_to_summary[cve] for cve in cves]
    return cves, texts, summaries


def make_fake_cve(rng: np.random.Generator, used: set[str]) -> str:
    while True:
        year = int(rng.integers(2010, 2031))
        number = int(rng.integers(1000, 9999999))
        fake = f"CVE-{year}-{number}"
        if fake not in used:
            return fake


def build_negative_samples(
    positive_texts: list[str],
    known_cves: list[str],
    seed: int,
) -> list[str]:
    rng = np.random.default_rng(seed)
    used = set(known_cves)
    negatives: list[str] = []

    for text in positive_texts:
        parts = [p for p in re.split(r"[^a-zA-Z0-9\-]+", text.lower()) if len(p) > 2]
        if not parts:
            parts = ["generic", "software", "issue"]
        rng.shuffle(parts)
        picked = parts[: min(10, len(parts))]
        fake_cve = make_fake_cve(rng, used)
        used.add(fake_cve)
        negative = (
            f"{fake_cve} {' '.join(picked)} no known exploitation "
            f"patched not listed in kev catalog"
        )
        negatives.append(negative)

    return negatives


def accuracy_from_probs(probs: np.ndarray, y_true: np.ndarray, threshold: float) -> float:
    preds = (probs >= threshold).astype(np.int32)
    return float((preds == y_true).mean())


def split_indices(n: int, test_ratio: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    split = int(n * (1.0 - test_ratio))
    return idx[:split], idx[split:]


def benchmark_multiplier(n_rows: int, dim: int, max_bytes: int = 220_000_000) -> int:
    row_bytes = dim * 8
    max_rows = max(1, max_bytes // row_bytes)
    target_rows = min(max_rows, max(n_rows * 4, n_rows))
    return max(1, target_rows // max(1, n_rows))


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing CSV file: {CSV_PATH}")

    rows = load_kev_rows(CSV_PATH)
    cves, positive_texts, summaries = build_positive_samples(rows)
    if len(cves) < 20:
        raise ValueError("Not enough valid CVE rows found in CSV")

    negative_texts = build_negative_samples(positive_texts, cves, seed=SEED)
    texts = positive_texts + negative_texts
    y = np.concatenate(
        [
            np.ones(len(positive_texts), dtype=np.int32),
            np.zeros(len(negative_texts), dtype=np.int32),
        ]
    )

    X = model.vectorize_texts(texts, dim=FEATURE_DIM, normalize=True)
    train_idx, test_idx = split_indices(len(texts), TEST_RATIO, seed=SEED)
    X_train = X[train_idx]
    y_train = y[train_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    t0 = perf_counter()
    w_cpu, b_cpu = model.train_cpu(X_train, y_train, epochs=EPOCHS, lr=LR, l2=L2)
    cpu_train_time = perf_counter() - t0
    cpu_probs = model.predict_proba_matrix(X_test, w_cpu, b_cpu)
    cpu_acc = accuracy_from_probs(cpu_probs, y_test, THRESHOLD)

    t0 = perf_counter()
    w_par, b_par = model.train_parallel(X_train, y_train, epochs=EPOCHS, lr=LR, l2=L2)
    par_train_time = perf_counter() - t0
    par_probs = model.predict_proba_matrix(X_test, w_par, b_par)
    par_acc = accuracy_from_probs(par_probs, y_test, THRESHOLD)

    multiplier = benchmark_multiplier(X_train.shape[0], FEATURE_DIM)
    X_bench = np.repeat(X_train, multiplier, axis=0)
    y_bench = np.repeat(y_train, multiplier, axis=0)

    t0 = perf_counter()
    model.train_cpu(X_bench, y_bench, epochs=BENCH_EPOCHS, lr=LR, l2=L2)
    cpu_bench = perf_counter() - t0

    t0 = perf_counter()
    model.train_parallel(X_bench, y_bench, epochs=BENCH_EPOCHS, lr=LR, l2=L2)
    par_bench = perf_counter() - t0
    speedup = cpu_bench / par_bench if par_bench > 0 else float("inf")

    np.savez_compressed(
        MODEL_PATH,
        weights=w_par,
        bias=np.array([b_par], dtype=np.float64),
        dim=np.array([FEATURE_DIM], dtype=np.int32),
        threshold=np.array([THRESHOLD], dtype=np.float64),
        cves=np.array(cves, dtype="U32"),
        summaries=np.array(summaries, dtype="U512"),
    )

    print(f"CSV rows loaded: {len(rows)}")
    print(f"Positive samples (KEV): {len(positive_texts)}")
    print(f"Negative samples (synthetic): {len(negative_texts)}")
    print(f"Feature dim: {FEATURE_DIM}")
    print()
    print("Phase 1 - CPU training")
    print(f"  train time: {cpu_train_time:.4f}s")
    print(f"  test accuracy: {cpu_acc:.4f}")
    print()
    print("Phase 2 - Parallel training")
    print(f"  train time: {par_train_time:.4f}s")
    print(f"  test accuracy: {par_acc:.4f}")
    print()
    print("Benchmark")
    print(f"  benchmark rows: {X_bench.shape[0]}")
    print(f"  CPU time: {cpu_bench:.4f}s")
    print(f"  Parallel time: {par_bench:.4f}s")
    print(f"  speedup: {speedup:.2f}x")
    print()
    print(f"Saved model: {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
