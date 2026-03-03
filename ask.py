from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

import model

MODEL_PATH = Path(__file__).with_name("exploit_model.npz")
CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)


def normalize_cve(text: str) -> str:
    match = CVE_RE.search(text.strip().upper())
    return match.group(0).upper() if match else ""


def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Train first with `python train.py`."
        )

    data = np.load(path, allow_pickle=False)
    weights = data["weights"].astype(np.float64, copy=False)
    bias = float(data["bias"][0])
    dim = int(data["dim"][0])
    threshold = float(data["threshold"][0])
    cves = data["cves"]
    summaries = data["summaries"] if "summaries" in data else np.array([], dtype="U1")
    known = {str(cve).upper() for cve in cves.tolist()}
    summary_map = {}
    if summaries.size == cves.size:
        for cve, summary in zip(cves.tolist(), summaries.tolist()):
            summary_map[str(cve).upper()] = str(summary)
    return weights, bias, dim, threshold, known, summary_map


def infer(query: str):
    weights, bias, dim, threshold, known, summary_map = load_model(MODEL_PATH)
    query = query.strip()
    if not query:
        raise ValueError("Query is empty")

    cve = normalize_cve(query)
    if cve and cve in known:
        summary = summary_map.get(cve, "")
        print("Result: EXPLOITED (exact KEV match)")
        print("Confidence: 1.0000")
        print(f"CVE: {cve}")
        if summary:
            print(f"Details: {summary}")
        return

    prob = float(model.predict_texts([query], weights, bias, dim=dim)[0])
    label = "EXPLOITED" if prob >= threshold else "NOT_EXPLOITED"
    print(f"Result: {label}")
    print(f"Confidence: {prob:.4f}")
    print(f"Threshold: {threshold:.2f}")

    if cve and cve not in known:
        print(f"CVE lookup: {cve} is not present in current KEV CSV/model")


def main():
    parser = argparse.ArgumentParser(
        description="Ask whether a vulnerability/query is likely exploited."
    )
    parser.add_argument("query", nargs="+", help='Example: "CVE-2023-34362"')
    args = parser.parse_args()
    infer(" ".join(args.query))


if __name__ == "__main__":
    main()
