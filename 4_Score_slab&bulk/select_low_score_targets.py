from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description="Select low-score MP retrieval targets for MatterGen follow-up.")
    ap.add_argument("--mp_score_csv", type=str, required=True)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--score_col", type=str, default="mp_top1_score")
    ap.add_argument("--sample_id_col", type=str, default="sample_id")
    ap.add_argument("--system_col", type=str, default="sample_system")
    ap.add_argument("--out_csv", type=str, default="low_score_targets.csv")
    ap.add_argument("--out_sample_txt", type=str, default="low_score_sample_ids.txt")
    ap.add_argument("--out_system_txt", type=str, default="low_score_systems.txt")
    args = ap.parse_args()

    df = pd.read_csv(args.mp_score_csv)
    for col in [args.score_col, args.sample_id_col, args.system_col]:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in {args.mp_score_csv}. Available: {list(df.columns)}")

    df[args.score_col] = pd.to_numeric(df[args.score_col], errors="coerce")
    low = df[df[args.score_col] < args.threshold].copy()
    low = low.sort_values(args.score_col, ascending=True)

    # Keep useful columns while preserving any existing top-k columns.
    front_cols = [args.sample_id_col, args.system_col, args.score_col]
    optional_cols = [c for c in ["npz_sample_id", "query_idx", "mp_top1_id", "n_mp_candidates"] if c in low.columns]
    other_cols = [c for c in low.columns if c not in front_cols + optional_cols]
    low = low[front_cols + optional_cols + other_cols]

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    low.to_csv(out_csv, index=False)

    sample_ids = low[args.sample_id_col].dropna().astype(str).drop_duplicates().tolist()
    systems = low[args.system_col].dropna().astype(str).drop_duplicates().sort_values().tolist()

    out_sample_txt = Path(args.out_sample_txt)
    out_sample_txt.parent.mkdir(parents=True, exist_ok=True)
    out_sample_txt.write_text("\n".join(sample_ids) + ("\n" if sample_ids else ""), encoding="utf-8")

    out_system_txt = Path(args.out_system_txt)
    out_system_txt.parent.mkdir(parents=True, exist_ok=True)
    out_system_txt.write_text("\n".join(systems) + ("\n" if systems else ""), encoding="utf-8")

    print(f"[DONE] saved low-score CSV     : {out_csv.resolve()}")
    print(f"[DONE] saved target sample IDs : {out_sample_txt.resolve()}")
    print(f"[DONE] saved target systems    : {out_system_txt.resolve()}")
    print(f"[DONE] threshold: {args.score_col} < {args.threshold}")
    print(f"[DONE] n_low_query_rows: {len(low)}")
    print(f"[DONE] n_unique_samples: {len(sample_ids)}")
    print(f"[DONE] n_unique_systems: {len(systems)}")


if __name__ == "__main__":
    main()
