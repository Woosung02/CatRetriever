import argparse
import re
from pathlib import Path

import pandas as pd


def parse_hkl(hkl_value):
    """Parse '(2,1,0)', '2,1,0', or '2 1 0' into (h, k, l)."""
    if pd.isna(hkl_value):
        return None
    s = str(hkl_value).strip()
    if s in {"", "<unk>", "unk", "None", "nan", "NaN"}:
        return None
    nums = re.findall(r"-?\d+", s)
    if len(nums) != 3:
        return None
    return tuple(map(int, nums))


def pick_col(df, candidates, required=True, label="column"):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(
            f"Cannot find {label}. Tried {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def build_output(
    scores_subset,
    catgpt,
    sample_col,
    catgpt_sample_col,
    hkl_col,
    top_mpid_col,
    score_col,
    split_name,
):
    """Merge one score subset with CatGPT metadata and split valid/invalid HKL rows."""
    merged = scores_subset.merge(
        catgpt,
        left_on=sample_col,
        right_on=catgpt_sample_col,
        how="left",
        suffixes=("", "_catgpt"),
    )

    parsed = merged[hkl_col].apply(parse_hkl)
    merged["h"] = parsed.apply(lambda x: x[0] if x is not None else pd.NA)
    merged["k"] = parsed.apply(lambda x: x[1] if x is not None else pd.NA)
    merged["l"] = parsed.apply(lambda x: x[2] if x is not None else pd.NA)
    merged["threshold_group"] = split_name

    invalid = merged[merged[["h", "k", "l"]].isna().any(axis=1)].copy()
    valid = merged.dropna(subset=["h", "k", "l"]).copy()
    valid[["h", "k", "l"]] = valid[["h", "k", "l"]].astype(int)

    valid["mpid"] = valid[top_mpid_col]
    valid["score"] = valid[score_col]
    valid["source_sample_id"] = valid[sample_col]
    valid["catgpt_hkl"] = valid[hkl_col]

    preferred_cols = [
        "source_sample_id", "mpid", "score", "h", "k", "l", "catgpt_hkl",
        "threshold_group", "sample_system", "formula", "chemical_system", "bind_e",
        "mp_top2_id", "mp_top2_score", "mp_top3_id", "mp_top3_score",
    ]
    out_cols = [c for c in preferred_cols if c in valid.columns]
    out_cols += [c for c in valid.columns if c not in out_cols]

    return valid[out_cols], invalid


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create target/left Eads CSVs from MP retrieval scores and CatGPT slab metadata. "
            "Scores >= threshold go to targets; scores < threshold go to left."
        )
    )
    parser.add_argument("--score_csv", default="../Score/mp_only_scores.csv")
    parser.add_argument("--catgpt_csv", default="../Data/CatGPT_slab.csv")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--out_csv", default="targets_MP.csv")
    parser.add_argument("--left_csv", default="left_MP.csv")
    parser.add_argument("--invalid_csv", default="invalid_hkl_MP.csv")
    parser.add_argument("--invalid_score_csv", default="invalid_score_MP.csv")
    parser.add_argument(
        "--score_col",
        default=None,
        help="Default auto-detects mp_top1_score/top1_score/score.",
    )
    parser.add_argument(
        "--top_mpid_col",
        default=None,
        help="Default auto-detects mp_top1_id/top1_mpid/mpid.",
    )
    parser.add_argument(
        "--sample_col",
        default=None,
        help="Default auto-detects sample_id/slab_id/sample_name.",
    )
    parser.add_argument(
        "--catgpt_sample_col",
        default=None,
        help="Default auto-detects sample_name/sample_id/slab_id.",
    )
    args = parser.parse_args()

    scores = pd.read_csv(args.score_csv)
    catgpt = pd.read_csv(args.catgpt_csv)

    score_col = args.score_col or pick_col(
        scores,
        ["mp_top1_score", "top1_score", "score"],
        label="top-1 score column",
    )
    top_mpid_col = args.top_mpid_col or pick_col(
        scores,
        ["mp_top1_id", "top1_mpid", "top_mpid", "mpid", "mp_id"],
        label="top MP-ID column",
    )
    sample_col = args.sample_col or pick_col(
        scores,
        ["sample_id", "slab_id", "sample_name", "query_id"],
        label="sample ID column",
    )
    catgpt_sample_col = args.catgpt_sample_col or pick_col(
        catgpt,
        ["sample_name", "sample_id", "slab_id", "query_id"],
        label="CatGPT sample ID column",
    )
    hkl_col = pick_col(
        catgpt,
        ["hkl", "HKL", "miller_index", "miller"],
        label="HKL column",
    )

    score_values = pd.to_numeric(scores[score_col], errors="coerce")

    # Rows with missing/non-numeric scores cannot be classified by threshold.
    # Save them separately instead of stopping the whole run.
    invalid_score_mask = score_values.isna()
    invalid_scores = scores.loc[invalid_score_mask].copy()
    invalid_scores["invalid_score_reason"] = "missing_or_non_numeric_score"
    invalid_scores.to_csv(args.invalid_score_csv, index=False)

    valid_score_mask = ~invalid_score_mask
    scores_valid = scores.loc[valid_score_mask].copy()
    score_values_valid = score_values.loc[valid_score_mask]

    scores_high = scores_valid[score_values_valid >= args.threshold].copy()
    scores_left = scores_valid[score_values_valid < args.threshold].copy()

    targets, invalid_high = build_output(
        scores_high,
        catgpt,
        sample_col,
        catgpt_sample_col,
        hkl_col,
        top_mpid_col,
        score_col,
        split_name="target",
    )
    left, invalid_left = build_output(
        scores_left,
        catgpt,
        sample_col,
        catgpt_sample_col,
        hkl_col,
        top_mpid_col,
        score_col,
        split_name="left",
    )

    targets.to_csv(args.out_csv, index=False)
    left.to_csv(args.left_csv, index=False)

    invalid = pd.concat([invalid_high, invalid_left], ignore_index=True)
    invalid.to_csv(args.invalid_csv, index=False)

    print("Done.")
    print(f"score_csv rows                       : {len(scores)}")
    print(f"rows with valid numeric score         : {len(scores_valid)}")
    print(f"invalid/missing score rows            : {len(invalid_scores)}")
    print(f"rows with {score_col} >= {args.threshold}: {len(scores_high)}")
    print(f"rows with {score_col} <  {args.threshold}: {len(scores_left)}")
    print(f"valid target HKL rows                : {len(targets)}")
    print(f"valid left HKL rows                  : {len(left)}")
    print(f"invalid HKL rows                     : {len(invalid)}")
    print(f"saved target CSV                     : {Path(args.out_csv).resolve()}")
    print(f"saved left CSV                       : {Path(args.left_csv).resolve()}")
    print(f"saved invalid-HKL CSV                : {Path(args.invalid_csv).resolve()}")
    print(f"saved invalid-score CSV              : {Path(args.invalid_score_csv).resolve()}")


if __name__ == "__main__":
    main()
