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
        raise ValueError(f"Cannot find {label}. Tried {candidates}. Available columns: {list(df.columns)}")
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Create an Eads target CSV from MatterGen retrieval scores and CatGPT slab metadata."
    )
    parser.add_argument("--score_csv", default="../Score_slab&bulk/mp_vs_mattergen_scores.csv")
    parser.add_argument("--catgpt_csv", default="../Data/CatGPT_slab.csv")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--out_csv", default="targets_MatterGen.csv")
    parser.add_argument("--invalid_csv", default="invalid_hkl_MatterGen.csv")
    parser.add_argument("--mattergen_score_col", default=None, help="Default auto-detects mattergen_top1_score.")
    parser.add_argument("--mattergen_id_col", default=None, help="Default auto-detects mattergen_top1_id.")
    parser.add_argument("--sample_col", default=None, help="Default auto-detects sample_id.")
    parser.add_argument("--catgpt_sample_col", default=None, help="Default auto-detects sample_name/sample_id.")
    args = parser.parse_args()

    scores = pd.read_csv(args.score_csv)
    catgpt = pd.read_csv(args.catgpt_csv)

    mattergen_score_col = args.mattergen_score_col or pick_col(scores, ["mattergen_top1_score"], label="top-1 score column")
    mattergen_id_col = args.mattergen_id_col or pick_col(scores, ["mattergen_top1_id"], label="top MatterGen-ID column")
    sample_col = args.sample_col or pick_col(scores, ["sample_id"], label="sample ID column")
    catgpt_sample_col = args.catgpt_sample_col or pick_col(catgpt, ["sample_name", "sample_id"], label="CatGPT sample ID column")
    hkl_col = pick_col(catgpt, ["hkl", "HKL", "miller_index", "miller"], label="HKL column")

    scores_high = scores[scores[mattergen_score_col].astype(float) >= args.threshold].copy()

    merged = scores_high.merge(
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

    invalid = merged[merged[["h", "k", "l"]].isna().any(axis=1)].copy()
    valid = merged.dropna(subset=["h", "k", "l"]).copy()
    valid[["h", "k", "l"]] = valid[["h", "k", "l"]].astype(int)
    valid["mattergen_top1_id"] = 0.rvalid[mattergen_id_col]
    valid["mattergen_top1_score"] = valid[mattergen_score_col]
    valid["source_sample_id"] = valid[sample_col]
    valid["catgpt_hkl"] = valid[hkl_col]

    preferred_cols = [
        "source_sample_id", "mattergen_top1_id", "mattergen_top1_score", "h", "k", "l", 
        "catgpt_hkl",
    ]
    out_cols = [c for c in preferred_cols if c in valid.columns]

    # Add any remaining original columns after the clean front columns, without duplicates.
    out_cols += [c for c in valid.columns if c not in out_cols]
    valid[out_cols].to_csv(args.out_csv, index=False)
    invalid.to_csv(args.invalid_csv, index=False)

    print("Done.")
    print(f"score_csv rows                 : {len(scores)}")
    print(f"rows with {mattergen_score_col} >= {args.threshold}: {len(scores_high)}")
    print(f"valid HKL rows                 : {len(valid)}")
    print(f"invalid HKL rows               : {len(invalid)}")
    print(f"saved target CSV               : {Path(args.out_csv).resolve()}")
    print(f"saved invalid-HKL CSV          : {Path(args.invalid_csv).resolve()}")



if __name__ == "__main__":
    main()
