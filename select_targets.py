"""Select adsorption targets and chemical systems for MatterGen expansion."""

import argparse
import math
from pathlib import Path

from catretriever.metadata import metadata_by_sample, parse_hkl, read_csv, sample_id, write_csv

TARGET_FIELDS = ["source", "bulk_id", "sample_id", "query_idx", "chemical_system", "score", "h", "k", "l"]
LOW_FIELDS = ["sample_id", "query_idx", "sample_system", "mp_top1_id", "mp_top1_score"]
DEFAULT_THRESHOLD = 0.84


def score_or_none(value):
    if value is None or str(value).strip().lower() in {"", "nan", "none"}:
        return None
    score = float(value)
    if not math.isfinite(score):
        return None
    if not -1.00001 <= score <= 1.00001:
        raise ValueError(f"Expected cosine score in [-1, 1], got {score}")
    return score


def select(scores, metadata, threshold):
    accepted = {"mp": [], "mattergen": []}
    low, invalid = [], []
    seen = set()
    for row in scores:
        sid = sample_id(row["sample_id"])
        query_index = int(row.get("query_idx") or 0)
        key = (sid, query_index)
        if key in seen:
            raise ValueError(f"Duplicate query in scores: {key}")
        seen.add(key)
        if sid not in metadata:
            raise ValueError(f"Missing metadata for {sid}")
        meta = metadata[sid]
        mp_score = score_or_none(row.get("mp_top1_score"))
        if mp_score is None or mp_score < threshold:
            low.append(dict(sample_id=row["sample_id"], query_idx=query_index,
                            sample_system=meta["chemical_system"],
                            mp_top1_id=row.get("mp_top1_id", ""),
                            mp_top1_score=mp_score if mp_score is not None else ""))
        try:
            h, k, l = parse_hkl(meta.get("hkl", ""))
        except ValueError:
            invalid.append(dict(sample_id=row["sample_id"], query_idx=query_index, hkl=meta.get("hkl", "")))
            # These targets can still be evaluated with default5 or custom facets.
            h = k = l = ""
        for source in accepted:
            score = score_or_none(row.get(f"{source}_top1_score"))
            if score is None or score < threshold:
                continue
            identifier = row.get(f"{source}_top1_id", "").strip()
            if not identifier:
                raise ValueError(f"{sid}: {source} has a score but no bulk ID")
            accepted[source].append(dict(
                source=source, bulk_id=identifier, sample_id=row["sample_id"],
                query_idx=query_index, chemical_system=meta["chemical_system"],
                score=score, h=h, k=k, l=l,
            ))
    return accepted, low, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--slab_metadata", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="Retrieval-score cutoff for target lists (default: 0.84, as used in the study)")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/targets"))
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or not -1 <= args.threshold <= 1:
        parser.error("--threshold must be in [-1, 1]")
    accepted, low, invalid = select(
        read_csv(args.scores, ("sample_id", "mp_top1_score")),
        metadata_by_sample(args.slab_metadata), args.threshold,
    )
    for source, rows in accepted.items():
        write_csv(args.out_dir / f"{source}_targets.csv", rows, TARGET_FIELDS)
    write_csv(args.out_dir / "low_score.csv", low, LOW_FIELDS)
    write_csv(args.out_dir / "invalid_hkl.csv", invalid, ["sample_id", "query_idx", "hkl"])
    systems = sorted({row["sample_system"] for row in low})
    (args.out_dir / "low_score_systems.txt").write_text("".join(s + "\n" for s in systems))
    print(f"MP: {len(accepted['mp'])}; MatterGen: {len(accepted['mattergen'])}; "
          f"low/no MP score: {len(low)}; invalid HKL: {len(invalid)}")


if __name__ == "__main__":
    main()
