from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from retrieval_utils import (
    build_system_to_indices,
    load_map_from_csv,
    load_mp_bulk_db,
    load_projectors_from_ckpt,
    load_sample_db,
    load_sample_meta,
    project_bulk_matrix,
    project_query_embedding,
    read_target_sample_ids_from_csv,
    resolve_device,
    score_topk,
)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description="Score query slabs against MP DB only, restricted by chemical system.")

    # Query samples
    ap.add_argument("--sample_npz_dir", type=str, required=True)
    ap.add_argument("--sample_system_csv", type=str, required=True)
    ap.add_argument("--sample_id_col", type=str, default="sample_name")
    ap.add_argument("--sample_system_col", type=str, default="chemical_system")
    ap.add_argument("--sample_emb_key", type=str, default="slab_emb")
    ap.add_argument("--target_sample_ids", type=str, nargs="*", default=None,
                    help="Optional: evaluate only these samples. Accepts sample_010 or slab_00010.")
    ap.add_argument("--target_csv", type=str, default=None,
                    help="Optional CSV containing target sample IDs, e.g. low_score_targets.csv.")
    ap.add_argument("--target_csv_sample_id_col", type=str, default="sample_id")
    ap.add_argument("--target_query_idx", type=int, default=-1,
                    help="Optional: evaluate only one query_idx inside each sample npz. Default: all.")

    # MP candidate DB
    ap.add_argument("--bulk_npz_dir", type=str, required=True)
    ap.add_argument("--bulk_system_csv", type=str, required=True)
    ap.add_argument("--bulk_id_col", type=str, default="mpid")
    ap.add_argument("--bulk_system_col", type=str, default="chemical_system")
    ap.add_argument("--bulk_emb_key", type=str, default="bulk_emb")

    # Model / output
    ap.add_argument("--ckpt_path", type=str, required=True)
    ap.add_argument("--out_csv", type=str, default="mp_only_scores.csv")
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    args = ap.parse_args()
    device = resolve_device(args.device)
    print(f"[INFO] device: {device}")

    target_ids = list(args.target_sample_ids or [])
    csv_target_ids = read_target_sample_ids_from_csv(args.target_csv, args.target_csv_sample_id_col)
    if csv_target_ids:
        target_ids.extend(csv_target_ids)
    if not target_ids:
        target_ids = None

    allowed_npz_ids, npz_to_csv_name, npz_to_system = load_sample_meta(
        args.sample_system_csv,
        sample_id_col=args.sample_id_col,
        sample_system_col=args.sample_system_col,
    )

    sample_rows, loaded_sample_ids = load_sample_db(
        args.sample_npz_dir,
        sample_emb_key=args.sample_emb_key,
        allowed_sample_ids=allowed_npz_ids,
        target_sample_ids=target_ids,
        target_query_idx=args.target_query_idx,
    )

    missing_sample_ids = sorted(allowed_npz_ids - loaded_sample_ids)
    print(f"[INFO] sample ids listed in csv    : {len(allowed_npz_ids)}")
    print(f"[INFO] sample ids loaded from npz : {len(loaded_sample_ids)}")
    print(f"[INFO] total query rows loaded    : {len(sample_rows)}")
    if missing_sample_ids:
        print(f"[WARN] sample ids in csv but not found in npz dir: {len(missing_sample_ids)}")
        for s in missing_sample_ids[:20]:
            print("   ", s)
        if len(missing_sample_ids) > 20:
            print("   ...")

    if len(sample_rows) == 0:
        raise RuntimeError("No sample queries loaded. Check target_sample_ids, query_idx, and file names.")

    mp_ids, mp_mat_np = load_mp_bulk_db(args.bulk_npz_dir, bulk_emb_key=args.bulk_emb_key)
    mpid_to_system = load_map_from_csv(args.bulk_system_csv, args.bulk_id_col, args.bulk_system_col)
    mp_system_to_idx = build_system_to_indices(mp_ids, mpid_to_system)
    print(f"[INFO] MP bulk candidates loaded: {len(mp_ids)}")

    query_proj, bulk_proj = load_projectors_from_ckpt(args.ckpt_path, device=device)
    mp_z_all = project_bulk_matrix(mp_mat_np, bulk_proj, device=device)

    out_rows = []
    for row in sample_rows:
        npz_sample_id = row["sample_id"]
        csv_sample_name = npz_to_csv_name.get(npz_sample_id, npz_sample_id)
        sample_system = npz_to_system.get(npz_sample_id, "UNKNOWN")
        query_idx = int(row["query_idx"])

        candidate_idx = mp_system_to_idx.get(sample_system, [])
        z_q = project_query_embedding(row["emb"], query_proj, device=device)
        mp_top = score_topk(z_q, mp_z_all, candidate_idx, mp_ids, k=args.topk, device=device)

        out = {
            "sample_id": csv_sample_name,
            # "npz_sample_id": npz_sample_id,
            # "query_idx": query_idx,
            "sample_system": sample_system,
            "n_mp_candidates": len(candidate_idx),
        }
        for r in range(1, args.topk + 1):
            if r <= len(mp_top):
                out[f"mp_top{r}_id"] = mp_top[r - 1][0]
                out[f"mp_top{r}_score"] = mp_top[r - 1][1]
            else:
                out[f"mp_top{r}_id"] = ""
                out[f"mp_top{r}_score"] = ""
        out_rows.append(out)

    fieldnames = ["sample_id", "sample_system", "n_mp_candidates"]
    for r in range(1, args.topk + 1):
        fieldnames += [f"mp_top{r}_id", f"mp_top{r}_score"]

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"[DONE] saved: {out_csv.resolve()}")
    print(f"[DONE] n_query_rows: {len(out_rows)}")
    print(f"[DONE] unique sample ids evaluated: {len({r['sample_id'] for r in out_rows})}")


if __name__ == "__main__":
    main()
