"""Rank MP and optional MatterGen bulks within each query's chemical system."""

import argparse
from pathlib import Path

from catretriever.metadata import (
    chemical_system, metadata_by_sample, read_csv, sample_id, write_csv,
)


def read_embedding(path, key, single=False):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        array = np.asarray(data[key], dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    if (array.ndim != 2 or array.shape[1] != 128 or not len(array)
            or not np.isfinite(array).all() or (single and len(array) != 1)):
        raise ValueError(f"{path}: invalid {key} shape or values: {array.shape}")
    return array


def load_candidates(args, systems):
    if not args.bulk_npz_dir.is_dir():
        raise FileNotFoundError(args.bulk_npz_dir)
    candidates = []
    seen = set()
    for row in read_csv(args.bulk_metadata, ("mpid", "chemical_system")):
        system = chemical_system(row["chemical_system"])
        if system not in systems:
            continue
        identifier = row["mpid"].strip()
        if not identifier or identifier in seen:
            raise ValueError(f"Duplicate or empty MP ID: {identifier!r}")
        seen.add(identifier)
        path = args.bulk_npz_dir / f"{identifier}.npz"
        candidates.append(("mp", system, identifier, read_embedding(path, "bulk_emb", single=True)[0]))
    if args.mattergen_npz_dir is not None:
        if not args.mattergen_npz_dir.is_dir():
            raise FileNotFoundError(args.mattergen_npz_dir)
        for path in sorted(args.mattergen_npz_dir.glob("*/*.npz")):
            system = chemical_system(path.parent.name)
            if system not in systems:
                continue
            from catretriever.metadata import parse_mattergen_id
            identifier = f"MG|{system}|{path.stem}"
            parse_mattergen_id(identifier)
            candidates.append(("mattergen", system, identifier,
                               read_embedding(path, "bulk_emb", single=True)[0]))
    return candidates


def output_fields(top_k):
    fields = ["sample_id", "query_idx", "sample_system", "n_mp_candidates", "n_mattergen_candidates"]
    for source in ["mp", "mattergen"]:
        for rank in range(1, top_k + 1):
            fields += [f"{source}_top{rank}_id", f"{source}_top{rank}_score"]
    return fields + ["best_source", "best_id", "best_score"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slab_npz_dir", type=Path, required=True)
    parser.add_argument("--slab_metadata", type=Path, required=True)
    parser.add_argument("--bulk_npz_dir", type=Path, required=True)
    parser.add_argument("--bulk_metadata", type=Path, default=Path("data/MP_bulk.csv"))
    parser.add_argument("--mattergen_npz_dir", type=Path)
    parser.add_argument("--target_csv", type=Path, help="Optional low_score.csv; empty CSV selects no queries")
    parser.add_argument("--checkpoint", type=Path, default=Path("CatRetriever.pt"))
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--out_csv", type=Path, default=Path("outputs/retrieval.csv"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top_k must be positive")

    metadata = metadata_by_sample(args.slab_metadata)
    targets = None
    if args.target_csv is not None:
        targets = {(sample_id(row["sample_id"]), int(row.get("query_idx") or 0))
                   for row in read_csv(args.target_csv, ("sample_id",))}
        unknown = {sid for sid, _ in targets} - metadata.keys()
        if unknown:
            raise ValueError(f"Target samples absent from metadata: {sorted(unknown)}")
        if not targets:
            write_csv(args.out_csv, [], output_fields(args.top_k))
            print(f"No selected queries. Saved empty result: {args.out_csv}")
            return

    import numpy as np
    import torch
    from catretriever.models import load_projectors

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    queries = []
    for sid, row in metadata.items():
        if targets is not None and not any(key[0] == sid for key in targets):
            continue
        vectors = read_embedding(args.slab_npz_dir / f"{sid}.npz", "slab_emb")
        for index, vector in enumerate(vectors):
            if targets is None or (sid, index) in targets:
                queries.append((sid, index, row["chemical_system"], vector))
    if targets is not None and targets != {(q[0], q[1]) for q in queries}:
        raise ValueError("A selected query_idx is absent from its slab embedding file")
    if not queries:
        parser.error("No query embeddings selected")
    candidates = load_candidates(args, {q[2] for q in queries})
    query_model, bulk_model = load_projectors(args.checkpoint, device)
    groups = {}
    for index, (source, system, _, _) in enumerate(candidates):
        groups.setdefault((source, system), []).append(index)

    results = []
    with torch.inference_mode():
        bulk_z = bulk_model(torch.from_numpy(np.stack([c[3] for c in candidates])).to(device)) if candidates else None
        for sid, index, system, vector in queries:
            query_z = query_model(torch.from_numpy(vector[None, :]).to(device))
            result = dict.fromkeys(output_fields(args.top_k), "")
            result.update(sample_id=metadata[sid]["sample_name"], query_idx=index, sample_system=system)
            best = None
            for source in ["mp", "mattergen"]:
                indices = groups.get((source, system), [])
                result[f"n_{source}_candidates"] = len(indices)
                if not indices:
                    continue
                scores = (query_z @ bulk_z[indices].T)[0].cpu().numpy()
                # Stable sorting makes ties reproducible; MP wins a cross-source tie.
                order = np.argsort(-scores, kind="stable")[:args.top_k]
                for rank, local_index in enumerate(order, 1):
                    identifier = candidates[indices[local_index]][2]
                    score = float(scores[local_index])
                    result[f"{source}_top{rank}_id"] = identifier
                    result[f"{source}_top{rank}_score"] = score
                    if best is None or score > best[0]:
                        best = (score, source, identifier)
            if best is not None:
                result.update(best_score=best[0], best_source=best[1], best_id=best[2])
            results.append(result)
    write_csv(args.out_csv, results, output_fields(args.top_k))
    print(f"Saved {len(results)} queries to {args.out_csv}")


if __name__ == "__main__":
    main()
