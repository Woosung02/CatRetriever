"""Shared utilities for MP-only and MP-vs-MatterGen retrieval scoring."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models import Projector


# ============================================================
# Device / paths / ID helpers
# ============================================================


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable. Falling back to CPU.")
        return "cpu"
    return device


def find_npz_files_by_stem(npz_dir: str, recursive: bool = False) -> Dict[str, Path]:
    root = Path(npz_dir)
    assert root.exists(), f"Directory not found: {root}"
    pattern = "**/*.npz" if recursive else "*.npz"
    return {str(p.relative_to(root).with_suffix("")): p for p in sorted(root.glob(pattern))}


def sample_name_to_npz_stem(sample_name: str) -> str:
    """Convert CSV sample name to NPZ stem.

    Example:
      sample_010  -> slab_00010
      sample_1039 -> slab_01039
    If the input is already slab_00010, it is returned unchanged.
    """
    s = str(sample_name).strip()
    m = re.fullmatch(r"sample_(\d+)", s)
    if not m:
        return s
    idx = int(m.group(1))
    return f"slab_{idx:05d}"


def normalize_sample_id(s: str) -> str:
    """Accept either sample_010 or slab_00010."""
    return sample_name_to_npz_stem(str(s).strip())


def read_target_sample_ids_from_csv(csv_path: Optional[str], sample_id_col: str = "sample_id") -> Optional[List[str]]:
    if not csv_path:
        return None
    ids: List[str] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if sample_id_col not in reader.fieldnames:
            raise KeyError(f"{csv_path} must contain column '{sample_id_col}'. Available: {reader.fieldnames}")
        for row in reader:
            sid = str(row[sample_id_col]).strip()
            if sid:
                ids.append(sid)
    return ids


# ============================================================
# CSV metadata loaders
# ============================================================


def load_sample_meta(
    csv_path: str,
    sample_id_col: str = "sample_name",
    sample_system_col: str = "chemical_system",
) -> Tuple[set, Dict[str, str], Dict[str, str]]:
    """Load sample metadata.

    Returns:
      allowed_npz_ids: set of slab_##### IDs to evaluate
      npz_to_csv_name: mapping slab_##### -> original CSV sample name
      npz_to_system: mapping slab_##### -> chemical system
    """
    allowed_npz_ids = set()
    npz_to_csv_name: Dict[str, str] = {}
    npz_to_system: Dict[str, str] = {}

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if sample_id_col not in reader.fieldnames or sample_system_col not in reader.fieldnames:
            raise KeyError(
                f"CSV {csv_path} must contain columns '{sample_id_col}' and '{sample_system_col}'. "
                f"Available columns: {reader.fieldnames}"
            )

        for row in reader:
            csv_name = str(row[sample_id_col]).strip()
            system = str(row[sample_system_col]).strip()
            if not csv_name:
                continue
            npz_id = sample_name_to_npz_stem(csv_name)
            allowed_npz_ids.add(npz_id)
            npz_to_csv_name[npz_id] = csv_name
            npz_to_system[npz_id] = system

    return allowed_npz_ids, npz_to_csv_name, npz_to_system


def load_map_from_csv(csv_path: str, key_col: str, value_col: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if key_col not in reader.fieldnames or value_col not in reader.fieldnames:
            raise KeyError(
                f"CSV {csv_path} must contain columns '{key_col}' and '{value_col}'. "
                f"Available columns: {reader.fieldnames}"
            )
        for row in reader:
            k = str(row[key_col]).strip()
            v = str(row[value_col]).strip()
            if k:
                out[k] = v
    return out


def build_system_to_indices(ids: Sequence[str], id_to_system: Dict[str, str]) -> Dict[str, List[int]]:
    system_to_idx: Dict[str, List[int]] = {}
    for i, sid in enumerate(ids):
        system = id_to_system.get(sid, "UNKNOWN")
        system_to_idx.setdefault(system, []).append(i)
    return system_to_idx


# ============================================================
# Embedding DB loaders
# ============================================================


def load_sample_db(
    sample_npz_dir: str,
    sample_emb_key: str = "slab_emb",
    allowed_sample_ids: Optional[set] = None,
    target_sample_ids: Optional[Sequence[str]] = None,
    target_query_idx: int = -1,
) -> Tuple[List[dict], set]:
    """Load query sample embeddings.

    Each row has:
      sample_id: slab_#####
      query_idx: embedding row index inside that sample npz
      emb: 1D float32 vector
    """
    sample_files = find_npz_files_by_stem(sample_npz_dir, recursive=False)
    rows: List[dict] = []
    loaded_sample_ids = set()

    target_set = None
    if target_sample_ids:
        target_set = {normalize_sample_id(x) for x in target_sample_ids}

    for sample_id, p in sample_files.items():
        if allowed_sample_ids is not None and sample_id not in allowed_sample_ids:
            continue
        if target_set is not None and sample_id not in target_set:
            continue

        arr = np.load(p, allow_pickle=True)
        if sample_emb_key not in arr:
            continue

        emb = np.asarray(arr[sample_emb_key]).astype(np.float32)
        if emb.ndim == 1:
            emb = emb[None, :]
        if emb.ndim != 2 or emb.shape[0] == 0:
            continue

        loaded_sample_ids.add(sample_id)
        for i in range(emb.shape[0]):
            if target_query_idx >= 0 and i != target_query_idx:
                continue
            rows.append({"sample_id": sample_id, "query_idx": i, "emb": emb[i]})

    return rows, loaded_sample_ids


def load_mp_bulk_db(bulk_npz_dir: str, bulk_emb_key: str = "bulk_emb") -> Tuple[List[str], np.ndarray]:
    """Load one-bulk-per-npz MP-style bulk embedding DB."""
    bulk_files = find_npz_files_by_stem(bulk_npz_dir, recursive=False)
    all_ids: List[str] = []
    bulk_vecs: List[np.ndarray] = []

    for rel_stem, p in bulk_files.items():
        arr = np.load(p, allow_pickle=True)
        if bulk_emb_key not in arr:
            continue
        bulk_emb = np.asarray(arr[bulk_emb_key])
        if bulk_emb.ndim == 2 and bulk_emb.shape[0] == 1:
            bulk_emb = bulk_emb[0]
        if bulk_emb.ndim != 1:
            continue
        all_ids.append(Path(rel_stem).name)
        bulk_vecs.append(bulk_emb.astype(np.float32))

    assert len(all_ids) > 0, f"No valid MP bulk embeddings found under {bulk_npz_dir}"
    return all_ids, np.stack(bulk_vecs, axis=0).astype(np.float32)


def _as_1d_object_list(x, n: int, default_prefix: str) -> List[str]:
    if x is None:
        return [f"{default_prefix}_{i:05d}" for i in range(n)]

    arr = np.asarray(x, dtype=object)
    if arr.ndim == 0:
        val = str(arr.item())
        return [val if n == 1 else f"{val}_{i:05d}" for i in range(n)]
    arr = arr.reshape(-1)

    if len(arr) == n:
        return [str(v) for v in arr]
    if len(arr) == 1:
        val = str(arr[0])
        return [val if n == 1 else f"{val}_{i:05d}" for i in range(n)]

    return [f"{default_prefix}_{i:05d}" for i in range(n)]


def _pick_first_existing_key(npz, keys: Sequence[str]):
    for k in keys:
        if k in npz:
            return npz[k]
    return None


def infer_system_from_path(npz_root: Path, p: Path) -> str:
    """Infer system from root/system/file.npz or root name if no subdirectory exists."""
    rel_parts = p.relative_to(npz_root).parts
    if len(rel_parts) >= 2:
        return rel_parts[0]
    return npz_root.name


def load_mattergen_bulk_db(
    mattergen_npz_dir: str,
    forced_system: Optional[str] = None,
) -> Tuple[List[str], np.ndarray, Dict[str, str]]:
    """Flexible MatterGen embedding loader.

    Supported formats:
      - one npz per structure: bulk_emb shape (128,) or (1,128)
      - one npz containing many structures: bulk_emb shape (N,128)
      - accepted embedding keys: bulk_emb, emb, embedding
      - optional ID keys: bulk_id/bulk_ids, sample_name/sample_names, structure_id/structure_ids,
                          mpid/mpids, formula/formulas, name/names
      - optional system keys: chemical_system/chemical_systems, system/systems
    """
    root = Path(mattergen_npz_dir)
    assert root.exists(), f"Directory not found: {root}"

    files = sorted(root.glob("**/*.npz"))
    all_ids: List[str] = []
    all_systems: List[str] = []
    vecs: List[np.ndarray] = []

    for p in files:
        arr = np.load(p, allow_pickle=True)

        emb_arr = _pick_first_existing_key(arr, ["bulk_emb", "emb", "embedding"])
        if emb_arr is None:
            continue
        emb = np.asarray(emb_arr).astype(np.float32)
        if emb.ndim == 1:
            emb = emb[None, :]
        if emb.ndim != 2:
            continue
        if emb.shape[1] != 128:
            continue

        n = emb.shape[0]
        default_prefix = str(p.relative_to(root).with_suffix("")).replace("/", "|")

        id_arr = _pick_first_existing_key(
            arr,
            [
                "bulk_id", "bulk_ids",
                "sample_name", "sample_names",
                "structure_id", "structure_ids",
                "mpid", "mpids",
                "formula", "formulas",
                "name", "names",
            ],
        )
        ids = _as_1d_object_list(id_arr, n, default_prefix=default_prefix)

        sys_arr = _pick_first_existing_key(arr, ["chemical_system", "chemical_systems", "system", "systems"])
        if forced_system is not None:
            systems = [forced_system] * n
        elif sys_arr is not None:
            systems = _as_1d_object_list(sys_arr, n, default_prefix=infer_system_from_path(root, p))
        else:
            systems = [infer_system_from_path(root, p)] * n

        for i in range(n):
            full_id = f"MG|{systems[i]}|{default_prefix}|{ids[i]}"
            all_ids.append(full_id)
            all_systems.append(str(systems[i]))
            vecs.append(emb[i])

    assert len(all_ids) > 0, f"No valid MatterGen bulk embeddings found under {root}"
    mat = np.stack(vecs, axis=0).astype(np.float32)
    id_to_system = {sid: sys for sid, sys in zip(all_ids, all_systems)}
    return all_ids, mat, id_to_system


# ============================================================
# Model / scoring
# ============================================================


def load_projectors_from_ckpt(ckpt_path: str, device: str = "cuda") -> Tuple[Projector, Projector]:
    ckpt = torch.load(ckpt_path, map_location=device)

    query_proj = Projector().to(device)
    bulk_proj = Projector().to(device)

    if "query_state" not in ckpt or "bulk_state" not in ckpt:
        raise KeyError(f"Checkpoint must contain 'query_state' and 'bulk_state'. Keys: {list(ckpt.keys())}")

    query_proj.load_state_dict(ckpt["query_state"])
    bulk_proj.load_state_dict(ckpt["bulk_state"])
    query_proj.eval()
    bulk_proj.eval()
    return query_proj, bulk_proj


@torch.no_grad()
def project_bulk_matrix(bulk_mat_np: np.ndarray, bulk_proj: Projector, device: str) -> torch.Tensor:
    bulk_mat = torch.from_numpy(bulk_mat_np.astype(np.float32)).to(device)
    return bulk_proj(bulk_mat)


@torch.no_grad()
def project_query_embedding(query_emb: np.ndarray, query_proj: Projector, device: str) -> torch.Tensor:
    x = torch.from_numpy(query_emb[None, :].astype(np.float32)).to(device)
    return query_proj(x)


@torch.no_grad()
def score_topk(
    z_q: torch.Tensor,
    bulk_z_all: torch.Tensor,
    candidate_idx_list: Sequence[int],
    candidate_ids: Sequence[str],
    k: int,
    device: str,
) -> List[Tuple[str, float]]:
    if len(candidate_idx_list) == 0:
        return []

    cand_idx = torch.tensor(candidate_idx_list, dtype=torch.long, device=device)
    bulk_z_sub = bulk_z_all[cand_idx]
    scores = z_q @ bulk_z_sub.T

    k_eff = min(k, scores.shape[1])
    topk = torch.topk(scores, k=k_eff, dim=1)

    topk_local_idx = topk.indices[0].detach().cpu().numpy()
    topk_scores = topk.values[0].detach().cpu().numpy()

    out: List[Tuple[str, float]] = []
    for local_j, score in zip(topk_local_idx, topk_scores):
        global_idx = candidate_idx_list[int(local_j)]
        out.append((candidate_ids[int(global_idx)], float(score)))
    return out
