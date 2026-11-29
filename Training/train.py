"""Train CatRetriever on paired bulk and slab embeddings."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


DEFAULT_TRAIN_RATIO = 0.80


# Embedding input
def find_npz_files_by_mpid(npz_dir: str) -> Dict[str, Path]:
    npz_dir = Path(npz_dir)
    assert npz_dir.exists(), f"Directory not found: {npz_dir}"
    mapping: Dict[str, Path] = {}
    for p in sorted(npz_dir.glob("*.npz")):
        mapping[p.stem] = p
    return mapping


def load_dual_npz_dirs(
    bulk_npz_dir: str,
    slab_npz_dir: str,
    number: int | None = 100000,
):
    bulk_files = find_npz_files_by_mpid(bulk_npz_dir)
    slab_files = find_npz_files_by_mpid(slab_npz_dir)
    common_mpids = sorted(set(bulk_files.keys()) & set(slab_files.keys()))

    if number is not None:
        common_mpids = common_mpids[:number]

    data = {}
    skipped: List[Tuple[str, str]] = []
    for mpid in common_mpids:
        try:
            bulk_npz = np.load(bulk_files[mpid], allow_pickle=True)
            slab_npz = np.load(slab_files[mpid], allow_pickle=True)

            if "bulk_emb" not in bulk_npz:
                skipped.append((mpid, "missing bulk_emb in bulk npz"))
                continue
            if "slab_emb" not in slab_npz:
                skipped.append((mpid, "missing slab_emb in slab npz"))
                continue

            bulk_emb = np.asarray(bulk_npz["bulk_emb"])
            slab_emb = np.asarray(slab_npz["slab_emb"])

            if bulk_emb.ndim == 2 and bulk_emb.shape[0] == 1:
                bulk_emb = bulk_emb[0]
            if bulk_emb.ndim != 1:
                skipped.append((mpid, f"unexpected bulk_emb shape: {bulk_emb.shape}"))
                continue
            if slab_emb.ndim != 2:
                skipped.append((mpid, f"unexpected slab emb shape: {slab_emb.shape}"))
                continue
            if slab_emb.shape[0] == 0:
                skipped.append((mpid, "empty slab embeddings"))
                continue

            data[mpid] = {
                "bulk": bulk_emb.astype(np.float32),
                "slab": slab_emb.astype(np.float32),
            }
        except Exception as e:
            skipped.append((mpid, str(e)))

    return data, skipped


# Train/validation splitting and output
def make_run_id(run_tag: str = "") -> str:
    base = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_pid{os.getpid()}"
    if run_tag:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_tag.strip())
        if safe:
            base = f"{base}__{safe}"
    return base


def split_indices_train_val(N, train_ratio=DEFAULT_TRAIN_RATIO, seed=0):
    assert 0.0 < train_ratio < 1.0
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)

    if N == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    if N == 1:
        return np.array([0], dtype=int), np.array([], dtype=int)

    n_train = int(round(N * train_ratio))
    n_train = max(1, min(n_train, N - 1))

    idx_train = perm[:n_train]
    idx_val = perm[n_train:]
    return idx_train, idx_val


def make_emb_level_split_for_mpids_train_val(
    data: dict,
    mpids: list[str],
    train_ratio=DEFAULT_TRAIN_RATIO,
    seed=0,
):
    split_map = {"train": [], "val": []}

    for mpid in mpids:
        item = data[mpid]
        N_total = int(item["slab"].shape[0])

        if N_total == 0:
            continue

        mpid_seed = seed + (hash(mpid) % 10_000)
        tr_idx, va_idx = split_indices_train_val(N_total, train_ratio=train_ratio, seed=mpid_seed)

        split_map["train"] += [(mpid, int(i)) for i in tr_idx]
        split_map["val"] += [(mpid, int(i)) for i in va_idx]

    return split_map


# Model, checkpoints, and retrieval evaluation
class PairDataset(Dataset):
    """
    (mpid, emb_idx) -> (emb_vec(128,), bulk_id)
    """
    def __init__(self, data, pairs, mpid_to_bulkid):
        self.data = data
        self.pairs = pairs
        self.mpid_to_bulkid = mpid_to_bulkid

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        mpid, emb_idx = self.pairs[i]
        x = self.data[mpid]["slab"][emb_idx]  # (128,)
        bulk_id = self.mpid_to_bulkid[mpid]
        return torch.from_numpy(x), bulk_id


def build_bulk_matrix(data, mpids_sorted):
    bulks = np.stack([data[m]["bulk"] for m in mpids_sorted], axis=0).astype(np.float32)  # (Nbulk,128)
    return torch.from_numpy(bulks)


class Projector(nn.Module):
    def __init__(self, in_dim=128, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


@torch.no_grad()
def retrieval_topk_acc(query_proj, bulk_z_all, loader, device, k_list=(1, 2, 3)):
    query_proj.eval()
    correct = {k: 0 for k in k_list}
    total = 0
    for x, bulk_id in loader:
        x = x.to(device).float()
        bulk_id = bulk_id.to(device)
        z = query_proj(x)            # (B,D)
        logits = z @ bulk_z_all.T    # (B,Nbulk)
        ranks = torch.argsort(logits, dim=1, descending=True)
        total += x.size(0)
        for k in k_list:
            correct[k] += (ranks[:, :k] == bulk_id.unsqueeze(1)).any(dim=1).sum().item()
    return {k: correct[k] / max(total, 1) for k in k_list}


def save_checkpoint(path, query_proj, bulk_proj, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "query_state": query_proj.state_dict(),
        "bulk_state": bulk_proj.state_dict(),
        "meta": meta,
    }
    torch.save(payload, str(path))


# Slab-level training
def train_slab_level_with_val_select(
    data,
    train_mpids_sorted,
    split_map_trainpool,
    epochs=100,
    batch_size=64,
    lr=1e-3,
    temperature=0.07,
    seed=0,
    device="cuda",
    num_workers=0,
    ckpt_dir="ckpts",
    patience=10,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    mpid_to_bulkid_train = {m: i for i, m in enumerate(train_mpids_sorted)}
    n_bulk = len(train_mpids_sorted)
    assert n_bulk >= 2, "Need >=2 bulks in train-pool."

    bulk_all_train = build_bulk_matrix(data, train_mpids_sorted).to(device).float()

    train_ds = PairDataset(data, split_map_trainpool["train"], mpid_to_bulkid_train)
    val_ds = PairDataset(data, split_map_trainpool["val"], mpid_to_bulkid_train)

    assert len(val_ds) > 0, "Validation set is empty. Lower --train_ratio or check data."

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"[TRAIN] Bulk candidates: {n_bulk}")
    print(f"[TRAIN][slab-level all-mpid] samples: train={len(train_ds)} val={len(val_ds)}")

    query_proj = Projector().to(device)
    bulk_proj = Projector().to(device)
    opt = torch.optim.AdamW(list(query_proj.parameters()) + list(bulk_proj.parameters()), lr=lr)

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1e9
    best_epoch = None
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        query_proj.train()
        bulk_proj.train()

        total_loss = 0.0
        total_seen = 0

        for x, bulk_id in train_loader:
            x = x.to(device).float()
            bulk_id = bulk_id.to(device)

            bulk_z_all = bulk_proj(bulk_all_train)
            z_x = query_proj(x)
            logits = (z_x @ bulk_z_all.T) / temperature
            loss = F.cross_entropy(logits, bulk_id)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total_loss += loss.item() * x.size(0)
            total_seen += x.size(0)

        query_proj.eval()
        bulk_proj.eval()
        with torch.no_grad():
            bulk_z_all_eval = bulk_proj(bulk_all_train)

        val_acc = retrieval_topk_acc(query_proj, bulk_z_all_eval, val_loader, device=device, k_list=(1, 2, 3))
        val_at1 = val_acc[1]
        avg_loss = total_loss / max(total_seen, 1)

        print(
            f"[ep {ep:03d}][slab-level all-mpid] "
            f"loss={avg_loss:.6f} | "
            f"val@1={val_acc[1]:.3f} val@2={val_acc[2]:.3f} val@3={val_acc[3]:.3f}"
        )

        save_checkpoint(last_path, query_proj, bulk_proj, {
            "epoch": ep,
            "emb_key": "slab",
            "val@1": float(val_acc[1]),
            "val@2": float(val_acc[2]),
            "val@3": float(val_acc[3]),
        })

        if val_at1 > best_score + 1e-12:
            best_score = val_at1
            best_epoch = ep
            bad_epochs = 0
            save_checkpoint(best_path, query_proj, bulk_proj, {
                "best_epoch": best_epoch,
                "best_val@1": float(best_score),
                "emb_key": "slab",
            })
        else:
            bad_epochs += 1

        if patience is not None and bad_epochs >= patience:
            print(f"Early stopping [slab-level all-mpid]: no improvement for {patience} epochs. Best epoch={best_epoch}, best val@1={best_score:.3f}")
            break

    print(f"BEST [slab-level all-mpid]: epoch={best_epoch} | val@1={best_score:.3f} | ckpt={str(best_path)}")


def main():
    ap = argparse.ArgumentParser(
        description="Train CatRetriever on all matched MPIDs using a per-MPID slab split."
    )
    ap.add_argument("--bulk_npz_dir", type=str, required=True, help="directory containing per-mpid bulk npz files with bulk_emb")
    ap.add_argument("--slab_npz_dir", type=str, required=True, help="directory containing per-mpid slab npz files with slab embeddings")
    ap.add_argument("--number", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument(
        "--train_ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help="Fraction of slabs per MPID used for training (default: %(default)s). "
        "The remaining slabs are used for validation.",
    )

    ap.add_argument("--out_dir", type=str, default="outputs_all_mpid_trainval")
    ap.add_argument("--run_tag", type=str, default="", help="optional tag appended to unique run directory")
    args = ap.parse_args()
    if not 0 < args.train_ratio < 1:
        ap.error("--train_ratio must be between 0 and 1 (exclusive)")

    if args.epochs < 1:
        ap.error("--epochs must be at least 1")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    data, skipped = load_dual_npz_dirs(
        bulk_npz_dir=args.bulk_npz_dir,
        slab_npz_dir=args.slab_npz_dir,
        number=args.number,
    )

    all_mpids = sorted(data.keys())
    assert len(all_mpids) >= 3, f"Need at least 3 matched mpids, got {len(all_mpids)}"

    run_name = f"bulk_{Path(args.bulk_npz_dir).name}__slab_{Path(args.slab_npz_dir).name}"
    run_id = make_run_id(args.run_tag)
    ckpt_dir = Path(args.out_dir) / f"{run_name}__allmpid_trainval__{run_id}" / "ckpts"

    split_map = make_emb_level_split_for_mpids_train_val(
        data=data, mpids=all_mpids, train_ratio=args.train_ratio, seed=args.seed
    )
    train_slab_level_with_val_select(
        data=data,
        train_mpids_sorted=all_mpids,
        split_map_trainpool=split_map,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        temperature=args.temperature,
        seed=args.seed,
        device=device,
        patience=args.patience,
        ckpt_dir=ckpt_dir,
    )

    print("\n[DONE]")
    print("run_id:", run_id)
    print("matched mpids:", len(all_mpids))
    print("skipped mpids:", len(skipped))
    print("checkpoints:", ckpt_dir)


if __name__ == "__main__":
    main()
