from __future__ import annotations

import argparse
import csv
import json
import random
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.data.oc.core import Bulk

# -------------------------
# determinism
# -------------------------
SEED = 22
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# -------------------------
# args
# -------------------------
parser = argparse.ArgumentParser()
parser.add_argument(
    "--input_root",
    type=str,
    required=True,
    default="/home/1stwoosungida/CatRet/MATTERGEN/MatterGen/result",
    help="root directory containing system subdirectories, each with generated_crystals.extxyz",
)
parser.add_argument(
    "--out_root",
    type=str,
    default="/home/1stwoosungida/CatRet/MATTERGEN/embedding",
    help="root directory to save outputs by system",
)
parser.add_argument(
    "--saveas",
    type=str,
    default="mattergen_bulk_embed",
    help="summary csv filename prefix",
)
parser.add_argument(
    "--systems",
    type=str,
    nargs="*",
    default=None,
    help="specific systems to process, e.g. Cl-F Al-F",
)
parser.add_argument("--limit", type=int, default=None, help="앞에서부터 일부만 처리")
parser.add_argument("--skip_existing", action="store_true", help="이미 npz가 있으면 건너뛰기")
args = parser.parse_args()

input_root = Path(args.input_root)
out_root = Path(args.out_root)
saveas = args.saveas
target_systems = args.systems
limit = args.limit
skip_existing = args.skip_existing

# -------------------------
# logs
# -------------------------
out_root.mkdir(parents=True, exist_ok=True)

err_dir = Path("run_logs")
err_dir.mkdir(exist_ok=True)
err_path = err_dir / f"errors_embed_mattergen_bulk_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

# -------------------------
# discover systems
# -------------------------
if target_systems is not None and len(target_systems) > 0:
    systems = target_systems
else:
    systems = sorted([p.name for p in input_root.iterdir() if p.is_dir()])

print(f"[INFO] input_root : {input_root.resolve()}")
print(f"[INFO] out_root   : {out_root.resolve()}")
print(f"[INFO] systems    : {systems}")

# -------------------------
# UMA
# embed_bulk.py와 동일한 방식
# -------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "uma-s-1p1"

predictor = pretrained_mlip.get_predict_unit(MODEL_NAME, device=DEVICE)
calc_bulk = FAIRChemCalculator(predictor, task_name="oc20")

model = predictor.model
model.eval()

_emb_cache: dict = {}

def _hook_fn(module, inputs, output):
    _emb_cache["emb"] = output

backbone = getattr(getattr(model, "module", model), "backbone", None)
if backbone is None:
    raise RuntimeError("model.(module.)backbone을 찾지 못했습니다. 모델 구조가 다를 수 있습니다.")

_hook_handle = backbone.register_forward_hook(_hook_fn)

@torch.no_grad()
def uma_forward_get_node_bulk(atoms, *, force_pbc: bool = False):
    _emb_cache.clear()

    atoms = atoms.copy()
    if force_pbc:
        atoms.set_pbc([True, True, True])

    atoms.calc = calc_bulk
    _ = atoms.get_potential_energy()

    if "emb" not in _emb_cache:
        raise RuntimeError("UMA backbone hook이 embedding을 캡처하지 못했습니다.")

    emb = _emb_cache["emb"]

    if isinstance(emb, dict):
        if "node_embedding" in emb:
            node = emb["node_embedding"]
        elif "node_emb" in emb:
            node = emb["node_emb"]
        else:
            raise KeyError(f"node embedding key 없음: {list(emb.keys())}")
    else:
        node = emb

    if node.dim() == 4:
        node = node[0]

    return node

def pool_to_vec128(node: torch.Tensor) -> torch.Tensor:
    if node.dim() == 3:
        node_l0 = node[:, 0, :]
        return node_l0.mean(dim=0)
    if node.dim() == 2:
        return node.mean(dim=0)
    raise ValueError(f"Unsupported node shape: {tuple(node.shape)}")

# -------------------------
# run
# -------------------------
t_all0 = time.perf_counter()

for system in systems:
    extxyz_path = input_root / system / "generated_crystals.extxyz"
    system_out_dir = out_root / system
    system_out_dir.mkdir(parents=True, exist_ok=True)

    if not extxyz_path.exists():
        print(f"[SKIP] missing file: {extxyz_path}")
        continue

    print("\n" + "#" * 100)
    print(f"[SYSTEM] {system}")
    print(f"[INPUT ] {extxyz_path}")
    print(f"[OUT   ] {system_out_dir}")

    try:
        atoms_list = read(extxyz_path, index=":")
    except Exception as e:
        rec = {
            "system": system,
            "file": str(extxyz_path),
            "error_type": type(e).__name__,
            "error_msg": str(e),
            "traceback": traceback.format_exc(),
        }
        with open(err_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[ERROR] failed to read {extxyz_path}: {e}")
        continue

    if limit is not None:
        atoms_list = atoms_list[:limit]

    print(f"[INFO] total generated structures in {system}: {len(atoms_list)}")

    summary_rows = []
    per_iter_times = []
    t_sys0 = time.perf_counter()

    for ii, atoms in enumerate(atoms_list, start=1):
        sample_name = f"gen_{ii-1:05d}"
        out_npz = system_out_dir / f"{sample_name}.npz"

        if skip_existing and out_npz.exists():
            print(f"[{ii}/{len(atoms_list)}] [SKIP] {system}/{sample_name} already exists")
            continue

        t0 = time.perf_counter()

        try:
            atoms = atoms.copy()

            if atoms.cell is None or np.allclose(atoms.cell.array, 0):
                raise ValueError(f"{sample_name}: invalid cell")

            atoms.set_pbc([True, True, True])

            formula = atoms.get_chemical_formula()
            chemical_symbols = atoms.get_chemical_symbols()
            chemical_system_list = sorted(set(chemical_symbols))
            chemical_system = "-".join(chemical_system_list)

            bulk = Bulk(bulk_atoms=atoms)

            t_bulk0 = time.perf_counter()
            bulk_node = uma_forward_get_node_bulk(
                bulk.atoms,
                force_pbc=False,
            )
            bulk_vec128 = pool_to_vec128(bulk_node).detach().cpu().numpy().astype(np.float32)
            bulk_emb = bulk_vec128.reshape(1, 128)
            t_bulk1 = time.perf_counter()

            np.savez_compressed(
                out_npz,
                sample_name=np.array([sample_name], dtype=object),
                formula=np.array([formula], dtype=object),
                chemical_system=np.array([chemical_system], dtype=object),
                source_system=np.array([system], dtype=object),
                num_atoms=np.int32(len(atoms)),
                seed=np.int32(SEED),
                bulk_emb=bulk_emb,
            )

            summary_rows.append({
                "sample_name": sample_name,
                "formula": formula,
                "chemical_system": chemical_system,
                "source_system": system,
                "num_atoms": len(atoms),
                "t_bulk_embed_sec": round(t_bulk1 - t_bulk0, 4),
            })

            print(
                f"[{ii}/{len(atoms_list)}] saved {system}/{sample_name} | "
                f"formula={formula} | chem_sys={chemical_system} | shape={bulk_emb.shape}"
            )

        except Exception as e:
            rec = {
                "system": system,
                "sample_name": sample_name,
                "error_type": type(e).__name__,
                "error_msg": str(e),
                "traceback": traceback.format_exc(),
            }
            with open(err_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            print(f"[ERROR] {system}/{sample_name} -> {type(e).__name__}: {e}")
            continue

        dt = time.perf_counter() - t0
        per_iter_times.append(dt)

    t_sys1 = time.perf_counter()

    out_csv = system_out_dir / f"{saveas}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_name",
                "formula",
                "chemical_system",
                "source_system",
                "num_atoms",
                "t_bulk_embed_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"[SUMMARY SAVED] {out_csv.resolve()}")
    print(f"[SYSTEM TIME] {system}: {t_sys1 - t_sys0:.3f} s")
    if per_iter_times:
        print(f"[AVG TIME] {sum(per_iter_times)/len(per_iter_times):.3f} s/structure")

t_all1 = time.perf_counter()

_hook_handle.remove()

print("\n===== TOTAL TIME SUMMARY =====")
print(f"Total time: {t_all1 - t_all0:.3f} s")
print(f"[ERROR LOG] {err_path.resolve()}")