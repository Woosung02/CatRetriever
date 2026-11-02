from __future__ import annotations

import argparse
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

SCRIPT_DIR = Path(__file__).resolve().parent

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
    "--input_dir",
    type=str,
    default=str(SCRIPT_DIR / "CatGPT_bare_slab_cifs"),
    help="directory containing CatGPT bare-slab CIF files",
)
parser.add_argument(
    "--out_dir",
    type=str,
    default=str(SCRIPT_DIR / "CatGPT_embedding_npzs"),
    help="directory in which the embedding NPZ files will be saved",
)
parser.add_argument(
    "--recursive",
    action="store_true",
    help="also find CIF files in subdirectories of input_dir",
)
parser.add_argument("--limit", type=int, default=None, help="앞에서부터 일부만 처리")
parser.add_argument("--skip_existing", action="store_true", help="이미 npz가 있으면 건너뛰기")
args = parser.parse_args()

input_dir = Path(args.input_dir)
out_dir = Path(args.out_dir)
recursive = args.recursive
limit = args.limit
skip_existing = args.skip_existing

# -------------------------
# logs
# -------------------------
out_dir.mkdir(parents=True, exist_ok=True)

err_dir = SCRIPT_DIR / "run_logs"
err_dir.mkdir(parents=True, exist_ok=True)
err_path = err_dir / f"errors_embed_catgpt_bare_slab_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

# -------------------------
# discover CIF files
# -------------------------
if not input_dir.is_dir():
    raise FileNotFoundError(f"input directory not found: {input_dir}")

cif_files = sorted(input_dir.rglob("*.cif") if recursive else input_dir.glob("*.cif"))
if limit is not None:
    cif_files = cif_files[:limit]

print(f"[INFO] input_dir : {input_dir.resolve()}")
print(f"[INFO] out_dir   : {out_dir.resolve()}")
print(f"[INFO] CIF files : {len(cif_files)}")

# -------------------------
# UMA
# 기존 코드와 동일한 임베딩 방식
# -------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "uma-s-1p1"

predictor = pretrained_mlip.get_predict_unit(MODEL_NAME, device=DEVICE)
calc = FAIRChemCalculator(predictor, task_name="oc20")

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
def uma_forward_get_node(atoms, *, force_pbc: bool = False):
    _emb_cache.clear()

    atoms = atoms.copy()
    if force_pbc:
        atoms.set_pbc([True, True, True])

    atoms.calc = calc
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

per_iter_times = []

for ii, cif_path in enumerate(cif_files, start=1):
    relative_cif = cif_path.relative_to(input_dir)
    sample_name = cif_path.stem
    relative_npz = relative_cif.with_suffix(".npz")
    out_npz = out_dir / relative_npz
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    if skip_existing and out_npz.exists():
        print(f"[{ii}/{len(cif_files)}] [SKIP] {relative_npz} already exists")
        continue

    t0 = time.perf_counter()

    try:
        atoms = read(cif_path)

        if atoms.cell is None or np.allclose(atoms.cell.array, 0):
            raise ValueError(f"{relative_cif}: invalid cell")

        atoms.set_pbc([True, True, True])

        formula = atoms.get_chemical_formula()
        chemical_symbols = atoms.get_chemical_symbols()
        chemical_system_list = sorted(set(chemical_symbols))
        chemical_system = "-".join(chemical_system_list)

        slab_node = uma_forward_get_node(
            atoms,
            force_pbc=False,
        )
        slab_vec128 = pool_to_vec128(slab_node).detach().cpu().numpy().astype(np.float32)
        slab_emb = slab_vec128.reshape(1, 128)

        np.savez_compressed(
            out_npz,
            sample_name=np.array([sample_name], dtype=object),
            source_cif=np.array([str(relative_cif)], dtype=object),
            formula=np.array([formula], dtype=object),
            chemical_system=np.array([chemical_system], dtype=object),
            num_atoms=np.int32(len(atoms)),
            seed=np.int32(SEED),
            slab_emb=slab_emb,
        )

        print(
            f"[{ii}/{len(cif_files)}] saved {relative_npz} | "
            f"formula={formula} | chem_sys={chemical_system} | shape={slab_emb.shape}"
        )

    except Exception as e:
        rec = {
            "sample_name": sample_name,
            "file": str(cif_path),
            "error_type": type(e).__name__,
            "error_msg": str(e),
            "traceback": traceback.format_exc(),
        }
        with open(err_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[ERROR] {relative_cif} -> {type(e).__name__}: {e}")
        continue

    per_iter_times.append(time.perf_counter() - t0)

if per_iter_times:
    print(f"[AVG TIME] {sum(per_iter_times)/len(per_iter_times):.3f} s/structure")

t_all1 = time.perf_counter()

_hook_handle.remove()

print("\n===== TOTAL TIME SUMMARY =====")
print(f"Total time: {t_all1 - t_all0:.3f} s")
print(f"[ERROR LOG] {err_path.resolve()}")
