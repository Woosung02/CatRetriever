from __future__ import annotations

"""Unified adsorption-energy distribution script for MP and MatterGen sources.

Usage examples
--------------
# Materials Project from CSV
python adE_unified_MP_MG.py \
  --source MP \
  --input_csv targets.csv \
  --hkl_mode specified

# MatterGen from CSV
python adE_unified_MP_MG.py \
  --source MG \
  --input_csv targets.csv \
  --hkl_mode specified \
  --mattergen_result_root /home/yoho1011/Mattergen/result

For source=MP, the CSV should contain mpid and either hkl or h,k,l.
For source=MG, the CSV should contain either a MatterGen ID column
(e.g. mattergen_top1_id) or both system and gen_XXXXX columns, plus
hkl or h,k,l when --hkl_mode specified.

Completed targets are saved immediately after each MPID/MatterGen structure
finishes, so partial progress is preserved if later targets fail.
"""

import argparse
import csv
import json
import os
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from ase.io import read
from ase.neighborlist import NeighborList, natural_cutoffs
from ase.optimize import QuasiNewton
from mp_api.client import MPRester
from pymatgen.io.ase import AseAtomsAdaptor

import fairchem.data.oc
from fairchem.core import FAIRChemCalculator, pretrained_mlip
from fairchem.data.oc.core import Adsorbate, AdsorbateSlabConfig, Bulk, Slab

from chemical_environment import ads_match, bond_match
from new_chemical_environment import new_process_atoms


atomic_reference_energies = {
    "H": -3.477,
    "N": -8.083,
    "O": -7.204,
    "C": -7.282,
}
MP_API_KEY = "lyGCkUHQXjUrRgvJc3vnkCvK31nkGoh5"
DEFAULT_INDEX_LIST = [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 0), (2, 2, 1)]


# ============================================================
# utils
# ============================================================
def parse_hkl(s: str) -> tuple[int, int, int]:
    ss = str(s).strip().replace("(", "").replace(")", "")
    if "," in ss:
        parts = [p.strip() for p in ss.split(",") if p.strip()]
    else:
        parts = ss.split()
        if len(parts) == 1 and len(parts[0]) == 3 and all(ch.isdigit() for ch in parts[0]):
            parts = list(parts[0])
    if len(parts) != 3:
        raise ValueError(f"Invalid hkl format: {s}. Use e.g. 2,1,1 or 211")
    return tuple(int(p) for p in parts)


def hkl_tag(hkl: tuple[int, int, int]) -> str:
    return f"{hkl[0]}{hkl[1]}{hkl[2]}"


def sanitize_name(x: str) -> str:
    s = str(x).strip()
    for ch in ["/", "\\", " ", "(", ")", ",", ":", ";", "|"]:
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def _sum_atomic_ref(atoms, idx_list):
    s = 0.0
    for i in idx_list:
        sym = atoms[i].symbol
        if sym not in atomic_reference_energies:
            raise KeyError(
                f"atomic_reference_energies에 '{sym}'가 없습니다. "
                f"keys={sorted(atomic_reference_energies.keys())}"
            )
        s += float(atomic_reference_energies[sym])
    return s


def relax_and_energy(atoms, calc, fmax=0.05, steps=200, traj_path=None, log_path=None):
    a = atoms.copy()
    a.calc = calc
    a.pbc = True
    opt = QuasiNewton(a, trajectory=traj_path, logfile=log_path)
    opt.run(fmax=fmax, steps=steps)
    return a, float(a.get_potential_energy())


def savefig(path: Path, dpi: int = 200):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print("[FIG SAVED]", path.resolve())


def summarize_array(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {
            "N": 0,
            "min": np.nan,
            "q25": np.nan,
            "mean": np.nan,
            "median": np.nan,
            "q75": np.nan,
            "max": np.nan,
            "std": np.nan,
        }
    return {
        "N": int(len(x)),
        "min": float(np.min(x)),
        "q25": float(np.quantile(x, 0.25)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "q75": float(np.quantile(x, 0.75)),
        "max": float(np.max(x)),
        "std": float(np.std(x, ddof=1)) if len(x) >= 2 else 0.0,
    }


def _build_graph_one(args):
    i, atoms, ads_elems, radius, grid = args

    adsorbate_atoms = [a.index for a in atoms if a.symbol in ads_elems]

    nl = NeighborList(
        natural_cutoffs(atoms, mult=1.1),
        self_interaction=False,
        bothways=True,
        skin=0.25,
    )
    nl.update(atoms)

    _, chem_envs = new_process_atoms(
        atoms,
        nl,
        adsorbate_atoms=adsorbate_atoms,
        radius=radius,
        grid=grid,
        local_only=True,
        local_hop=2,
    )
    return i, chem_envs


def unique_by_graph_isomorphism(adslabs, ads_elems, radius, grid, nproc):
    if len(adslabs) == 0:
        return []

    chem_envs_all = [None] * len(adslabs)

    if nproc > 1:
        with ProcessPoolExecutor(max_workers=nproc) as ex:
            futures = [
                ex.submit(_build_graph_one, (i, atoms, ads_elems, radius, grid))
                for i, atoms in enumerate(adslabs)
            ]
            for fut in as_completed(futures):
                i, chem_envs = fut.result()
                chem_envs_all[i] = chem_envs
    else:
        for i, atoms in enumerate(adslabs):
            _, chem_envs = _build_graph_one((i, atoms, ads_elems, radius, grid))
            chem_envs_all[i] = chem_envs

    graphs = []
    for envs in chem_envs_all:
        if envs and len(envs) > 0:
            graphs.append(envs[0])
        else:
            graphs.append(None)

    rep_graphs = []
    groups = []
    for i, g in enumerate(graphs):
        if g is None:
            continue
        placed = False
        for k, rep in enumerate(rep_graphs):
            if nx.is_isomorphic(g, rep, node_match=ads_match, edge_match=bond_match):
                groups[k].append(i)
                placed = True
                break
        if not placed:
            rep_graphs.append(g)
            groups.append([i])

    return [grp[0] for grp in groups]


def _first_existing(fields, requested, candidates):
    if requested is not None:
        if requested not in fields:
            raise ValueError(
                f"Requested CSV column '{requested}' not found. Available: {sorted(fields)}"
            )
        return requested
    for name in candidates:
        if name in fields:
            return name
    return None


def _parse_mattergen_identifier(value: str):
    text = str(value).strip()
    if not text:
        raise ValueError("empty MatterGen ID")
    parts = [x.strip() for x in text.split("|")]
    if parts[0] == "MG" and len(parts) >= 3:
        system = parts[1]
        gen_candidates = [x for x in reversed(parts) if x.startswith("gen_")]
        if not gen_candidates:
            raise ValueError(f"No gen_XXXXX token in MatterGen ID: {text}")
        return system, gen_candidates[0]
    if len(parts) == 2 and parts[1].startswith("gen_"):
        return parts[0], parts[1]
    raise ValueError(f"Unsupported MatterGen ID format: {text}")


# ============================================================
# CSV readers
# ============================================================
def read_mp_targets_from_csv(csv_path: Path, args):
    records = []
    global_hkls = []
    target_tag_by_id = {}

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        fields = set(reader.fieldnames)
        if args.csv_mpid_col not in fields:
            raise ValueError(
                f"CSV must contain MPID column '{args.csv_mpid_col}'. "
                f"Available columns: {reader.fieldnames}"
            )

        sample_col = _first_existing(
            fields,
            args.csv_sample_col,
            ["sample_id", "source_sample_id", "sample_name", "slab_id", "slab"],
        )

        has_hkl_col = args.csv_hkl_col in fields
        has_hkl_split_cols = all(c in fields for c in ["h", "k", "l"])
        if args.hkl_mode == "specified" and not has_hkl_col and not has_hkl_split_cols:
            raise ValueError(
                f"CSV must contain either '{args.csv_hkl_col}' column or h,k,l columns. "
                f"Available columns: {reader.fieldnames}"
            )

        rec_by_mpid = {}
        for row_i, row in enumerate(reader, start=2):
            mpid = (row.get(args.csv_mpid_col) or "").strip()
            if not mpid:
                raise ValueError(f"Empty MPID at CSV line {row_i}")

            if args.hkl_mode == "default5":
                row_hkls = list(DEFAULT_INDEX_LIST)
            elif has_hkl_col and (row.get(args.csv_hkl_col) or "").strip():
                row_hkls = [parse_hkl(row[args.csv_hkl_col])]
            else:
                try:
                    row_hkls = [(int(row["h"]), int(row["k"]), int(row["l"]))]
                except Exception as exc:
                    raise ValueError(f"Invalid h,k,l at CSV line {row_i}: {row}") from exc

            if mpid not in rec_by_mpid:
                source_sample = (row.get(sample_col) or "").strip() if sample_col else ""
                rec_by_mpid[mpid] = {
                    "target_id": mpid,
                    "source": "MP",
                    "mpid": mpid,
                    "hkls": [],
                    "source_sample": source_sample,
                    "csv_line": row_i,
                }
                if source_sample:
                    target_tag_by_id[mpid] = f"{sanitize_name(source_sample)}_{sanitize_name(mpid)}"
                else:
                    target_tag_by_id[mpid] = sanitize_name(mpid)
                records.append(rec_by_mpid[mpid])

            for hkl in row_hkls:
                if hkl not in rec_by_mpid[mpid]["hkls"]:
                    rec_by_mpid[mpid]["hkls"].append(hkl)
                if hkl not in global_hkls:
                    global_hkls.append(hkl)

    if not records:
        raise ValueError(f"No valid MP targets found in: {csv_path}")
    return records, global_hkls, target_tag_by_id


def read_mg_targets_from_csv(csv_path: Path, args):
    records = []
    global_hkls = []
    target_tag_by_id = {}

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        fields = set(reader.fieldnames)

        mg_id_col = _first_existing(
            fields, args.csv_mattergen_id_col,
            ["mattergen_top1_id", "mattergen_id", "target_id", "mg_id"],
        )
        system_col = _first_existing(
            fields, args.csv_system_col,
            ["mattergen_system", "source_system", "system", "sample_system"],
        )
        gen_col = _first_existing(
            fields, args.csv_gen_col,
            ["sample_name", "gen_id", "gen_name", "mattergen_sample", "mattergen_gen"],
        )
        source_sample_col = _first_existing(
            fields, args.csv_sample_col,
            ["sample_id", "source_sample_id", "slab_id", "slab", "query_id"],
        )

        if mg_id_col is None and (system_col is None or gen_col is None):
            raise ValueError(
                "CSV must contain a MatterGen ID column such as 'mattergen_top1_id', "
                "or both a system column and a gen/sample_name column. "
                f"Available columns: {reader.fieldnames}"
            )

        has_hkl_col = args.csv_hkl_col in fields
        has_split_hkl = all(c in fields for c in ["h", "k", "l"])
        if args.hkl_mode == "specified" and not has_hkl_col and not has_split_hkl:
            raise ValueError(
                f"specified mode requires '{args.csv_hkl_col}' or h,k,l columns. "
                f"Available columns: {reader.fieldnames}"
            )

        rec_by_base_key = {}
        for row_i, row in enumerate(reader, start=2):
            try:
                if mg_id_col is not None and (row.get(mg_id_col) or "").strip():
                    system, sample_name = _parse_mattergen_identifier(row[mg_id_col])
                    original_mg_id = row[mg_id_col].strip()
                else:
                    system = (row.get(system_col) or "").strip()
                    sample_name = (row.get(gen_col) or "").strip()
                    original_mg_id = f"MG|{system}|{sample_name}"

                if not system or not sample_name:
                    raise ValueError("missing system or gen/sample_name")
                if not sample_name.startswith("gen_"):
                    raise ValueError(f"sample_name must be gen_XXXXX, got: {sample_name}")
                frame_index = int(sample_name.split("gen_", 1)[1])

                if args.hkl_mode == "default5":
                    row_hkls = list(DEFAULT_INDEX_LIST)
                elif has_hkl_col and (row.get(args.csv_hkl_col) or "").strip():
                    row_hkls = [parse_hkl(row[args.csv_hkl_col])]
                else:
                    row_hkls = [(int(row["h"]), int(row["k"]), int(row["l"]))]

                source_sample = ""
                if source_sample_col is not None:
                    source_sample = (row.get(source_sample_col) or "").strip()

                base_key = (system, sample_name, source_sample)
                target_id = "|".join([system, sample_name, source_sample or "no_source"])

                existing = rec_by_base_key.get(base_key)
                if existing is None:
                    existing = {
                        "base_key": base_key,
                        "target_id": target_id,
                        "source": "MG",
                        "system": system,
                        "sample_name": sample_name,
                        "frame_index": frame_index,
                        "source_sample": source_sample,
                        "mattergen_id": original_mg_id,
                        "hkls": [],
                        "csv_line": row_i,
                    }
                    rec_by_base_key[base_key] = existing
                    records.append(existing)

                    pieces = []
                    if source_sample:
                        pieces.append(sanitize_name(source_sample))
                    pieces += ["MG", sanitize_name(sample_name)]
                    target_tag_by_id[target_id] = "_".join(pieces)

                for hkl in row_hkls:
                    if hkl not in existing["hkls"]:
                        existing["hkls"].append(hkl)
                    if hkl not in global_hkls:
                        global_hkls.append(hkl)

            except Exception as exc:
                raise ValueError(f"Invalid target at CSV line {row_i}: {exc}; row={row}") from exc

    if not records:
        raise ValueError(f"No valid MatterGen targets found in: {csv_path}")
    return records, global_hkls, target_tag_by_id


# ============================================================
# output saver
# ============================================================
def save_outputs_for_target(
    target_id,
    out_dir,
    saveas,
    summary_rows,
    slab_summary_rows,
    Eads_records,
    index_list,
    hkls_by_target,
    hist_xlim,
    target_energy,
    hist_bins,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows_target = [r for r in summary_rows if r.get("mpid") == target_id]
    slab_summary_rows_target = [r for r in slab_summary_rows if r.get("mpid") == target_id]
    Eads_records_target = [r for r in Eads_records if r.get("mpid") == target_id]

    if not summary_rows_target and not slab_summary_rows_target and not Eads_records_target:
        print(f"[SKIP SAVE] No successful data for {target_id}")
        return

    print(f"\n===== SAVING OUTPUTS FOR {target_id} =====")

    summary_csv = out_dir / f"{saveas}_summary.csv"
    summary_fieldnames = [
        "mpid", "formula", "chemical_system", "total_slabs", "total_unique_adslabs",
    ]
    for hkl in index_list:
        summary_fieldnames += [f"n_slabs_{hkl}", f"n_unique_adslabs_{hkl}"]

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows_target)
    print(f"[SUMMARY SAVED] {summary_csv.resolve()}")

    slab_summary_csv = out_dir / f"{saveas}_slab_summary.csv"
    slab_summary_fieldnames = [
        "mpid", "formula", "chemical_system", "hkl", "slab_idx",
        "num_slabs_for_this_hkl", "n_adslabs_total", "n_unique",
        "n_random", "n_heuristic", "E_slab_ml", "N_Eads",
        "Eads_min", "Eads_mean", "Eads_max", "Eads_std",
    ]
    with open(slab_summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=slab_summary_fieldnames)
        writer.writeheader()
        writer.writerows(slab_summary_rows_target)
    print(f"[SLAB SUMMARY SAVED] {slab_summary_csv.resolve()}")

    eads_csv = out_dir / f"{saveas}_Eads.csv"
    eads_fieldnames = [
        "mpid", "formula", "chemical_system", "hkl", "slab_idx",
        "num_slabs_for_this_hkl", "adslab_local_idx",
        "E_slab_ml", "E_adslab_ml", "E_ref_ads", "E_ads_ml", "ads_idx",
    ]
    with open(eads_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=eads_fieldnames)
        writer.writeheader()
        writer.writerows(Eads_records_target)
    print(f"[EADS SAVED] {eads_csv.resolve()}")

    Eads_by_hkl_target = defaultdict(list)
    for rec in Eads_records_target:
        hkl_tuple = parse_hkl(rec["hkl"])
        Eads_by_hkl_target[hkl_tuple].append(float(rec["E_ads_ml"]))

    hkl_stats_rows = []
    hkl_list_this_target = hkls_by_target.get(target_id, index_list)
    for hkl in hkl_list_this_target:
        stat = summarize_array(Eads_by_hkl_target[hkl])
        hkl_stats_rows.append({
            "hkl": str(hkl),
            "N_Eads": stat["N"],
            "Eads_min": stat["min"],
            "Eads_q25": stat["q25"],
            "Eads_mean": stat["mean"],
            "Eads_median": stat["median"],
            "Eads_q75": stat["q75"],
            "Eads_max": stat["max"],
            "Eads_std": stat["std"],
        })

    hkl_stats_csv = out_dir / f"{saveas}_hkl_pooled_stats.csv"
    with open(hkl_stats_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "hkl", "N_Eads", "Eads_min", "Eads_q25", "Eads_mean",
                "Eads_median", "Eads_q75", "Eads_max", "Eads_std",
            ],
        )
        writer.writeheader()
        writer.writerows(hkl_stats_rows)
    print(f"[HKL STATS SAVED] {hkl_stats_csv.resolve()}")

    if Eads_records_target:
        for hkl in hkl_list_this_target:
            vals = np.asarray(Eads_by_hkl_target[hkl], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            tag = hkl_tag(hkl)

            plt.figure(figsize=(5.5, 3.8))
            plt.hist(vals, bins=hist_bins, range=hist_xlim)
            plt.axvline(
                target_energy,
                color="red",
                linestyle="--",
                linewidth=1.8,
                label=f"target ({target_energy:.1f} eV)",
            )
            plt.xlim(*hist_xlim)
            plt.xlabel("E_ads_ml (eV)")
            plt.ylabel("count")
            plt.title(f"{target_id} hkl={hkl} pooled E_ads histogram")
            plt.legend(fontsize=8)
            savefig(out_dir / f"{saveas}_hist_hkl_{tag}_pooled_all_slabs.png")

        valid_hkls = [hkl for hkl in hkl_list_this_target if len(Eads_by_hkl_target[hkl]) > 0]
        if len(valid_hkls) >= 2:
            plt.figure(figsize=(6.5, 4.2))
            for hkl in valid_hkls:
                vals = np.asarray(Eads_by_hkl_target[hkl], dtype=float)
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    continue
                plt.hist(
                    vals,
                    bins=hist_bins,
                    range=hist_xlim,
                    density=True,
                    histtype="step",
                    linewidth=2,
                    label=f"hkl={hkl} (N={len(vals)})",
                )
            plt.axvline(
                target_energy,
                color="red",
                linestyle="--",
                linewidth=1.8,
                label=f"target ({target_energy:.1f} eV)",
            )
            plt.xlim(*hist_xlim)
            plt.xlabel("E_ads_ml (eV)")
            plt.ylabel("density")
            plt.title(f"{target_id} pooled E_ads distribution by hkl")
            plt.legend(fontsize=8)
            savefig(out_dir / f"{saveas}_overlay_hist_by_hkl_pooled_all_slabs.png")

    print(f"===== SAVE COMPLETE FOR {target_id} =====\n")


# ============================================================
# argparse
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=str.upper, choices=["MP", "MG"], required=True,
                    help="Structure source: MP or MG (MatterGen)")
parser.add_argument("--input_csv", type=str, required=True,
                    help="Target CSV. Use MP columns for --source MP, MatterGen columns for --source MG.")
parser.add_argument("--mattergen_result_root", type=str, default=None,
                    help="Required only for --source MG. Path containing {system}/generated_crystals.extxyz")

# CSV column controls
parser.add_argument("--csv_mpid_col", type=str, default="mpid",
                    help="MP source: MPID column name in input_csv. Default: mpid")
parser.add_argument("--csv_hkl_col", type=str, default="hkl",
                    help="HKL column name in input_csv when not using h,k,l split columns. Default: hkl")
parser.add_argument("--csv_sample_col", type=str, default=None,
                    help="Optional sample/slab ID column used in output directory names. Auto-detected when omitted.")
parser.add_argument("--csv_mattergen_id_col", type=str, default=None,
                    help="MG source: MatterGen ID column. Auto-detected when omitted.")
parser.add_argument("--csv_system_col", type=str, default=None,
                    help="MG source: system column. Auto-detected when omitted.")
parser.add_argument("--csv_gen_col", type=str, default=None,
                    help="MG source: gen_XXXXX column. Auto-detected when omitted.")

# task controls
parser.add_argument("--hkl_mode", choices=["specified", "default5"], default="specified",
                    help="specified: use HKL from CSV. default5: use 100,110,111,210,221.")
parser.add_argument("--numnum", type=int, default=100,
                    help="Number of random_site_heuristic_placement sites per slab.")
parser.add_argument("--savename", type=str, default="hkl_Eads_distribution")
parser.add_argument("--output_root", type=str, default="adE_distribution")
parser.add_argument("--adsorbate", type=str, default="*N",
                    help="Adsorbate smiles from OC adsorbate DB, e.g. *N")
parser.add_argument("--ads_elems", type=str, nargs="+", default=["N"],
                    help="Adsorbate element symbols for graph and fallback ads_idx. Default: N")
parser.add_argument("--max_slabs_per_hkl", type=int, default=-1,
                    help="-1 means use all generated slabs. Positive integer limits slabs per hkl.")
parser.add_argument("--fmax", type=float, default=0.05)
parser.add_argument("--slab_relax_steps", type=int, default=200)
parser.add_argument("--adslab_relax_steps", type=int, default=200)
parser.add_argument("--hist_bins", type=int, default=40)
parser.add_argument("--hist_xlim", type=float, nargs=2, default=[-4.0, 2.0],
                    help="Histogram x-axis range. Default: -4 2")
parser.add_argument("--target_energy", type=float, default=-0.9,
                    help="Target adsorption energy marked by red dashed line. Default: -0.9 eV")
parser.add_argument("--nproc", type=int,
                    default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))
parser.add_argument("--seed", type=int, default=22)
args = parser.parse_args()

input_csv = Path(args.input_csv)
if not input_csv.is_file():
    parser.error(f"input_csv not found: {input_csv}")

mattergen_result_root = None
if args.source == "MG":
    if args.mattergen_result_root is None:
        parser.error("--mattergen_result_root is required when --source MG")
    mattergen_result_root = Path(args.mattergen_result_root)
    if not mattergen_result_root.is_dir():
        parser.error(f"mattergen_result_root not found: {mattergen_result_root}")

try:
    if args.source == "MP":
        target_records, index_list, target_tag_by_target_id = read_mp_targets_from_csv(input_csv, args)
    else:
        target_records, index_list, target_tag_by_target_id = read_mg_targets_from_csv(input_csv, args)
except Exception as exc:
    parser.error(str(exc))

target_ids = [r["target_id"] for r in target_records]
record_by_id = {r["target_id"]: r for r in target_records}
hkls_by_target = {r["target_id"]: r["hkls"] for r in target_records}

np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

ads_elems = set(args.ads_elems)
radius = 1
grid = (2, 2, 0)
saveas = args.savename

root_out_dir = Path(args.output_root)
root_out_dir.mkdir(parents=True, exist_ok=True)
out_dir_by_target = {}

print("\n===== RUN CONFIG =====")
print(f"source                 : {args.source}")
print(f"input_csv              : {input_csv.resolve()}")
if mattergen_result_root is not None:
    print(f"mattergen_result_root  : {mattergen_result_root.resolve()}")
print(f"num targets            : {len(target_ids)}")
print(f"hkl_mode               : {args.hkl_mode}")
print(f"HKLs global            : {index_list}")
print(f"output root            : {root_out_dir.resolve()}")
print(f"adsorbate              : {args.adsorbate}")
print(f"ads_elems              : {args.ads_elems}")
print(f"numnum                 : {args.numnum}")

err_dir = Path("run_logs")
err_dir.mkdir(exist_ok=True)
err_path = err_dir / f"errors_{saveas}_{args.source}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

# Cache complete extxyz trajectories by system so each file is read only once.
extxyz_cache = {}

# ============================================================
# FairChem DB/model
# ============================================================
db_ads = Path(fairchem.data.oc.__file__).parent / Path("databases/pkls/adsorbates.pkl")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "uma-s-1p1"
predictor = pretrained_mlip.get_predict_unit(MODEL_NAME, device=DEVICE)
calc = FAIRChemCalculator(predictor, task_name="oc20")

# ============================================================
# outputs
# ============================================================
summary_rows = []
slab_summary_rows = []
Eads_records = []
Eads_by_mpid_hkl = defaultdict(list)


def load_target_structure(target_id, mpr=None):
    rec_target = record_by_id[target_id]

    if args.source == "MP":
        mpid = rec_target["mpid"]
        pmg_bulk = mpr.get_structure_by_material_id(mpid)
        if pmg_bulk is None:
            raise ValueError(f"Failed to fetch structure from MP: {mpid}")

        ase_bulk = AseAtomsAdaptor.get_atoms(pmg_bulk)
        bulk = Bulk(bulk_atoms=ase_bulk)
        bulk_formula = pmg_bulk.composition.reduced_formula
        symbols = sorted(set(ase_bulk.get_chemical_symbols()))
        chemical_system = "-".join(symbols)

        print(f"Loaded MP bulk: {mpid}, formula={bulk_formula}, system={chemical_system}")
        return bulk, bulk_formula, chemical_system

    source_system = rec_target["system"]
    sample_name = rec_target["sample_name"]
    frame_index = rec_target["frame_index"]
    extxyz_path = mattergen_result_root / source_system / "generated_crystals.extxyz"
    if not extxyz_path.exists():
        raise FileNotFoundError(f"Missing MatterGen extxyz: {extxyz_path}")

    if source_system not in extxyz_cache:
        print(f"[READ] loading all frames: {extxyz_path}")
        extxyz_cache[source_system] = read(extxyz_path, index=":")
    atoms_list = extxyz_cache[source_system]
    if frame_index < 0 or frame_index >= len(atoms_list):
        raise IndexError(
            f"{source_system}/{sample_name} requests frame {frame_index}, "
            f"but extxyz contains {len(atoms_list)} frames"
        )

    ase_bulk = atoms_list[frame_index].copy()
    if ase_bulk.cell is None or np.allclose(ase_bulk.cell.array, 0):
        raise ValueError(f"Invalid cell: {source_system}/{sample_name}")
    ase_bulk.set_pbc([True, True, True])
    bulk = Bulk(bulk_atoms=ase_bulk)
    bulk_formula = ase_bulk.get_chemical_formula()
    symbols = sorted(set(ase_bulk.get_chemical_symbols()))
    chemical_system = "-".join(symbols)

    print(
        f"Loaded MatterGen bulk: {source_system}/{sample_name}, "
        f"frame={frame_index}, formula={bulk_formula}, system={chemical_system}"
    )
    return bulk, bulk_formula, chemical_system


def make_output_dir(target_id, chemical_system):
    sample_tag = target_tag_by_target_id.get(target_id, sanitize_name(target_id))
    chemical_system_tag = sanitize_name(chemical_system)
    base_tag = f"{chemical_system_tag}_{sample_tag}_{args.hkl_mode}"
    out_dir = root_out_dir / base_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir_by_target[target_id] = out_dir
    print(f"output dir: {out_dir.resolve()}")
    return out_dir


# ============================================================
# main
# ============================================================
t_all0 = time.perf_counter()
per_target_times = []

mpr_context = MPRester(MP_API_KEY) if args.source == "MP" else nullcontext(None)

with mpr_context as mpr:
    for target_id in target_ids:
        print(f"\n================ target = {target_id} ================")
        t0 = time.perf_counter()

        hkl_list_this_target = hkls_by_target.get(target_id, index_list)
        count_by_hkl = {hkl: 0 for hkl in index_list}
        n_slabs_by_hkl = {hkl: 0 for hkl in index_list}

        try:
            bulk, bulk_formula, chemical_system = load_target_structure(target_id, mpr=mpr)
            out_dir = make_output_dir(target_id, chemical_system)
            adsorbate = Adsorbate(adsorbate_smiles_from_db=args.adsorbate, adsorbate_db_path=db_ads)

            for hkl in hkl_list_this_target:
                print(f"\n++++++++++++ hkl = {hkl} ++++++++++++")

                slab_list = Slab.from_bulk_get_specific_millers(bulk=bulk, specific_millers=hkl)
                n_slabs_total = len(slab_list)
                print(f"[slabs] generated for hkl={hkl}: {n_slabs_total}")

                if n_slabs_total == 0:
                    continue

                if args.max_slabs_per_hkl > 0:
                    slab_list = slab_list[:args.max_slabs_per_hkl]
                    print(f"[slabs] truncated to first {len(slab_list)} slabs")

                n_slabs_by_hkl[hkl] = len(slab_list)
                Eads_list_this_hkl = []

                for slab_idx, slab_obj in enumerate(slab_list):
                    print(f"\n---- hkl={hkl}, slab_idx={slab_idx}/{len(slab_list)-1} ----")

                    try:
                        heuristic_adslabs = AdsorbateSlabConfig(slab_obj, adsorbate, mode="heuristic")
                        random_adslabs = AdsorbateSlabConfig(
                            slab_obj,
                            adsorbate,
                            mode="random_site_heuristic_placement",
                            num_sites=int(args.numnum),
                        )
                        adslabs = [*heuristic_adslabs.atoms_list, *random_adslabs.atoms_list]

                        print(
                            f"[adslabs] total={len(adslabs)} "
                            f"(random={len(random_adslabs.atoms_list)}, "
                            f"heuristic={len(heuristic_adslabs.atoms_list)})"
                        )

                        if len(adslabs) == 0:
                            slab_summary_rows.append({
                                "mpid": target_id,
                                "formula": bulk_formula,
                                "chemical_system": chemical_system,
                                "hkl": str(hkl),
                                "slab_idx": slab_idx,
                                "num_slabs_for_this_hkl": len(slab_list),
                                "n_adslabs_total": 0,
                                "n_unique": 0,
                                "n_random": 0,
                                "n_heuristic": 0,
                                "E_slab_ml": np.nan,
                                "N_Eads": 0,
                                "Eads_min": np.nan,
                                "Eads_mean": np.nan,
                                "Eads_max": np.nan,
                                "Eads_std": np.nan,
                            })
                            continue

                        unique_ego = unique_by_graph_isomorphism(
                            adslabs,
                            ads_elems=ads_elems,
                            radius=radius,
                            grid=grid,
                            nproc=int(args.nproc),
                        )
                        n_unique = len(unique_ego)
                        count_by_hkl[hkl] += n_unique
                        print(f"[unique] total={len(adslabs)} / unique={n_unique}")

                        slab_atoms0 = slab_obj.atoms.copy()
                        _, E_slab = relax_and_energy(
                            slab_atoms0,
                            calc,
                            fmax=args.fmax,
                            steps=args.slab_relax_steps,
                        )

                        Eads_list_this_slab = []

                        for n in unique_ego:
                            adslab0 = adslabs[n].copy()

                            tags = adslab0.get_tags()
                            ads_idx = list(np.where(tags == 2)[0])
                            if len(ads_idx) == 0:
                                ads_idx = [a.index for a in adslab0 if a.symbol in ads_elems]

                            _, E_adslab = relax_and_energy(
                                adslab0,
                                calc,
                                fmax=args.fmax,
                                steps=args.adslab_relax_steps,
                            )

                            E_ref = _sum_atomic_ref(adslab0, ads_idx)
                            E_ads_ml = E_adslab - E_slab - E_ref

                            Eads_list_this_slab.append(E_ads_ml)
                            Eads_list_this_hkl.append(E_ads_ml)
                            Eads_by_mpid_hkl[(target_id, hkl)].append(E_ads_ml)

                            Eads_records.append({
                                "mpid": target_id,
                                "formula": bulk_formula,
                                "chemical_system": chemical_system,
                                "hkl": str(hkl),
                                "slab_idx": slab_idx,
                                "num_slabs_for_this_hkl": len(slab_list),
                                "adslab_local_idx": int(n),
                                "E_slab_ml": E_slab,
                                "E_adslab_ml": E_adslab,
                                "E_ref_ads": E_ref,
                                "E_ads_ml": E_ads_ml,
                                "ads_idx": ",".join(map(str, ads_idx)),
                            })

                        stat_slab = summarize_array(Eads_list_this_slab)
                        slab_summary_rows.append({
                            "mpid": target_id,
                            "formula": bulk_formula,
                            "chemical_system": chemical_system,
                            "hkl": str(hkl),
                            "slab_idx": slab_idx,
                            "num_slabs_for_this_hkl": len(slab_list),
                            "n_adslabs_total": len(adslabs),
                            "n_unique": n_unique,
                            "n_random": len(random_adslabs.atoms_list),
                            "n_heuristic": len(heuristic_adslabs.atoms_list),
                            "E_slab_ml": E_slab,
                            "N_Eads": stat_slab["N"],
                            "Eads_min": stat_slab["min"],
                            "Eads_mean": stat_slab["mean"],
                            "Eads_max": stat_slab["max"],
                            "Eads_std": stat_slab["std"],
                        })

                        if len(Eads_list_this_slab) > 0:
                            arr = np.asarray(Eads_list_this_slab, dtype=float)
                            print(
                                f"[E_ads/slab] hkl={hkl}, slab_idx={slab_idx}, N={len(arr)} "
                                f"min/mean/max={arr.min():.3f}/{arr.mean():.3f}/{arr.max():.3f} eV"
                            )

                    except Exception as e_slab:
                        rec = {
                            "mpid": target_id,
                            "hkl": str(hkl),
                            "slab_idx": slab_idx,
                            "error_type": type(e_slab).__name__,
                            "error_msg": str(e_slab),
                            "traceback": traceback.format_exc(),
                        }
                        with open(err_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        print(
                            f"[ERROR] mpid={target_id}, hkl={hkl}, slab_idx={slab_idx} "
                            f"-> {type(e_slab).__name__}: {e_slab}"
                        )
                        continue

                stat_hkl = summarize_array(Eads_list_this_hkl)
                print(
                    f"\n[HKL POOLED] mpid={target_id}, hkl={hkl}, "
                    f"N={stat_hkl['N']}, mean={stat_hkl['mean']}, "
                    f"min={stat_hkl['min']}, max={stat_hkl['max']}"
                )

            row = {
                "mpid": target_id,
                "formula": bulk_formula,
                "chemical_system": chemical_system,
                "total_slabs": sum(n_slabs_by_hkl.values()),
                "total_unique_adslabs": sum(count_by_hkl.values()),
            }
            for hkl in index_list:
                row[f"n_slabs_{hkl}"] = n_slabs_by_hkl[hkl]
                row[f"n_unique_adslabs_{hkl}"] = count_by_hkl[hkl]
            summary_rows.append(row)

        except Exception as e:
            rec = {
                "mpid": target_id,
                "error_type": type(e).__name__,
                "error_msg": str(e),
                "traceback": traceback.format_exc(),
            }
            with open(err_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[ERROR] mpid={target_id} -> {type(e).__name__}: {e}")
            continue

        dt = time.perf_counter() - t0
        per_target_times.append(dt)
        print(f"[iter] mpid={target_id} -> {dt:.3f} s")

        hist_xlim = tuple(float(x) for x in args.hist_xlim)
        target_energy = float(args.target_energy)
        out_dir = out_dir_by_target.get(target_id)
        if out_dir is None:
            sample_tag = target_tag_by_target_id.get(target_id, sanitize_name(target_id))
            out_dir = root_out_dir / f"FAILED_{sample_tag}_{args.hkl_mode}"

        save_outputs_for_target(
            target_id=target_id,
            out_dir=out_dir,
            saveas=saveas,
            summary_rows=summary_rows,
            slab_summary_rows=slab_summary_rows,
            Eads_records=Eads_records,
            index_list=index_list,
            hkls_by_target=hkls_by_target,
            hist_xlim=hist_xlim,
            target_energy=target_energy,
            hist_bins=args.hist_bins,
        )

        summary_rows[:] = [r for r in summary_rows if r.get("mpid") != target_id]
        slab_summary_rows[:] = [r for r in slab_summary_rows if r.get("mpid") != target_id]
        Eads_records[:] = [r for r in Eads_records if r.get("mpid") != target_id]
        for key in [key for key in Eads_by_mpid_hkl if key[0] == target_id]:
            del Eads_by_mpid_hkl[key]


t_all1 = time.perf_counter()
print("\n===== TIME SUMMARY =====")
print(f"Total time      : {t_all1 - t_all0:.3f} s / Total number : {len(target_ids)}")
if per_target_times:
    print(f"Avg per target  : {sum(per_target_times)/len(per_target_times):.3f} s")
    print(f"Min / Max target: {min(per_target_times):.3f} / {max(per_target_times):.3f} s")

print("\n[DONE]")
print(f"Output root directory: {root_out_dir.resolve()}")
