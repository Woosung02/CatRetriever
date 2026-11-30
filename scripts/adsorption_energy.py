"""Calculate UMA adsorption-energy distributions for selected MP/MatterGen bulks."""

import argparse
import csv
import json
import os
import random
from contextlib import nullcontext
from pathlib import Path

from catretriever.metadata import parse_hkl, parse_mattergen_id, read_csv, write_csv

DEFAULT_HKLS = [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 0), (2, 2, 1)]
ATOMIC_REFERENCES = {"H": -3.477, "N": -8.083, "O": -7.204, "C": -7.282}
ENERGY_FIELDS = ["source", "bulk_id", "hkl", "slab_idx", "site_idx", "E_slab",
                 "E_adslab", "E_ref_ads", "E_ads", "slab_converged", "adslab_converged"]


def load_targets(paths, mode, custom_hkls=None):
    """Merge MP/MatterGen targets and resolve the facets to calculate."""
    mode = "query" if mode == "specified" else mode
    if mode not in {"default5", "query", "custom"}:
        raise ValueError(f"Unknown HKL mode: {mode}")
    if mode == "custom":
        if not custom_hkls:
            raise ValueError("custom mode requires --hkls, for example --hkls '1,0,0' '1,1,1'")
        shared_hkls = [parse_hkl(value) for value in custom_hkls]
    else:
        if custom_hkls is not None:
            raise ValueError("--hkls is only used with --hkl_mode custom")
        shared_hkls = DEFAULT_HKLS if mode == "default5" else None
    if isinstance(paths, (str, Path)):
        paths = [paths]
    targets = {}
    for path in paths:
        for line, row in enumerate(read_csv(path, ("source", "bulk_id")), start=2):
            source, identifier = row["source"].strip().lower(), row["bulk_id"].strip()
            if source not in {"mp", "mattergen"}:
                raise ValueError(f"Unknown structure source: {source}")
            if source == "mattergen":
                system, frame = parse_mattergen_id(identifier)
                identifier = f"MG|{system}|gen_{frame:05d}"
            elif not identifier.startswith("mp-") or not identifier[3:].isdigit():
                raise ValueError(f"Invalid MP ID: {identifier}")
            if shared_hkls is None:
                values = [str(row.get(key) or "").strip() for key in ["h", "k", "l"]]
                value = ",".join(values) if all(values) else row.get("hkl", "")
                try:
                    hkls = [parse_hkl(value)]
                except ValueError as error:
                    raise ValueError(f"{path}:{line}: query mode needs valid query h,k,l or hkl; "
                                     "use default5/custom to choose facets independently") from error
            else:
                hkls = shared_hkls
            key = (source, identifier)
            targets.setdefault(key, [])
            for hkl in hkls:
                if hkl not in targets[key]:
                    targets[key].append(hkl)
    return targets


def relax(atoms, calculator, fmax, steps):
    from ase.optimize import QuasiNewton

    atoms = atoms.copy()
    atoms.pbc = True
    atoms.calc = calculator
    optimizer = QuasiNewton(atoms, logfile=None)
    converged = bool(optimizer.run(fmax=fmax, steps=steps))
    return float(atoms.get_potential_energy()), converged


def save_distribution(rows, directory, target_energy):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for hkl in dict.fromkeys(row["hkl"] for row in rows):
        values = np.array([row["E_ads"] for row in rows if row["hkl"] == hkl])
        stats.append(dict(hkl=hkl, count=len(values), minimum=float(values.min()),
                          mean=float(values.mean()), median=float(np.median(values)),
                          maximum=float(values.max()), std=float(values.std(ddof=1)) if len(values) > 1 else 0.0))
        ax.hist(values, bins=40, density=True, histtype="step", label=f"{hkl} (n={len(values)})")
    write_csv(directory / "statistics.csv", stats,
              ["hkl", "count", "minimum", "mean", "median", "maximum", "std"])
    if rows:
        ax.axvline(target_energy, color="red", linestyle="--", label=f"Target: {target_energy:g} eV")
        ax.set(xlabel="Adsorption energy (eV)", ylabel="Density")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(directory / "distribution.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, nargs="+", required=True,
                        help="One or more target CSVs; MP and MatterGen rows can be mixed")
    parser.add_argument("--mattergen_dir", type=Path, help="Contains <system>/generated_crystals.extxyz")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/adsorption"))
    parser.add_argument("--hkl_mode", choices=["default5", "query", "custom", "specified"], default="query",
                        help="default5: five predefined facets; query: CSV query HKLs (default); "
                             "custom: --hkls; specified is an alias for query")
    parser.add_argument("--hkls", nargs="+", help="Custom Miller indices, e.g. '1,0,0' '2,2,-1'")
    parser.add_argument("--adsorbate", default="*N", help="OC adsorbate-database SMILES")
    parser.add_argument("--num_sites", type=int, default=100, help="Random sites per slab, plus heuristic sites")
    parser.add_argument("--max_slabs_per_hkl", type=int, default=-1)
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1, help="CPU workers for site graphs")
    parser.add_argument("--target_energy", type=float, default=-0.9)
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.num_sites < 1 or args.steps < 1 or args.workers < 1 or not args.fmax > 0:
        parser.error("num_sites, steps, workers and fmax must be positive")
    if args.max_slabs_per_hkl == 0 or args.max_slabs_per_hkl < -1:
        parser.error("max_slabs_per_hkl must be -1 or a positive integer")
    args.hkl_mode = "query" if args.hkl_mode == "specified" else args.hkl_mode
    try:
        targets = load_targets(args.targets, args.hkl_mode, args.hkls)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if not targets:
        print("No selected targets; nothing to calculate.")
        return
    needs_mp = any(source == "mp" for source, _ in targets)
    needs_mg = any(source == "mattergen" for source, _ in targets)
    api_key = os.environ.get("MP_API_KEY")
    if needs_mp and not api_key:
        parser.error("Set the MP_API_KEY environment variable for MP structures")
    if needs_mg and (args.mattergen_dir is None or not args.mattergen_dir.is_dir()):
        parser.error("A valid --mattergen_dir is required for MatterGen targets")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("Output directory is not empty; choose a new --out_dir")

    import numpy as np
    import torch
    import fairchem.data.oc
    from ase.io import read
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    from fairchem.data.oc.core import Adsorbate, AdsorbateSlabConfig, Bulk, Slab
    from catretriever.adsorption_sites import adsorbate_indices, unique_sites

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    calculator = FAIRChemCalculator(pretrained_mlip.get_predict_unit("uma-s-1p1", device=device), task_name="oc20")
    database = Path(fairchem.data.oc.__file__).parent / "databases/pkls/adsorbates.pkl"
    adsorbate = Adsorbate(adsorbate_smiles_from_db=args.adsorbate, adsorbate_db_path=database)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    errors = []
    if needs_mp:
        from mp_api.client import MPRester
        from pymatgen.io.ase import AseAtomsAdaptor
        context = MPRester(api_key)
    else:
        context = nullcontext(None)

    with context as mpr:
        for (source, identifier), hkls in targets.items():
            directory = args.out_dir / identifier.replace("|", "_")
            directory.mkdir(parents=True, exist_ok=True)
            energy_rows, slab_rows = [], []
            try:
                if source == "mp":
                    structure = mpr.get_structure_by_material_id(identifier)
                    atoms = AseAtomsAdaptor.get_atoms(structure)
                else:
                    system, frame = parse_mattergen_id(identifier)
                    atoms = read(args.mattergen_dir / system / "generated_crystals.extxyz", index=frame)
                atoms.pbc = True
                bulk = Bulk(bulk_atoms=atoms)
                # Flush after every site so a later failure does not discard completed energies.
                with (directory / "energies.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=ENERGY_FIELDS)
                    writer.writeheader()
                    for hkl in hkls:
                        try:
                            slabs = Slab.from_bulk_get_specific_millers(bulk=bulk, specific_millers=hkl)
                        except Exception as error:
                            errors.append(dict(bulk_id=identifier, hkl=str(hkl), error=str(error)))
                            continue
                        if args.max_slabs_per_hkl > 0:
                            slabs = slabs[:args.max_slabs_per_hkl]
                        for slab_index, slab in enumerate(slabs):
                            try:
                                heuristic = AdsorbateSlabConfig(slab, adsorbate, mode="heuristic").atoms_list
                                random_sites = AdsorbateSlabConfig(slab, adsorbate,
                                    mode="random_site_heuristic_placement", num_sites=args.num_sites).atoms_list
                                adslabs = [*heuristic, *random_sites]
                                unique = unique_sites(adslabs, args.workers)
                                e_slab, slab_ok = relax(slab.atoms, calculator, args.fmax, args.steps)
                                slab_rows.append(dict(hkl=str(hkl), slab_idx=slab_index,
                                    generated_sites=len(adslabs), unique_sites=len(unique),
                                    E_slab=e_slab, converged=slab_ok))
                                for site_index in unique:
                                    try:
                                        adslab = adslabs[site_index]
                                        indices = adsorbate_indices(adslab)
                                        e_ref = sum(ATOMIC_REFERENCES[adslab[i].symbol] for i in indices)
                                        e_adslab, adslab_ok = relax(adslab, calculator, args.fmax, args.steps)
                                        row = dict(source=source, bulk_id=identifier, hkl=str(hkl),
                                            slab_idx=slab_index, site_idx=site_index, E_slab=e_slab,
                                            E_adslab=e_adslab, E_ref_ads=e_ref, E_ads=e_adslab-e_slab-e_ref,
                                            slab_converged=slab_ok, adslab_converged=adslab_ok)
                                        if not np.isfinite(row["E_ads"]):
                                            raise ValueError("Nonfinite adsorption energy")
                                        writer.writerow(row)
                                        stream.flush()
                                        energy_rows.append(row)
                                    except Exception as error:
                                        errors.append(dict(bulk_id=identifier, hkl=str(hkl),
                                            slab_idx=slab_index, site_idx=site_index, error=str(error)))
                            except Exception as error:
                                errors.append(dict(bulk_id=identifier, hkl=str(hkl),
                                    slab_idx=slab_index, error=str(error)))
            except Exception as error:
                errors.append(dict(bulk_id=identifier, error=str(error)))
            write_csv(directory / "slabs.csv", slab_rows,
                      ["hkl", "slab_idx", "generated_sites", "unique_sites", "E_slab", "converged"])
            save_distribution(energy_rows, directory, args.target_energy)
            (args.out_dir / "errors.json").write_text(json.dumps(errors, indent=2))
            print(f"{identifier}: saved {len(energy_rows)} adsorption energies")
    if errors:
        raise SystemExit(f"Completed with {len(errors)} failures; see {args.out_dir / 'errors.json'}")


if __name__ == "__main__":
    main()
