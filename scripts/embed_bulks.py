"""Embed MatterGen EXTXYZ frames without changing their original frame indices."""

import argparse
from pathlib import Path

from catretriever.metadata import chemical_system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True,
                        help="Contains <chemical-system>/generated_crystals.extxyz")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/mattergen_embeddings"))
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*/generated_crystals.extxyz"))
    if not files:
        parser.error(f"No MatterGen EXTXYZ files under {args.input_dir}")
    from ase.io import iread
    from fairchem.data.oc.core import Bulk
    from catretriever.embeddings import UMAEmbedder, save_embedding

    embedder = UMAEmbedder(args.device)
    try:
        for path in files:
            system = chemical_system(path.parent.name)
            if path.parent.name != system:
                parser.error(f"Use the canonical directory name {system}: {path.parent}")
            for index, atoms in enumerate(iread(path, index=":")):
                name = f"gen_{index:05d}"
                output = args.out_dir / system / f"{name}.npz"
                if args.skip_existing and output.exists():
                    continue
                actual_system = "-".join(sorted(set(atoms.get_chemical_symbols())))
                if actual_system != system:
                    raise ValueError(f"{path}, frame {index}: expected {system}, got {actual_system}")
                atoms.pbc = True
                bulk = Bulk(bulk_atoms=atoms)
                save_embedding(output, atoms, embedder(bulk.atoms), "bulk", frame_index=index)
                print(output)
    finally:
        embedder.close()


if __name__ == "__main__":
    main()
