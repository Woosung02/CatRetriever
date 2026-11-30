"""Embed bare slab CIF files with pretrained UMA-s-1p1 (OC20).

The discovery example uses CatGPT-generated slabs as test/retrieval queries.
CatRetriever training uses the precomputed paired MP embeddings from Releases.
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/catgpt_embeddings"))
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    files = sorted(args.input_dir.rglob("*.cif") if args.recursive else args.input_dir.glob("*.cif"))
    if not files:
        parser.error(f"No CIF files in {args.input_dir}")
    from ase.io import read
    from catretriever.embeddings import UMAEmbedder, save_embedding

    embedder = UMAEmbedder(args.device)
    try:
        for path in files:
            relative = path.relative_to(args.input_dir)
            output = args.out_dir / relative.with_suffix(".npz")
            if args.skip_existing and output.exists():
                continue
            atoms = read(path)
            save_embedding(output, atoms, embedder(atoms), "slab", source_cif=str(relative))
            print(output)
    finally:
        embedder.close()


if __name__ == "__main__":
    main()
