"""Run the official MatterGen CLI for a list of chemical systems."""

import argparse
import math
import shlex
import shutil
import subprocess
from pathlib import Path

from catretriever.metadata import chemical_system


def build_command(executable, system, args):
    properties = {"chemical_system": system, "energy_above_hull": args.energy_above_hull}
    return [executable, str(args.out_dir / system),
            "--pretrained-name=chemical_system_energy_above_hull",
            f"--batch_size={args.batch_size}", f"--num_batches={args.num_batches}",
            f"--properties_to_condition_on={properties!r}",
            f"--diffusion_guidance_factor={args.guidance}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems_file", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/mattergen"))
    parser.add_argument("--energy_above_hull", type=float, required=True,
                        help="Conditioning target in eV/atom, not a post-generation stability filter")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_batches", type=int, default=1)
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_batches < 1:
        parser.error("Batch size and number of batches must be positive")
    if not math.isfinite(args.energy_above_hull) or args.energy_above_hull < 0:
        parser.error("Energy-above-hull target must be finite and nonnegative")
    if not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("Guidance must be finite and nonnegative")
    systems = sorted({chemical_system(s) for s in args.systems_file.read_text().splitlines() if s.strip()})
    if not systems:
        print("No chemical systems selected; nothing to generate.")
        return
    executable = shutil.which("mattergen-generate")
    if not executable and not args.dry_run:
        parser.error("Activate the separate MatterGen environment first")
    # Preflight all destinations so a later collision cannot leave a partial run.
    for system in systems:
        destination = args.out_dir / system
        if destination.exists() and any(destination.iterdir()):
            parser.error(f"Output already exists: {destination}. Choose a new --out_dir.")
    for system in systems:
        command = build_command(executable or "mattergen-generate", system, args)
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
