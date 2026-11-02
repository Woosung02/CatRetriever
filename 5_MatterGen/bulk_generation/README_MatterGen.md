# MatterGen Bulk Generation for CatRetriever

This directory contains the Slurm job script used to generate bulk crystal candidates with **MatterGen** for the search-space expansion stage of **CatRetriever**. The original MatterGen source code, datasets, and pretrained model weights are not redistributed in this repository; they should be obtained from the official MatterGen project.

## Contents

- `bulk_generation_submitjob.pbs`: Slurm batch script for property-conditioned bulk generation with a pretrained MatterGen model.

Despite the `.pbs` extension, this file uses **Slurm** directives (`#SBATCH`) and should be submitted with `sbatch`, not `qsub`.

## MatterGen version and model

- **Upstream repository:** https://github.com/microsoft/mattergen
- **Git commit used:** `a245cf2b7538eea6d873e6430b0e30c56d26c60e`
- **Pretrained checkpoint:** `chemical_system_energy_above_hull`
- **Generation conditions:** chemical system and energy above hull (`0.1 eV/atom`)

## Installation

On a Linux system with a compatible CUDA GPU, clone the official MatterGen repository and check out the commit used in this work:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/microsoft/mattergen.git
cd mattergen
git checkout a245cf2b7538eea6d873e6430b0e30c56d26c60e

pip install uv
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install -e .
```

The clone command skips automatic Git LFS asset downloads to avoid pulling large datasets and checkpoints unnecessarily. MatterGen provides pretrained checkpoints through Git LFS and/or Hugging Face. Download only the checkpoint used here with:

```bash
git lfs install
git lfs pull -I checkpoints/chemical_system_energy_above_hull --exclude=""
```

See the [official MatterGen documentation](https://github.com/microsoft/mattergen) for additional installation and GPU compatibility requirements.

## Generation settings

The provided script uses the following settings:

| Parameter | Value |
| --- | --- |
| Pretrained model | `chemical_system_energy_above_hull` |
| Chemical systems in this script | `Sn-Ta`, `Sn-Te` |
| Energy above hull condition | `0.1 eV/atom` |
| Batch size | `64` |
| Number of batches | `1` |
| Diffusion guidance factor | `2.0` |

The script requests **one GPU** through Slurm (`#SBATCH --gres=gpu:1`), with a **seven-day time limit**, and loads the original cluster-specific module `cudampi/12.2.2/gcc-11.3.0/openmpi-4.1.6`. Modify the module name, resource directives, and chemical-system list to match your computing environment and intended generation tasks.

The two chemical systems shown above are those specified in the supplied script; they should not be interpreted as a complete list of systems examined in the CatRetriever study.

## Running the script

**Important:** The script activates `.venv/bin/activate` using a relative path and writes outputs under `result/`. Therefore, submit it **from the root of the cloned MatterGen repository**, where the `.venv` directory exists:

```bash
cd /path/to/mattergen
sbatch /path/to/CatRetriever/5_MatterGen/bulk_generation_submitjob.pbs
```

For the two example chemical systems, the output directories are:

```text
mattergen/
└── result/
    ├── Sn-Ta/
    └── Sn-Te/
```

MatterGen ordinarily writes generated crystal structures in CIF and extended XYZ formats (including a `generated_crystals_cif.zip` archive). The exact output contents depend on the installed MatterGen version and its generation settings.

**Note:** The script uses `result/$SYSTEM` as the output path. If generated data are subsequently organized under a separate `bulk_generation_result/` folder, that is an archival location rather than the path specified in this script.

## Reproducibility notes

- The MatterGen source revision is pinned to the commit above. The pretrained checkpoint is a separate dependency; recording its exact file version or checksum is recommended when strict reproducibility is required.
- The supplied generation script does **not** set a random seed, so regenerated structures may differ between runs.
- GPU, CUDA, Python, and package versions may affect execution and reproducibility.
- Generated bulk structures and the upstream MatterGen source tree are intentionally omitted from this code directory to avoid duplicating large external assets. Study-specific data can be distributed separately if needed.

## References

- [MatterGen official repository](https://github.com/microsoft/mattergen)
- Zeni et al., *A generative model for inorganic materials design*, **Nature** (2025). https://doi.org/10.1038/s41586-025-08628-5
