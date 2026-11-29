# CatRetriever

CatRetriever ranks candidate bulk structures for a given surface slab by comparing slab and bulk embeddings in a shared space.

## Contents

- [Installation](#installation)
- [Pretrained model](#Pretrained-model)
- [Catalyst discovery workflow](#Catalyst-discovery-workflow)
- [Datasets](#datasets)
- [Training](#training)
- [Citation](#Citation)


## Installation

Create and activate the Conda environment.

```bash
conda env create -f env.yml
conda activate CatRetriever
```


## Pretrained model

Use the pretrained checkpoint with your slab query embeddings and the released bulk embeddings for slab-to-bulk retrieval. No retraining is required. [CatRetriever.pt](CatRetriever.pt) · [Bulk embeddings](https://github.com/Woosung02/CatRetriever/releases)



## Catalyst discovery workflow

This repository contains the full CatRetriever workflow, from embedding CatGPT-generated query slabs to retrieving candidate bulk structures and evaluating their adsorption-energy distributions. The pipeline consists of the following six components.



## Datasets

We obtained approximately 40,000 binary and ternary bulk structures from the Materials Project. All structures satisfy the following thermodynamic criteria:
- Formation energy < 0 eV/atom
- Energy above hull (`E_hull`) < 0.1 eV/atom

The GitHub Releases contain `MP_bulk.csv`: Metadata for each bulk structure, including its Materials Project ID (`mpid`), formula, and chemical system.

We generated slabs from each bulk across five surface orientations and used UMA-s-1p1 (OC20) to obtain a 128-dimensional embedding for each bulk and slab. 

The paired embeddings are available as `bulk-embeddings.tar` and `slab-embeddings.tar` in GitHub Releases.





## Training

To train a new CatRetriever model, download and extract `bulk-embeddings.tar` and `slab-embeddings.tar`. The two archives contain embeddings for the same 38,901 material IDs. [Download the embeddings](https://github.com/Woosung02/CatRetriever/releases) · [Bulk metadata](data/MP_bulk.csv)

```bash
tar -xf bulk-embeddings.tar
tar -xf slab-embeddings.tar

python train.py \
  --bulk_npz_dir data_MP_bulk_embed_oc20 \
  --slab_npz_dir data_MP_slab_embed \
  --out_dir outputs
```

The model with the highest validation R@1 is saved to `outputs/<run_directory>/ckpts/best.pt`. Use this checkpoint for retrieval with your newly trained model.


## Citation

Jungho Oh, Woosung Kim, Dong Hyeon Mok, Jonggeol Na, and Seoin Back (2026). *CatRetriever: Contrastive representation learning for slab-to-bulk retrieval in generative catalyst discovery*. Chemical Engineering Journal. [doi:10.1016/j.cej.2026.183775](https://doi.org/10.1016/j.cej.2026.183775)

**Development status:** The code and documentation are being organized for release. Detailed installation instructions, training commands, and runnable examples will be added progressively.

