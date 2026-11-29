# CatRetriever

CatRetriever ranks candidate bulk structures for a given surface slab by comparing slab and bulk embeddings in a shared space.

## Installation

Create and activate the Conda environment.

```bash
conda env create -f env.yml
conda activate CatRetriever
```

## Pretrained model

Use the pretrained checkpoint with your slab query embeddings and the released bulk embeddings for slab-to-bulk retrieval. No retraining is required. [CatRetriever.pt](CatRetriever.pt) · [Bulk embeddings](https://github.com/Woosung02/CatRetriever/releases)

## Catalyst discovery workflow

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
