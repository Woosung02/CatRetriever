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

Use the pretrained [CatRetriever.pt](CatRetriever.pt) checkpoint for slab-to-bulk retrieval.


## Catalyst discovery workflow

Use [CatGPT](https://github.com/SeoinBack/CatGPT) to generate query structures, remove the adsorbates, and embed the bare slabs with [embed_slabs.py](embed_slabs.py). In this example, the resulting CatGPT embeddings are used only for testing and retrieval; training uses the precomputed MP bulk–slab embeddings provided in Releases.

Prepare query metadata following [catgpt_slabs.csv](examples/catgpt_slabs.csv). Obtain access to the [UMA models](https://huggingface.co/facebook/UMA) and run `hf auth login` before embedding.

```bash
python embed_slabs.py \
  --input_dir data/catgpt_slabs \
  --out_dir outputs/catgpt_embeddings

python retrieve.py \
  --slab_npz_dir outputs/catgpt_embeddings \
  --slab_metadata examples/catgpt_slabs.csv \
  --bulk_npz_dir data_MP_bulk_embed_oc20 \
  --out_csv outputs/retrieval.csv
```

Generative models can be used to expand the bulk search space. In this work, we used [MatterGen](https://github.com/microsoft/mattergen) to generate additional bulk candidates. Example scripts for generation and embedding are provided in [generate_bulks.py](generate_bulks.py) and [embed_bulks.py](embed_bulks.py). See the [expansion example](docs/discovery.md) for selection and retrieval commands.

Use [select_targets.py](select_targets.py) to select retrieved bulk candidates and [adsorption_energy.py](adsorption_energy.py) to calculate their adsorption-energy distributions. The same calculation script accepts MP and MatterGen targets, separately or together.

```bash
python select_targets.py \
  --scores outputs/retrieval.csv \
  --slab_metadata examples/catgpt_slabs.csv \
  --threshold 0.84

export MP_API_KEY="your_materials_project_api_key"
python adsorption_energy.py \
  --targets outputs/targets/mp_targets.csv \
  --hkl_mode query \
  --out_dir outputs/adsorption_mp
```

The default adsorbate is `*N`. Choose `default5` for (100), (110), (111), (210), and (221); `query` for the CatGPT query Miller indices; or `custom --hkls "1,0,0" "1,1,1"` for your own facets. The selection threshold defaults to the study value of 0.84 and can be changed; retrieval scores are saved independently of this cutoff. See [data formats and calculation settings](docs/data_formats.md).

The code used to identify duplicate adsorption configurations was adapted from [SurfGraph](https://gitlab.com/jgreeley-group/graph-theory-surfaces), as described by [Deshpande, Maxson, and Greeley (2020)](https://doi.org/10.1038/s41524-020-0345-2).


## Dataset

We obtained binary and ternary bulk structures from the Materials Project with formation energy < 0 eV/atom and energy above hull < 0.1 eV/atom. The released dataset contains 38,901 materials. Their Materials Project IDs (`mpid`), formulas, and chemical systems are provided in [MP_bulk.csv](data/MP_bulk.csv) in this repository.

We generated slabs from five surface orientations—(100), (110), (111), (210), and (221)—and used UMA-s-1p1 (OC20) to obtain 128-dimensional bulk and slab embeddings.

Download `bulk-embeddings.tar` and `slab-embeddings.tar` from [GitHub Releases](https://github.com/Woosung02/CatRetriever/releases) and extract them in the repository root. The archives contain paired embeddings for the same material IDs.

```bash
tar -xf bulk-embeddings.tar
tar -xf slab-embeddings.tar
```

## Training

Train a new CatRetriever model using the paired embeddings described in [Dataset](#dataset).

```bash
python train.py \
  --bulk_npz_dir data_MP_bulk_embed_oc20 \
  --slab_npz_dir data_MP_slab_embed \
  --out_dir outputs
```

The model with the highest validation R@1 is saved to `outputs/<run_directory>/ckpts/best.pt`. Use this checkpoint for retrieval with your newly trained model.

## Citation

Jungho Oh, Woosung Kim, Dong Hyeon Mok, Jonggeol Na, and Seoin Back (2026). *CatRetriever: Contrastive representation learning for slab-to-bulk retrieval in generative catalyst discovery*. Chemical Engineering Journal. [doi:10.1016/j.cej.2026.183775](https://doi.org/10.1016/j.cej.2026.183775)

**Development status:** The code and documentation are being organized for release. Detailed installation instructions, training commands, and runnable examples will be added progressively.

