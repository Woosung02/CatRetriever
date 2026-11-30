# MatterGen expansion example

Generative models can optionally expand the bulk search space. This example uses MatterGen, the model used in our study.

Run commands from the CatRetriever repository root. Generate the initial query slabs using the original [CatGPT](https://github.com/SeoinBack/CatGPT) repository. Use the [README](../README.md) commands to embed them and retrieve MP candidates first. Replace `data/catgpt_slabs.csv` with your own metadata.

## Select chemical systems

```bash
python -m scripts.select_targets \
  --scores outputs/retrieval.csv \
  --slab_metadata data/catgpt_slabs.csv \
  --threshold 0.84 \
  --out_dir outputs/targets
```

`low_score.csv` includes queries below the MP score threshold or without an MP candidate. `low_score_systems.txt` contains their unique chemical systems. The default threshold of 0.84 follows the study and can be changed. All retrieval scores remain available in `retrieval.csv`.

## Generate and embed bulks

Install [MatterGen](https://github.com/microsoft/mattergen) in its own environment. With that environment activated, run:

```bash
python -m scripts.generate_bulks \
  --systems_file outputs/targets/low_score_systems.txt \
  --energy_above_hull 0.1 \
  --out_dir outputs/mattergen
```

The wrapper invokes the upstream `mattergen-generate` executable with the `chemical_system_energy_above_hull` checkpoint. It does not bundle or modify MatterGen. The default generates 16 samples per system; use `--batch_size` and `--num_batches` to change this. The hull value is a generation condition, not a post-generation stability test. Use `--dry_run` to inspect commands without running generation.

Return to the CatRetriever environment:

```bash
conda activate CatRetriever
python -m scripts.embed_bulks \
  --input_dir outputs/mattergen \
  --out_dir outputs/mattergen_embeddings
```

The input layout is `<chemical-system>/generated_crystals.extxyz`. Each frame becomes `<chemical-system>/gen_XXXXX.npz`; do not reorder the structures after embedding.

## Retrieve and analyze generated candidates

```bash
python retrieve.py \
  --slab_npz_dir outputs/catgpt_embeddings \
  --slab_metadata data/catgpt_slabs.csv \
  --bulk_npz_dir data_MP_bulk_embed_oc20 \
  --mattergen_npz_dir outputs/mattergen_embeddings \
  --target_csv outputs/targets/low_score.csv \
  --out_csv outputs/retrieval_expanded.csv

python -m scripts.select_targets \
  --scores outputs/retrieval_expanded.csv \
  --slab_metadata data/catgpt_slabs.csv \
  --threshold 0.84 \
  --out_dir outputs/targets_expanded

python -m scripts.adsorption_energy \
  --targets outputs/targets_expanded/mattergen_targets.csv \
  --mattergen_dir outputs/mattergen \
  --hkl_mode query \
  --out_dir outputs/adsorption_mattergen
```

MP and MatterGen targets are selected independently by source-specific top-1 scores. The original MP target list remains in `outputs/targets/mp_targets.csv`. No Materials Project API key is needed for a MatterGen-only adsorption run.

## Adsorption modes

The same script can calculate both sources in one run:

```bash
export MP_API_KEY="your_materials_project_api_key"
python -m scripts.adsorption_energy \
  --targets outputs/targets/mp_targets.csv outputs/targets_expanded/mattergen_targets.csv \
  --mattergen_dir outputs/mattergen \
  --hkl_mode query \
  --out_dir outputs/adsorption_combined
```

Choose the facet mode for either source or a combined run:

| Options | Calculation |
| --- | --- |
| `--hkl_mode default5` | Enumerate (100), (110), (111), (210), and (221) |
| `--hkl_mode query` | Use the Miller indices of the CatGPT queries from the target CSVs |
| `--hkl_mode custom --hkls "1,0,0" "1,1,1" "2,2,-1"` | Enumerate these user-specified facets |

Use a new `--out_dir` for each run. `default5` and `custom` do not require query HKLs. Within a run, repeated bulk/facet pairs are calculated once. Each bulk directory saves individual adsorption energies, convergence flags, numerical distribution statistics, and a histogram.
