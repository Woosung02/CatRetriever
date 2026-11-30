# Data formats and calculation settings

## Inputs

| Input | Required content |
| --- | --- |
| Slab metadata CSV | `sample_name`, `chemical_system`; `hkl` for adsorption calculations in `query` mode |
| Slab NPZ | `slab_emb`: finite float array of shape `(N, 128)` or `(128,)` |
| MP metadata CSV | `mpid`, `chemical_system`; optional `formula` |
| MP NPZ | `<mpid>.npz`, containing `bulk_emb` with shape `(1, 128)` or `(128,)` |
| MatterGen structures | `<system>/generated_crystals.extxyz`; frame order must remain unchanged after embedding |
| MatterGen NPZ | `<system>/gen_00000.npz`, containing one `bulk_emb`; the number is the zero-based EXTXYZ frame index |
| Adsorption targets CSV | `source` (`mp` or `mattergen`), `bulk_id`; `h,k,l` or `hkl` in `query` mode |

Chemical systems use alphabetically sorted element symbols, for example `Fe-Ni`. Metadata systems are normalized before comparison. MatterGen directory names must use this canonical order. Legacy query names such as `sample_010` map to `slab_00010.npz`. Nested slab directories are supported by using relative `sample_name` paths in the CSV.

Valid Miller indices include `(1,1,1)`, `1 1 1`, `111`, and `(2,2,-1)`. Unknown values and `(0,0,0)` are reported in `invalid_hkl.csv`. Targets with missing query indices retain blank `h,k,l` fields and can be evaluated in `default5` or `custom` mode. `query` mode requires valid indices for every target and reports missing values before starting calculations.

## Retrieval and selection

`retrieve.py` produces one row per `(sample_id, query_idx)`. It reports MP and MatterGen top-k candidates separately and the best candidate across both sources. Missing candidates have blank IDs and scores, rather than a fabricated score. Equal cross-source scores favor MP.

`select_targets.py` uses a configurable threshold for both sources, defaulting to 0.84 as used in the study. This selects calculation targets without modifying the numerical scores saved by `retrieve.py`:

| Output | Contents |
| --- | --- |
| `mp_targets.csv` | MP top-1 score >= threshold |
| `mattergen_targets.csv` | MatterGen top-1 score >= threshold |
| `low_score.csv` | MP top-1 score < threshold, or no finite MP score |
| `low_score_systems.txt` | Unique chemical systems in `low_score.csv` |
| `invalid_hkl.csv` | Queries whose metadata has no valid Miller index |

Each source is selected independently. A query may therefore select both sources. `invalid_hkl.csv` is a diagnostic list and may overlap with the target or low-score lists. Use separate output directories for initial and expanded selection results.

## Embeddings

Training uses the precomputed MP bulk–slab pairs from Releases, indexed by material ID. `embed_slabs.py` is a general bare-slab embedding script; the discovery example applies it to CatGPT-generated test queries and writes them to `outputs/catgpt_embeddings/`. `retrieve.py` passes those query embeddings through the trained projector without updating its weights. CatGPT query embeddings are not inputs to `train.py` in this workflow.

Both embedding scripts use `uma-s-1p1` with `task_name="oc20"`, scalar (`l=0`) node features, and mean pooling over atoms. They preserve the supplied cell, use periodic boundary conditions in all directions, and do not relax or add vacuum to the input structures. Do not substitute an OMat-task embedding for these OC20 embeddings.

## Adsorption calculations

`adsorption_energy.py` uses the same slab generation, site enumeration, deduplication, relaxation, and energy calculation for MP and MatterGen bulks. Only structure loading differs. Pass one mixed-source CSV or several files after `--targets`; repeated bulk/facet pairs are calculated once across all inputs.

| Mode | Facets to calculate |
| --- | --- |
| `--hkl_mode default5` | (100), (110), (111), (210), and (221) for every bulk |
| `--hkl_mode query` (default) | Query `h,k,l` or `hkl` from each target row; the union is used when several queries retrieve the same bulk |
| `--hkl_mode custom --hkls "1,0,0" "1,1,1" "2,2,-1"` | User-specified facets for every bulk; query HKLs are not required |

`specified` remains an alias for `query`. `--hkls` is required only in `custom` mode. For a negative first index, use parentheses, for example `--hkls "(-1,1,1)"`. All modes enumerate every slab termination for the chosen facets unless `--max_slabs_per_hkl` limits them. See the [combined MP/MatterGen example](discovery.md#adsorption-modes).

The default settings retain the supplied workflow: `*N`, seed 22, heuristic sites plus 100 random sites per slab, all slab terminations per Miller index, ASE QuasiNewton relaxation with `fmax=0.05` eV/Å and up to 200 steps. Graph deduplication retains the original index-aware node matching, weighted radius 1, local two-hop construction, and periodic grid `(2,2,0)`. Adsorbates are identified by ASE tag 2, so nitrogen in a nitride substrate is not mistaken for an adsorbate.

Adsorption energies use `E_ads = E_adslab - E_slab - sum(E_ref)` with the supplied OC20 reference constants (eV): H = -3.477, N = -8.083, O = -7.204, C = -7.282. These follow the [FAIRChem reference scheme](https://github.com/facebookresearch/fairchem/blob/main/docs/uma_tutorials/uma_tutorial.md). The output does not apply thermal/free-energy corrections or post-relaxation desorption/reconstruction filters.

Each bulk directory contains `energies.csv`, `slabs.csv`, `statistics.csv`, and a `distribution.png` when energies are available. Energies are flushed after each completed site. The run root contains `config.json` and `errors.json`; calculation failures produce a nonzero exit code while retaining successful results. An unconverged relaxation is recorded with a false convergence flag and is included in the distribution, as in the supplied calculation workflow.

Use `python -m scripts.<script> --help` for scripts in `scripts/`, and `python train.py --help` or `python retrieve.py --help` for the root scripts. Tests for data handling run with `python -m unittest discover -s tests -v`; model tests require PyTorch. GPU embedding, MatterGen generation, and relaxation require their external models and environments.
