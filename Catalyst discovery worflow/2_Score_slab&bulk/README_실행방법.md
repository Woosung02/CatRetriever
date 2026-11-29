# CL Retrieval Pipeline

This folder contains cleaned scripts for using an already-trained bulk-surface contrastive learning checkpoint.

## Files

- `models.py`  
  Defines `Projector`. The architecture must match the checkpoint.

- `retrieval_utils.py`  
  Shared loaders and scoring functions.

- `score_mp_only.py`  
  Scores query slab embeddings against the MP bulk embedding DB only, restricted to the same chemical system.

- `select_low_score_targets.py`  
  Selects query rows whose MP top-1 score is below a threshold. This produces target sample IDs and target systems for MatterGen follow-up.

- `score_mp_vs_mattergen.py`  
  Compares MP candidates and MatterGen-generated candidates for the same query slabs.

## Step 1. MP-only score

```bash
python score_mp_only.py \
  --sample_npz_dir /path/to/sample_npz \
  --sample_system_csv /path/to/sample_system.csv \
  --bulk_npz_dir /path/to/mp_bulk_npz \
  --bulk_system_csv /path/to/mp_bulk_system.csv \
  --ckpt_path /path/to/best.pt \
  --out_csv outputs/mp_only_scores.csv \
  --topk 3 \
  --device auto
```

Output columns include:

```text
sample_id, npz_sample_id, query_idx, sample_system, n_mp_candidates,
mp_top1_id, mp_top1_score, mp_top2_id, mp_top2_score, ...
```

## Step 2. Select low-score targets

```bash
python select_low_score_targets.py \
  --mp_score_csv outputs/mp_only_scores.csv \
  --threshold 0.8 \
  --out_csv outputs/low_score_targets.csv \
  --out_sample_txt outputs/low_score_sample_ids.txt \
  --out_system_txt outputs/low_score_systems.txt
```

Use `low_score_systems.txt` to decide which chemical systems to generate with MatterGen.

## Step 3. After MatterGen generation and embedding, compare MP vs MatterGen

```bash
python score_mp_vs_mattergen.py \
  --sample_npz_dir /path/to/sample_npz \
  --sample_system_csv /path/to/sample_system.csv \
  --bulk_npz_dir /path/to/mp_bulk_npz \
  --bulk_system_csv /path/to/mp_bulk_system.csv \
  --mattergen_npz_dir /path/to/mattergen_bulk_embedding_npz \
  --target_csv outputs/low_score_targets.csv \
  --ckpt_path /path/to/best.pt \
  --out_csv outputs/mp_vs_mattergen_scores.csv \
  --topk 3 \
  --mattergen_topk 3 \
  --device auto
```

The comparison output includes:

```text
mp_top1_score, mattergen_top1_score, best_source, best_score_delta_mg_minus_mp
```

`best_score_delta_mg_minus_mp > 0` means the best MatterGen candidate scored higher than the best MP candidate.

## Notes

- MatterGen generation itself is intentionally kept outside these scripts because it depends on the MatterGen environment, model path, batch size, and generated structure post-processing.
- These scripts assume all embeddings are 128-dimensional and compatible with the trained `Projector` checkpoint.
- `--device auto` uses CUDA if available, otherwise CPU.
