# TEDI

Implementation of **"TEDI: Target-Review-based Knowledge Distillation for Accurate Rating Prediction"**.

TEDI transfers rating-relevant knowledge from a teacher using target reviews to a student using only historical reviews. At inference time, only the student is used.

## Requirements

Python 3, PyTorch, NumPy, pandas, and tqdm.

```bash
pip install -r requirements.txt
```

Install a PyTorch build that matches your CUDA version. The script uses `cuda:0` by default and falls back to CPU when CUDA is not available; choose another device with `--device`.

## Getting Started

### 1. Prepare the data

Extract `Data.zip`. It contains the train/validation/test splits as JSON files that map each user ID to a list of `[rating, item_id]` pairs.

The model also needs four precomputed NumPy arrays (loaded with `np.load`):

| Argument | Shape | Content |
| --- | --- | --- |
| `--user_review` | `[num_users, 1024]` | user representations from historical reviews |
| `--item_review` | `[num_items, 1024]` | item representations from historical reviews |
| `--encoded_review` | `[num_pairs, dims]` | encoded target reviews, `dims` matching `--dims` |
| `--map_pair` | `[num_pairs, 2]` | `(user_id, item_id)` for each row of `encoded_review` |

The number of rows in `user_review` and `item_review` sets the size of the user and item tables, so every ID in the splits must be smaller than those row counts.

### 2. Run training

```bash
python3 TEDI.py --dataset TG \
  --train_path Data/TG/train.json --val_path Data/TG/val.json --test_path Data/TG/test.json \
  --user_review path/to/user_review.npy --item_review path/to/item_review.npy \
  --encoded_review path/to/encoded_review.npy --map_pair path/to/map_pair.npy
```

The script runs teacher training, knowledge distillation, and final rating predictor training in sequence, then reports test MSE, RMSE, and MAE. Checkpoints are saved in `saved_model/<dataset>/` as `teacher_*.pt`, `distill_*.pt`, and `student_*.pt`; the directory is created automatically.

`--dataset` sets the output label only. Use `--seed` to change the random seed (default 10). For all options, run `python3 TEDI.py --help`.

### 3. Smoke test

To check that the pipeline runs end to end without the real data or a GPU:

```bash
python3 tests/smoke_test.py
```

It trains on a tiny random dataset for two epochs on CPU; the printed metrics are not meaningful.
