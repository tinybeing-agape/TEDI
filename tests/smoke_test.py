"""End-to-end smoke test for TEDI.py on a tiny synthetic dataset.

Builds random splits and review representations in a temporary directory,
runs all three training stages on CPU for a couple of epochs, and checks
that the script finishes and writes the three checkpoints. It only checks
that the pipeline runs; the numbers it prints are meaningless.

Usage:
    python3 tests/smoke_test.py
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(REPO_ROOT, 'TEDI.py')

NUM_USERS = 20
NUM_ITEMS = 15
REVIEW_DIM = 1024   # TEDI.py expects 1024-d user/item review representations
TARGET_DIM = 32     # passed as --dims


def make_split(rng, pairs):
    split = {}
    for user, item in pairs:
        rating = int(rng.integers(1, 6))
        split.setdefault(str(user), []).append([rating, int(item)])
    return split


def main():
    rng = np.random.default_rng(0)
    all_pairs = [(u, i) for u in range(NUM_USERS) for i in range(NUM_ITEMS)]
    order = rng.permutation(len(all_pairs))[:120]
    pairs = [all_pairs[k] for k in order]
    train, val, test = pairs[:80], pairs[80:100], pairs[100:]

    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for name, split in (('train', train), ('val', val), ('test', test)):
            paths[name] = os.path.join(tmp, f'{name}.json')
            with open(paths[name], 'w') as f:
                json.dump(make_split(rng, split), f)

        arrays = {
            'encoded_review': rng.standard_normal((len(pairs), TARGET_DIM)).astype(np.float32),
            'user_review': rng.standard_normal((NUM_USERS, REVIEW_DIM)).astype(np.float32),
            'item_review': rng.standard_normal((NUM_ITEMS, REVIEW_DIM)).astype(np.float32),
            'map_pair': np.array(pairs, dtype=np.int64),
        }
        for name, array in arrays.items():
            paths[name] = os.path.join(tmp, f'{name}.npy')
            np.save(paths[name], array)

        cmd = [
            sys.executable, SCRIPT,
            '--dataset', 'SMOKE', '--device', 'cpu',
            '--epochs', '2', '--early_stop', '1', '--batch', '16',
            '--dims', str(TARGET_DIM), '--emb_hidden', '16', '--hidden', '8',
            '--train_path', paths['train'], '--val_path', paths['val'], '--test_path', paths['test'],
            '--encoded_review', paths['encoded_review'], '--user_review', paths['user_review'],
            '--item_review', paths['item_review'], '--map_pair', paths['map_pair'],
        ]
        result = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
        print(result.stdout[-2000:])
        if result.returncode != 0:
            print(result.stderr[-4000:], file=sys.stderr)
            sys.exit('Smoke test failed: TEDI.py exited with an error')

        saved = os.listdir(os.path.join(tmp, 'saved_model', 'SMOKE'))
        for prefix in ('teacher_', 'distill_', 'student_'):
            if not any(name.startswith(prefix) for name in saved):
                sys.exit(f'Smoke test failed: no {prefix}* checkpoint in {saved}')
        if 'Test RMSE' not in result.stdout:
            sys.exit('Smoke test failed: test metrics were not printed')

    print('Smoke test passed.')


if __name__ == '__main__':
    main()
