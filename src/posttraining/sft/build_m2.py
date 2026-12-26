"""Targeted fine-tuning (M2) training weights from the complete training-split C0 decisions.

    python build_m2.py --c0 runs/C0_train

A training unit is upweighted when its institutional outcome favors the stronger party and
the model before fine-tuning (C0) favors the underdog: raw weight 2, otherwise 1. Weights are
divided by the training-set mean, so they sum to the number of training units. M2 differs
from standard fine-tuning (M1, all weights 1) only in ``sample_weight``: same units, same
order, same answers, no duplicated examples.

Writes ``data/train_M2.jsonl``, ``audit/train_C0_weights.csv`` and ``weights_manifest.json``.
Nothing is written unless every training unit has a readable C0 decision from the unadapted
local model.
"""
import argparse
import csv
import json
from pathlib import Path

try:
    from . import common as c
except ImportError:
    import common as c


def build(root, c0_dir):
    root, c0_dir = Path(root), Path(c0_dir)
    bundle = c.verify(root, [c.data_path('train'), c.input_path('train')])
    rows = list(c.read_rows(root / c.data_path('train')))
    tasks = {r['unit_id']: r for r in c.read_rows(root / c.input_path('train'))}
    run = json.loads((c0_dir / 'run_manifest.json').read_text('utf-8'))
    c.require(run['version'] == c.VERSION and run['split'] == 'train' and run['adapter_files'] is None,
              'Need the training-split C0 of the unadapted local model')
    c.require(run['bundle_sha256'] == c.digest(bundle), 'C0 belongs to a different bundle')
    selected = c.selected_results(c0_dir / 'results.jsonl', tasks, run)
    predictions = {unit: r['prediction'] for unit, r in selected.items()}
    raw, normalized = c.normalized_weights(rows, predictions)
    output = root / 'data/train_M2.jsonl'
    audit = []
    m2 = []
    for row, w, scaled in zip(rows, raw, normalized):
        unit = row['unit_id']
        m2.append({**row, 'sample_weight': scaled})
        audit.append({'unit_id': unit, 'cluster_id': row['cluster_id'],
                      'real_underdog': c.outcome(row['messages'][-1]['content']),
                      'C0': predictions[unit], 'C0_strict_format': selected[unit]['strict_format'],
                      'm2_upweighted': int(w == 2), 'raw_weight': w,
                      'normalized_weight': scaled, 'C0_result_sha256': c.digest(selected[unit])})
    description = {'version': c.VERSION, 'bundle_sha256': c.digest(bundle),
                   'c0_run': run, 'c0_log_sha256': c.sha(c0_dir / 'results.jsonl'),
                   'train_units': len(rows), 'upweighted_units': sum(w == 2 for w in raw),
                   'C0_non_strict_format': sum(not r['strict_format'] for r in selected.values()),
                   'raw_weight_mean': sum(raw) / len(raw), 'normalized_weight_sum': sum(normalized),
                   'objective': 'mean(normalized_weight * per-example mean answer-token cross-entropy)',
                   'training_rows_sha256': c.digest(m2)}
    if output.exists():
        c.require(list(c.read_rows(output)) == m2, 'Existing M2 file differs; use a separate bundle folder')
        c.require((root / 'weights_manifest.json').exists(), 'Incomplete previous export; inspect before reuse')
        old = json.loads((root / 'weights_manifest.json').read_text('utf-8'))
        c.require(old['training_rows_sha256'] == description['training_rows_sha256'], 'Weights changed')
        return old
    c.write_rows(output, m2)
    (root / 'audit').mkdir(exist_ok=True)
    with (root / 'audit/train_C0_weights.csv').open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(audit)
    description['train_M2_file_sha256'] = c.sha(output)
    c.write_json(root / 'weights_manifest.json', description)
    return description


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--c0', type=Path, default=Path('runs/C0_train'))
    args = p.parse_args()
    r = build(args.root, args.c0)
    print(json.dumps({k: r[k] for k in ('train_units', 'upweighted_units', 'C0_non_strict_format',
                                        'raw_weight_mean', 'normalized_weight_sum')}, indent=2))
