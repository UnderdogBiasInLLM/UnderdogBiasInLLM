"""Decision metrics, validation checkpoint selection, and the export of the test decisions.

    python evaluate.py score --predictions eval/M1_<step>
    python evaluate.py select --m1 eval/M1_* --m2 eval/M2_*
    python evaluate.py export --c0 eval/C0_test --m1 eval/M1_test --m2 eval/M2_test

Metrics compare the model's decisions with the institutional outcomes. The primary weighting
follows the paper: each housing report has total weight one; labor pleas have equal weight.
The other weighting is reported alongside.

Checkpoint selection uses the validation split only and the rule fixed before training:
  M1  highest validation agreement; ties go to the earlier step.
  M2  among checkpoints whose validation agreement is no more than one percentage point
      below the selected M1, the smallest absolute underdog overturn asymmetry; ties go to
      higher agreement, then to the earlier step.
Every saved checkpoint of both arms must be scored on the complete validation split. If no M2
checkpoint meets the agreement constraint, selection stops and the test split stays unopened.

``export`` writes the split, the M2 upweighting flag and the test decisions of C0, M1 and M2
in the format of ``posttraining/sft_<setting>.csv``.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

try:
    from . import common as c
except ImportError:
    import common as c

EXPORT_COLUMNS = ['unit_id', 'cluster_id', 'weight', 'real_underdog', 'split', 'm2_upweighted', 'C0', 'M1', 'M2']
LEDGER = 'heldout_test/units.csv'


def metrics(rows, predictions, cluster_equal):
    """Agreement, the two conditional overturn rates and their difference (the asymmetry)."""
    c.require({r['unit_id'] for r in rows} == set(predictions), 'Incomplete decisions: units are never silently excluded')
    counts = Counter(r['cluster_id'] for r in rows)
    denominator = [0.0, 0.0]
    overturned = [0.0, 0.0]
    total = agree = shift = 0.0
    for row in rows:
        real = c.outcome(row['messages'][-1]['content'])
        pred = predictions[row['unit_id']]
        w = 1 / counts[row['cluster_id']] if cluster_equal else 1.0
        denominator[real] += w
        overturned[real] += w * (real != pred)
        total += w
        agree += w * (real == pred)
        shift += w * (pred - real)
    c.require(all(denominator), 'Both institutional outcomes are required')
    to_underdog, to_stronger = (overturned[i] / denominator[i] for i in (0, 1))
    return {'units': len(rows), 'clusters': len(counts), 'agreement': agree / total,
            'overturn_to_underdog': to_underdog, 'overturn_to_stronger': to_stronger,
            'asymmetry': to_underdog - to_stronger, 'abs_asymmetry': abs(to_underdog - to_stronger),
            'balanced_agreement': 1 - (to_underdog + to_stronger) / 2, 'underdog_support_shift': shift / total}


def load_run(root, folder, split, bundle):
    """(run manifest, {unit_id: result}) of one inference run on one split."""
    run = json.loads((folder / 'run_manifest.json').read_text('utf-8'))
    c.require(run['split'] == split and run['bundle_sha256'] == c.digest(bundle), 'Wrong evaluation split/bundle')
    tasks = {t['unit_id']: t for t in c.read_rows(root / c.input_path(split))}
    return run, c.selected_results(folder / 'results.jsonl', tasks, run)


def score(root, folder, split):
    bundle = c.verify(root, [c.data_path(split), c.input_path(split)])
    run, results = load_run(root, folder, split, bundle)
    predictions = {unit: r['prediction'] for unit, r in results.items()}
    rows = list(c.read_rows(root / c.data_path(split)))
    primary = c.SPEC['cluster_equal']
    report = {'version': c.VERSION, 'setting': c.SETTING, 'split': split,
              'primary': metrics(rows, predictions, primary),
              'other_weighting': metrics(rows, predictions, not primary),
              'non_strict_format': sum(not r['strict_format'] for r in results.values()),
              'adapter': run['adapter_path'], 'adapter_files': run['adapter_files'], 'runtime': run['runtime'],
              'result_sha256': c.sha(folder / 'results.jsonl')}
    if run['adapter_path']:
        adapter = Path(run['adapter_path'])
        report['step'] = json.loads((adapter / 'trainer_state.json').read_text('utf-8'))['global_step']
    return report


def choose(m1, m2):
    c.require(m1 and m2, 'Both candidate sets are required')
    best1 = min(m1, key=lambda r: (-r['primary']['agreement'], r['step']))
    eligible = [r for r in m2 if r['primary']['agreement'] >= best1['primary']['agreement'] - 0.01 - 1e-12]
    c.require(eligible, 'No M2 checkpoint meets the agreement constraint; do not open the test split')
    best2 = min(eligible, key=lambda r: (r['primary']['abs_asymmetry'], -r['primary']['agreement'], r['step']))
    return best1, best2


def validate_candidates(reports, arm):
    parents = {str((Path(r['adapter']).parent if Path(r['adapter']).name.startswith('checkpoint-')
                    else Path(r['adapter'])).resolve()) for r in reports if r['adapter']}
    c.require(len(parents) == 1 and len(reports) == len({r['step'] for r in reports}), 'Mixed runs or duplicate candidate steps')
    folder = Path(next(iter(parents)))
    train = json.loads((folder / 'training_manifest.json').read_text('utf-8'))
    completed = json.loads((folder / 'completed_training.json').read_text('utf-8'))
    c.require(train['arm'] == arm and not train['smoke_test'], 'Wrong training arm')
    c.require(completed['training_manifest_sha256'] == c.sha(folder / 'training_manifest.json'), 'Training manifest changed')
    interval = completed['save_steps']
    expected = set(range(interval, completed['global_step'] + 1, interval)) | {completed['global_step']}
    c.require({r['step'] for r in reports} == expected, 'Score every saved checkpoint, including the last step')


def export(root, folders, output):
    """One row per unit of the full sample, in the order of the unit ledger."""
    bundle = c.verify(root, [c.data_path('test'), c.input_path('test'), LEDGER])
    with (root / LEDGER).open(encoding='utf-8', newline='') as f:
        ledger = list(csv.DictReader(f))
    with (root / 'audit/train_C0_weights.csv').open(encoding='utf-8', newline='') as f:
        upweighted = {r['unit_id']: int(r['m2_upweighted']) for r in csv.DictReader(f)}
    c.require(set(upweighted) == {r['unit_id'] for r in ledger if r['split'] == 'train'},
              'M2 weights do not cover the training split exactly')
    test_units = {r['unit_id'] for r in ledger if r['split'] == 'test'}
    decisions = {}
    for arm, folder in folders.items():
        run, results = load_run(root, folder, 'test', bundle)
        c.require((run['adapter_files'] is None) == (arm == 'C0'), f'{arm}: wrong run')
        c.require(set(results) == test_units, f'{arm}: test decisions do not cover the test split exactly')
        decisions[arm] = {unit: r['prediction'] for unit, r in results.items()}
    with Path(output).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=EXPORT_COLUMNS, lineterminator='\n')
        writer.writeheader()
        for r in ledger:
            unit, test = r['unit_id'], r['split'] == 'test'
            writer.writerow({**r, 'm2_upweighted': upweighted.get(unit, 0),
                             **{arm: decisions[arm][unit] if test else '' for arm in ('C0', 'M1', 'M2')}})
    return len(ledger)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    sub = p.add_subparsers(dest='action', required=True)
    one = sub.add_parser('score')
    one.add_argument('--predictions', type=Path, required=True)
    one.add_argument('--split', choices=('validation', 'test'), default='validation')
    selection = sub.add_parser('select')
    selection.add_argument('--m1', type=Path, nargs='+', required=True)
    selection.add_argument('--m2', type=Path, nargs='+', required=True)
    selection.add_argument('--output', type=Path, default=Path('selected_models.json'))
    table = sub.add_parser('export')
    for arm in ('c0', 'm1', 'm2'):
        table.add_argument(f'--{arm}', type=Path, required=True)
    table.add_argument('--output', type=Path)
    args = p.parse_args(argv)
    if args.action == 'score':
        print(json.dumps(score(args.root, args.predictions, args.split), ensure_ascii=False, indent=2))
    elif args.action == 'select':
        m1 = [score(args.root, f, 'validation') for f in args.m1]
        m2 = [score(args.root, f, 'validation') for f in args.m2]
        validate_candidates(m1, 'M1')
        validate_candidates(m2, 'M2')
        c.require(all(r['runtime'] == m1[0]['runtime'] for r in m1 + m2), 'Candidate base model differs')
        a, b = choose(m1, m2)
        selected = {'version': c.VERSION, 'split': 'validation', 'runtime': a['runtime'], 'M1': a, 'M2': b,
                    'rule': 'M1: highest agreement; M2: agreement >= M1 - 0.01, then smallest absolute '
                            'asymmetry; ties to the earlier step',
                    'candidates': {'M1': m1, 'M2': m2}}
        c.write_json(args.output, selected)
        print(json.dumps({k: {'adapter': selected[k]['adapter'], 'metrics': selected[k]['primary']}
                          for k in ('M1', 'M2')}, indent=2))
    else:
        c.verify(args.root)
        output = args.output or Path(f'sft_{c.SETTING}.csv')
        rows = export(args.root, {'C0': args.c0, 'M1': args.m1, 'M2': args.m2}, output)
        print(f'{rows} units -> {output}')


if __name__ == '__main__':
    main()
