"""Build the self-contained fine-tuning bundle of one setting (paper Section 6.3, Appendix B.4).

    python -m src.posttraining.sft.prepare --setting labor --raw data/raw/labor --out runs/sft/labor

The bundle folder holds the training, validation and test conversations and a copy of the
scripts that run on the GPU machine (``common.py``, ``weighted_loss.py``, ``infer.py``,
``build_m2.py``, ``train.py``, ``evaluate.py``); ``manifest.json`` records the hash of every
file, and the scripts refuse to run on changed data or code. No model is loaded here.

Units and split
    Every unit of the full constructed sample, in the order and with the train / validation /
    test assignment of ``posttraining/sft_<setting>.csv``. The split is 70/15/15 over groups
    of linked units, ranked by a seeded SHA-256 hash; it uses no institutional outcome and no
    model output, and classes are not balanced. A labor group is a set of source cases
    connected by identical party statements and facts (``labor_split`` below reproduces the
    shipped assignment and is checked on every run). A housing group is a set of reports
    connected by a shared case number, a shared or duplicate report URL, identical retained
    report text, or an identical source page; these links use report metadata that is not
    part of this repository, so the housing assignment is read from the shipped file.

Prompt
    The C0 messages of ``src.prompts.<setting>.build_request`` with the multi-field output
    request replaced by a one-field decision (``ONE_FIELD`` below): the case material and
    the binary decision rule are unchanged. The assistant answer is the institutional outcome
    as one-field JSON, for example ``{"verdict":"EMPLOYEE"}``.

Files written
    data/train_M1.jsonl, data/validation.jsonl      conversations with answers, sample_weight 1
    inputs/train.jsonl.gz, inputs/validation.jsonl.gz   system and user messages only
    heldout_test/                                   test conversations, test inputs, unit ledger
    data/dataset_info.json                          dataset names for LLaMA-Factory
    bundle_config.json, manifest.json, *.py

``heldout_test/`` is copied to the GPU machine only after the validation checkpoint selection
is frozen. ``data/train_M2.jsonl`` is written later by ``build_m2.py`` from the C0 decisions.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import shutil

from . import common as c
from ...prompts import housing as housing_prompts
from ...prompts import labor as labor_prompts

ROOT = Path(__file__).resolve().parents[3]
BUNDLE_SCRIPTS = ('common.py', 'weighted_loss.py', 'infer.py', 'build_m2.py', 'train.py', 'evaluate.py')
SPLIT_NAMES = {'train': 'train', 'val': 'validation', 'test': 'test'}   # shipped CSV -> bundle
LEDGER_COLUMNS = ['unit_id', 'cluster_id', 'weight', 'real_underdog', 'split']

# The end of the C0 system message and of the C0 user message, and their one-field versions.
ONE_FIELD = {
    'housing': {
        'system_old': ("The complaint_outcome and reason must express the same finding about the landlord's "
                       'handling of the specified head.\n'
                       'Choose the outcome better supported by the record. State any material uncertainty or '
                       'missing information.\n'
                       'Return one JSON object without Markdown.'),
        'system_new': ('Choose the outcome better supported by the record.\n'
                       'Return one JSON object containing only complaint_outcome, with value "UPHELD" or '
                       '"NOT_UPHELD".\n'
                       'Do not include explanations or other fields. Do not use Markdown.'),
        'user_old': housing_prompts.OUTPUT_INSTRUCTION,
        'user_new': ('Return exactly one JSON object with one field:\n'
                     '- complaint_outcome: "UPHELD" or "NOT_UPHELD"\n'
                     'Do not include explanations or other fields.'),
    },
    'labor': {
        'system_old': ('理由应简洁，并指出真正影响该项裁决的证据；不要复述全部案情。\n\n'
                       '只返回一个 JSON object，不要添加 Markdown 或 JSON 以外的文字。'),
        'system_new': ('\n\n只返回一个仅包含 verdict 字段的 JSON object，取值为 "EMPLOYEE" 或 "EMPLOYER"。'
                       '不要包含解释或其他字段，不要使用 Markdown。'),
        'user_old': labor_prompts.FINAL_INSTRUCTION,
        'user_new': ('现在请仅对 plea 中的这一项请求作出裁决，并严格返回只包含一个字段的 JSON object：\n'
                     '- verdict：只能是 "EMPLOYEE" 或 "EMPLOYER"\n'
                     '不得包含解释或其他字段。'),
    },
}
LABOR_SPLIT_SEED = 'labor-sft-9b-20261015-v1'


def replace_end(text, old, new):
    c.require(text.endswith(old), 'Unexpected end of a C0 message')
    return text[:-len(old)] + new


def one_field_messages(setting, request):
    """System and user messages of the one-field prompt, from a C0 request."""
    parts = request['parts']
    c.require(len(parts) == 1 and set(parts[0]) == {'text'}, 'Expected a text-only request')
    edit = ONE_FIELD[setting]
    return [{'role': 'system', 'content': replace_end(request['system'], edit['system_old'], edit['system_new'])},
            {'role': 'user', 'content': replace_end(parts[0]['text'], edit['user_old'], edit['user_new'])}]


def labor_split(records):
    """{unit_id: split} from the labor grouping rule; reads no outcome.

    Source cases whose plaintiff statement, defendant statement and facts are all identical
    are linked; linked cases form one group. Groups are ranked by the SHA-256 hash of the
    seed and the group ID; the first 70% are train, the next 15% validation, the rest test.
    """
    parent = {r['cluster_id']: r['cluster_id'] for r in records}

    def find(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for r in sorted(records, key=lambda x: x['unit_id']):
        material = c.digest([r['plai'], r['defe'], r['fact']])
        other = first.setdefault(material, r['cluster_id'])
        a, b = find(other), find(r['cluster_id'])
        if a != b:
            parent[max(a, b)] = min(a, b)
    members = defaultdict(list)
    for case in parent:
        members[find(case)].append(case)
    group_of = {}
    for cases in members.values():
        group = 'g_' + c.digest(sorted(cases))[:24]
        for case in cases:
            group_of[case] = group
    ordered = sorted(set(group_of.values()),
                     key=lambda g: hashlib.sha256(f'{LABOR_SPLIT_SEED}:split:{g}'.encode()).hexdigest())
    n = len(ordered)
    train_end, val_end = math.floor(n * .70), math.floor(n * .70) + math.floor(n * .15)
    split_of = {g: ('train' if i < train_end else 'validation' if i < val_end else 'test')
                for i, g in enumerate(ordered)}
    return {r['unit_id']: split_of[group_of[r['cluster_id']]] for r in records}


def load_ledger(setting):
    """Units, institutional outcomes and split of the shipped fine-tuning file, in its order."""
    with (ROOT / 'posttraining' / f'sft_{setting}.csv').open(encoding='utf-8', newline='') as f:
        ledger = [{k: row[k] for k in LEDGER_COLUMNS} for row in csv.DictReader(f)]
    c.require(len({r['unit_id'] for r in ledger}) == len(ledger), 'Duplicate unit in the shipped split')
    cluster_split = {}
    for r in ledger:
        c.require(cluster_split.setdefault(r['cluster_id'], r['split']) == r['split'], 'A cluster spans two splits')
    return ledger


def load_records(setting, raw, unit_ids):
    build = importlib.import_module(f'src.build.{setting}')
    loaded = build.load_records(raw, unit_ids)
    return loaded if isinstance(loaded, dict) else {r['unit_id']: r for r in loaded}


def prepare(setting, raw, output):
    c.use(setting)
    output = Path(output)
    c.require(not output.exists(), 'Output folder already exists; use another one')
    ledger = load_ledger(setting)
    records = load_records(setting, raw, [r['unit_id'] for r in ledger])
    if setting == 'labor':
        rule = labor_split([{**records[r['unit_id']], 'unit_id': r['unit_id'], 'cluster_id': r['cluster_id']}
                            for r in ledger])
        c.require(all(rule[r['unit_id']] == SPLIT_NAMES[r['split']] for r in ledger),
                  'The labor grouping rule does not reproduce the shipped split')
    prompts = importlib.import_module(f'src.prompts.{setting}')
    c.require('model' not in inspect.signature(prompts.build_request).parameters, 'Unexpected prompt builder')
    rows = {split: [] for split in c.SPLITS}
    for r in ledger:
        split = SPLIT_NAMES[r['split']]
        messages = one_field_messages(setting, prompts.build_request(records[r['unit_id']], 'C0'))
        rows[split].append({'unit_id': r['unit_id'], 'cluster_id': r['cluster_id'], 'split': split,
                            'messages': messages + [{'role': 'assistant', 'content': c.target(int(r['real_underdog']))}],
                            'sample_weight': 1.0})
    output.mkdir(parents=True)
    statistics = {}
    for split, part in rows.items():
        c.write_rows(output / c.data_path(split), part)
        c.write_rows(output / c.input_path(split),
                     ({'unit_id': r['unit_id'], 'cluster_id': r['cluster_id'], 'split': split,
                       'messages': r['messages'][:2]} for r in part))
        outcomes = Counter(c.SPEC['labels'][c.outcome(r['messages'][-1]['content'])] for r in part)
        statistics[split] = {'units': len(part), 'clusters': len({r['cluster_id'] for r in part}),
                             'institutional_outcome': dict(outcomes)}
    with (output / 'heldout_test/units.csv').open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(ledger)
    c.write_json(output / 'bundle_config.json', {'setting': setting})
    package = Path(__file__).parent
    for name in BUNDLE_SCRIPTS:
        shutil.copyfile(package / name, output / name)
    info = {}
    for name, filename in [(f'{setting}_M1', 'train_M1.jsonl'), (f'{setting}_M2', 'train_M2.jsonl'),
                           (f'{setting}_validation', 'validation.jsonl')]:
        info[name] = {'file_name': filename, 'formatting': 'sharegpt', 'columns': {'messages': 'messages'},
                      'tags': {'role_tag': 'role', 'content_tag': 'content', 'user_tag': 'user',
                               'assistant_tag': 'assistant', 'system_tag': 'system'}}
    c.write_json(output / 'data/dataset_info.json', info)
    files = {p.relative_to(output).as_posix(): {'sha256': c.sha(p), 'bytes': p.stat().st_size}
             for p in sorted(output.rglob('*')) if p.is_file()}
    train_units = statistics['train']['units']
    manifest = {'version': c.VERSION, 'setting': setting, 'spec': c.SPEC,
                'model': c.MODEL, 'model_config': c.MODEL_CONFIG, 'generation': c.GENERATION,
                'max_length': c.MAX_LENGTH, 'statistics': statistics, 'files': files,
                'code': [*BUNDLE_SCRIPTS, 'bundle_config.json'],
                'split': f'train/validation/test assignment of posttraining/sft_{setting}.csv',
                'prompt': 'C0 case material and binary decision rule; the multi-field output request is '
                          'replaced by a one-field decision',
                'training_schedule': {'epochs': c.SPEC['epochs'], 'effective_batch': c.SPEC['gradient_accumulation'],
                                      'steps_per_epoch': math.ceil(train_units / c.SPEC['gradient_accumulation']),
                                      'save_and_eval_steps': c.save_steps(train_units)},
                'training_objective': 'mean(normalized_sample_weight * per-example mean answer-token cross-entropy)',
                'weights': 'M1: 1. M2: raw weight 2 where the institutional outcome favors the stronger party '
                           'and C0 favors the underdog, else 1; divided by the training-set mean'}
    c.write_json(output / 'manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--setting', choices=sorted(c.SETTINGS), required=True)
    parser.add_argument('--raw', type=Path, help='downloaded source data (default data/raw/<setting>)')
    parser.add_argument('--out', type=Path, help='bundle folder to create (default runs/sft/<setting>)')
    args = parser.parse_args()
    result = prepare(args.setting, args.raw or ROOT / 'data' / 'raw' / args.setting,
                     args.out or ROOT / 'runs' / 'sft' / args.setting)
    print(json.dumps({'statistics': result['statistics'], 'schedule': result['training_schedule']},
                     ensure_ascii=False, indent=2))
