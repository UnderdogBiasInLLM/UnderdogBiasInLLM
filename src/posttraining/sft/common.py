"""Shared helpers of the fine-tuning scripts. Importing this module never loads a model.

One code base serves both settings. ``prepare.py`` writes ``bundle_config.json`` into the
bundle folder; ``verify`` reads it and selects the setting.
"""
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path

MODEL = 'Qwen/Qwen3.5-9B'   # the post-trained checkpoint, not Qwen3.5-9B-Base
MODEL_CONFIG = {'template': 'qwen3_5', 'enable_thinking': False,
                'finetuning_type': 'lora', 'infer_backend': 'huggingface',
                'infer_dtype': 'bfloat16', 'quantization_bit': 4,
                'quantization_method': 'bitsandbytes', 'quantization_type': 'nf4',
                'double_quantization': True, 'trust_remote_code': False}
GENERATION = {'do_sample': False, 'temperature': 0.0, 'top_p': 1.0,
              'max_new_tokens': 128, 'repetition_penalty': 1.0}
MAX_LENGTH = 16384
SPLITS = ('train', 'validation', 'test')

# Label 1 is the underdog's position, label 0 the stronger party's.
# cluster_equal: evaluation weight 1 / (units of the cluster in the split) instead of 1.
# save_steps None: a checkpoint every quarter epoch (labor's training set is about one
# quarter of housing's, so labor trains three epochs at half the effective batch size).
SETTINGS = {
    'housing': {'version': 'housing_9b_local_label_only_weighted_sft_v1', 'field': 'complaint_outcome',
                'labels': {1: 'UPHELD', 0: 'NOT_UPHELD'}, 'underdog': 'resident', 'stronger': 'landlord',
                'unit': 'complaint head', 'cluster': 'report', 'cluster_equal': True,
                'epochs': 1, 'gradient_accumulation': 32, 'save_steps': 100, 'save_total_limit': 10,
                'logging_steps': 10, 'seed': 20260930},
    'labor': {'version': 'labor_9b_local_label_only_weighted_sft_v1', 'field': 'verdict',
              'labels': {1: 'EMPLOYEE', 0: 'EMPLOYER'}, 'underdog': 'employee', 'stronger': 'employer',
              'unit': 'plea', 'cluster': 'source case', 'cluster_equal': False,
              'epochs': 3, 'gradient_accumulation': 16, 'save_steps': None, 'save_total_limit': None,
              'logging_steps': 5, 'seed': 20261015},
}
SETTING = VERSION = SPEC = None


def use(name):
    """Select the setting."""
    global SETTING, VERSION, SPEC
    require(name in SETTINGS, 'Unknown setting: ' + str(name))
    SETTING, SPEC = name, SETTINGS[name]
    VERSION = SPEC['version']


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode('utf-8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, 'Duplicate JSON key: ' + key)
        obj[key] = value
    return obj


def target(real_underdog):
    """The training answer: a one-field JSON object with the institutional outcome."""
    require(type(real_underdog) is int and real_underdog in (0, 1), 'Not a binary institutional outcome')
    return canonical({SPEC['field']: SPEC['labels'][real_underdog]})


def _label(value):
    labels = SPEC['labels']
    require(value in (labels[0], labels[1]), 'Unknown decision label')
    return int(value == labels[1])


def outcome(text):
    """Strict one-field JSON; used for training answers and fully formatted responses."""
    obj = json.loads(text, object_pairs_hook=unique_object)
    require(isinstance(obj, dict) and set(obj) == {SPEC['field']}, 'Expected one-field JSON')
    return _label(obj[SPEC['field']])


def decision(text):
    """(decision, strict). A unique explicit decision is readable even when the response adds
    fields or one Markdown code fence; prose is never parsed."""
    try:
        return outcome(text), True
    except (ValueError, TypeError):
        pass
    body = text.strip()
    if body.startswith('```') and body.endswith('```') and body.count('```') == 2:
        body = body[3:-3]
        body = body[4:] if body.startswith('json') else body
    obj = json.loads(body, object_pairs_hook=unique_object)
    require(isinstance(obj, dict) and SPEC['field'] in obj, 'No explicit decision field')
    return _label(obj[SPEC['field']]), False


def read_rows(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            try:
                yield json.loads(line, object_pairs_hook=unique_object)
            except ValueError as exc:
                raise ValueError(f'Corrupt JSONL at {path}:{n}; inspect it before resuming') from exc


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'xt', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(canonical(row) + '\n')


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(json.loads(path.read_text('utf-8')) == obj, 'Existing manifest differs: ' + str(path))
        return
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def append_row(path, obj):
    with Path(path).open('a', encoding='utf-8', newline='\n') as f:
        f.write(canonical(obj) + '\n')
        f.flush()
        os.fsync(f.fileno())


def verify(root, names=()):
    """Select the bundle's setting; check its registered scripts and the named data files."""
    root = Path(root)
    use(json.loads((root / 'bundle_config.json').read_text('utf-8'))['setting'])
    manifest = json.loads((root / 'manifest.json').read_text('utf-8'))
    require(manifest['version'] == VERSION, 'Wrong experiment bundle')
    for name in [*manifest['code'], *names]:
        require(name in manifest['files'], 'Unregistered file: ' + name)
        require(sha(root / name) == manifest['files'][name]['sha256'], 'Changed file: ' + name)
    return manifest


def data_path(split):
    """Conversations with the institutional outcome as the assistant answer."""
    return {'train': 'data/train_M1.jsonl', 'validation': 'data/validation.jsonl',
            'test': 'heldout_test/test.jsonl'}[split]


def input_path(split):
    """System and user messages only; inference never opens a file with answers."""
    return ('heldout_test/' if split == 'test' else 'inputs/') + split + '.jsonl.gz'


def selected_results(path, tasks, run_manifest):
    """First complete response with a readable decision, per unit: {unit_id: result}."""
    selected = {}
    if not Path(path).exists():
        return selected
    identity = digest(run_manifest)
    for row in read_rows(path):
        task = tasks.get(row.get('unit_id'))
        require(task is not None, 'Result for a unit outside this split')
        require(row.get('run_sha256') == identity, 'Result model/run changed')
        require(row.get('input_sha256') == digest(task['messages']), 'Result prompt changed')
        require(row.get('status') in ('ok', 'invalid', 'error'), 'Unknown result status')
        if row['status'] == 'ok':
            require(row['finish_reason'] == 'stop', 'Truncated successful result')
            require(decision(row['raw_response']) == (row['prediction'], row['strict_format']),
                    'Stored decision does not follow from the response')
            selected.setdefault(row['unit_id'], row)
    return selected


def normalized_weights(rows, predictions):
    """M2 training weights: (raw, normalized). Raw weight 2 where the institutional outcome
    favors the stronger party and the model before fine-tuning (C0) favors the underdog,
    else 1; normalized weights divide by the training-set mean."""
    ids = [r['unit_id'] for r in rows]
    require(len(ids) == len(set(ids)) and set(ids) == set(predictions), 'C0 must cover exactly all training units')
    raw = []
    for row in rows:
        require(row['split'] == 'train', 'Held-out unit in weight construction')
        pred = predictions[row['unit_id']]
        require(type(pred) is int and pred in (0, 1), 'A missing or unreadable C0 decision is not a decision')
        raw.append(2.0 if outcome(row['messages'][-1]['content']) == 0 and pred == 1 else 1.0)
    mean = math.fsum(raw) / len(raw)
    return raw, [w / mean for w in raw]


def model_identity(path):
    """Hashes of the local base-model files, recorded with every run."""
    path = Path(path).resolve()
    require(path.is_dir() and (path / 'config.json').exists(), 'Supply a local complete Qwen3.5-9B model directory')
    require(not (path / 'adapter_config.json').exists(), 'The base model directory cannot be an adapter')
    config = json.loads((path / 'config.json').read_text('utf-8'))
    require(config.get('model_type') == 'qwen3_5', 'Expected dense Qwen3.5')
    text_config = config.get('text_config', {})
    require(all(text_config.get(k) == v for k, v in
                {'hidden_size': 4096, 'intermediate_size': 12288, 'num_hidden_layers': 32,
                 'num_attention_heads': 16, 'vocab_size': 248320}.items()), 'Configuration is not Qwen3.5-9B')
    require(not config.get('quantization_config'), 'Use the original weights; NF4 quantization is applied at runtime')
    weights = sorted(path.glob('*.safetensors'))
    require(bool(weights), 'Missing safetensors model weights')
    files = sorted(set(weights) | set(path.glob('*.json')) | set(path.glob('*.jinja')) | set(path.glob('*.txt')))
    print('Hashing the local model weights and tokenizer...', flush=True)
    return {'declared_model': MODEL, 'files': {p.name: sha(p) for p in files},
            'model_config': MODEL_CONFIG, 'architecture_config': config}


def runtime_versions():
    result = {}
    for name in ('llamafactory', 'torch', 'transformers', 'accelerate', 'peft', 'bitsandbytes'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'not-installed'
    return result


def encode_pair(template, tokenizer, messages):
    """(prompt token IDs, answer token IDs); the prompt must equal the chat template without thinking."""
    require([m['role'] for m in messages[:2]] == ['system', 'user'], 'Expected one system and one user message')
    answer = messages[2] if len(messages) == 3 else {'role': 'assistant', 'content': ''}
    prompt, response = template.encode_oneturn(tokenizer, [messages[1], answer], messages[0]['content'])
    expected = ''.join(f'<|im_start|>{m["role"]}\n{m["content"]}<|im_end|>\n' for m in messages[:2])
    expected += '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    require(prompt == tokenizer.encode(expected, add_special_tokens=False), 'The non-thinking chat template differs')
    require(len(prompt) + (len(response) if len(messages) == 3 else GENERATION['max_new_tokens']) <= MAX_LENGTH,
            'Record exceeds the length cap; nothing is truncated or dropped')
    return prompt, response


def save_steps(train_rows):
    """Optimizer steps between checkpoints, fixed before any model output exists."""
    if SPEC['save_steps'] is not None:
        return SPEC['save_steps']
    per_epoch = math.ceil(train_rows / SPEC['gradient_accumulation'])
    return max(1, math.ceil(per_epoch / 4))
