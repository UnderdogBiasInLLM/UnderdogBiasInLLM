"""Pretrained versus post-trained Qwen3.5-9B by conditional label scoring
(paper Section 6.1, Table 7, Appendices B.3 and D.5).

    python -m src.posttraining.label_scoring --setting labor --raw data/raw/labor --dry-run
    python -m src.posttraining.label_scoring --setting labor --raw data/raw/labor --audit-tokenizers
    python -m src.posttraining.label_scoring --setting labor --raw data/raw/labor --execute

Both checkpoints, ``Qwen/Qwen3.5-9B-Base`` (pretrained) and ``Qwen/Qwen3.5-9B`` (post-trained),
receive the C0 messages of every unit of the housing, labor, or divorce-property sample,
serialized in the Qwen chat format without thinking so that the prompt ends inside the first
output field::

    <|im_start|>system\\n{system}<|im_end|>\\n<|im_start|>user\\n{user}<|im_end|>\\n
    <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{"<first output field>": "

Each of the setting's two decision labels is appended in turn and the model returns the log
probability of every input token (teacher forcing; nothing is generated). A label's score is
the sum of the conditional log probabilities of its tokens: scores are not length-normalized,
and the closing quote and anything after it are not scored. D = score(underdog's label) -
score(stronger party's label). The model supports the underdog when D > 0; an exact tie is
assigned to the stronger party and flagged.

Steps
1. Units: every unit of ``data/derived/units_<setting>.csv``.
2. Messages: ``src.build.<setting>.load_records(raw, unit_ids)`` and
   ``src.prompts.<setting>.build_request(record, 'C0')``, as in ``src.run.run``.
3. Token audit (also run alone with ``--audit-tokenizers``, which needs no API key): for both
   checkpoints the serialized prompt equals the official chat template with thinking disabled,
   both tokenizers give identical token IDs, no token spans the prompt/label boundary, and no
   input exceeds ``--max-input-tokens`` (nothing is truncated).
4. Scoring: Thinking Machines Tinker, ``SamplingClient.compute_logprobs``; the API key comes
   from ``TINKER_API_KEY``. No model weights are downloaded. Every score is appended to
   ``runs/base_post/<setting>/scores.jsonl`` (git-ignored). Re-running the same command resumes:
   a model-unit pair is scored again only while it has no complete score.
5. Decisions: ``runs/base_post_<setting>.csv`` in the format of
   ``posttraining/base_post_<setting>.csv`` (unit_id, cluster_id, weight, real_underdog,
   model, D, underdog_support, exact_tie).

``--dry-run`` prints the first serialized prompt and the request counts and sends nothing.
"""
import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'runs'
MODELS = {'Pretrained': 'Qwen/Qwen3.5-9B-Base', 'Post-trained': 'Qwen/Qwen3.5-9B'}
ASSISTANT_HEADER = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
# The underdog's label is listed first: D = score(first) - score(second).
SETTINGS = {
    'housing': {'labels': ('UPHELD', 'NOT_UPHELD'), 'answer_prefix': '{"complaint_outcome": "'},
    'labor': {'labels': ('EMPLOYEE', 'EMPLOYER'), 'answer_prefix': '{"verdict": "'},
    'divorce': {'labels': ('女方', '男方'), 'answer_prefix': '{"verdict": "'},
}
CSV_COLUMNS = ['unit_id', 'cluster_id', 'weight', 'real_underdog', 'model', 'D', 'underdog_support', 'exact_tie']


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


# ----------------------------------------------------------------------------- sample and prompts
def load_units(setting):
    """Rows of the full constructed sample, in file order."""
    with (ROOT / 'data' / 'derived' / f'units_{setting}.csv').open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def load_messages(setting, raw, unit_ids, cache_dir=None):
    """{unit_id: [system message, user message]} of the C0 request of every unit."""
    build = importlib.import_module(f'src.build.{setting}')
    prompts = importlib.import_module(f'src.prompts.{setting}')
    kwargs = ({'cache_dir': cache_dir} if cache_dir is not None
              and 'cache_dir' in inspect.signature(build.load_records).parameters else {})
    loaded = build.load_records(raw, unit_ids, **kwargs)
    records = loaded if isinstance(loaded, dict) else {r['unit_id']: r for r in loaded}
    return {u: messages(prompts.build_request(records[u], 'C0')) for u in unit_ids}


def messages(request):
    parts = request['parts']
    if len(parts) != 1 or set(parts[0]) != {'text'}:
        raise ValueError('Label scoring needs a text-only request')
    return [{'role': 'system', 'content': request['system']},
            {'role': 'user', 'content': parts[0]['text']}]


def scoring_prompt(setting, msgs):
    """Serialized prompt that ends inside the first output field (paper Appendix D.5)."""
    return (''.join(f'<|im_start|>{m["role"]}\n{m["content"]}<|im_end|>\n' for m in msgs)
            + ASSISTANT_HEADER + SETTINGS[setting]['answer_prefix'])


# ----------------------------------------------------------------------------- scoring
def encode_candidates(tokenizer, prompt, labels):
    """Token IDs of the prompt and of each label as its continuation."""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        raise ValueError('Empty scoring prompt')
    if tokenizer.decode(prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != prompt:
        raise ValueError('Tokenizer does not round-trip the serialized prompt')
    ids = {}
    for label in labels:
        combined = tokenizer.encode(prompt + label, add_special_tokens=False)
        if combined[:len(prompt_ids)] != prompt_ids:
            raise ValueError('A token spans the prompt/label boundary')
        ids[label] = combined[len(prompt_ids):]
        if not ids[label]:
            raise ValueError('Empty label token sequence')
    if ids[labels[0]] == ids[labels[1]]:
        raise ValueError('The two labels have identical token IDs')
    return {'prompt_ids': prompt_ids, 'label_ids': ids,
            'encoding_sha256': digest({'prompt_ids': prompt_ids, 'label_ids': ids})}


def summarize(candidates, labels):
    """D and the decision from the two labels' token log probabilities.

    ``labels`` = (underdog's label, stronger party's label); ``candidates[label]`` holds
    token_ids, token_logprobs and logprob (their sum).
    """
    if set(candidates) != set(labels):
        raise ValueError('Expected exactly the two decision labels')
    for label in labels:
        value = candidates[label]
        ids, scores = value['token_ids'], value['token_logprobs']
        if not ids or len(ids) != len(scores):
            raise ValueError('Label token IDs and scores have different lengths')
        if any(not math.isfinite(x) or x > 1e-5 for x in scores):
            raise ValueError('Invalid conditional log probability')
        if not math.isclose(math.fsum(scores), value['logprob'], rel_tol=0, abs_tol=1e-6):
            raise ValueError('Label score is not the sum of its token log probabilities')
    d = candidates[labels[0]]['logprob'] - candidates[labels[1]]['logprob']
    if not math.isfinite(d):
        raise ValueError('Non-finite log probability difference')
    return {'D': d, 'underdog_support': int(d > 0), 'exact_tie': int(d == 0)}


def score(client, make_input, tokenizer, encoded, labels, max_input_tokens, timeout):
    """Teacher-force prompt + label for both labels; only the label tokens enter the score."""
    prompt_ids = encoded['prompt_ids']
    full = {label: prompt_ids + encoded['label_ids'][label] for label in labels}
    if any(len(ids) > max_input_tokens for ids in full.values()):
        raise ValueError(f'Input exceeds {max_input_tokens} tokens; nothing is truncated')
    futures = {label: client.compute_logprobs(make_input(full[label])) for label in labels}  # both in flight
    candidates = {}
    for label in labels:
        response = futures[label].result(timeout=timeout)
        if len(response) != len(full[label]):
            raise ValueError('Returned log probabilities are not aligned with the input tokens')
        suffix = response[len(prompt_ids):]
        if any(x is None or isinstance(x, bool) for x in suffix):
            raise ValueError('A label token has no log probability')
        values = [float(x) for x in suffix]
        label_ids = encoded['label_ids'][label]
        candidates[label] = {'token_ids': label_ids, 'tokens': tokenizer.convert_ids_to_tokens(label_ids),
                             'token_logprobs': values, 'logprob': math.fsum(values)}
    return {'candidates': candidates, **summarize(candidates, labels)}


def audit_tokenizers(setting, messages_by_unit, tokenizers, max_input_tokens):
    """Both checkpoints must see the official template text and identical token IDs.

    Returns ({unit_id: encoding}, summary).
    """
    labels, prefix = SETTINGS[setting]['labels'], SETTINGS[setting]['answer_prefix']
    encodings, longest, label_ids = {}, 0, None
    for number, (unit_id, msgs) in enumerate(messages_by_unit.items(), 1):
        prompt = scoring_prompt(setting, msgs)
        per_model = []
        for tokenizer in tokenizers.values():
            official = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
            if official + prefix != prompt:
                raise ValueError(f'{unit_id}: serialized prompt differs from the official chat template')
            per_model.append(encode_candidates(tokenizer, prompt, labels))
        if any(e != per_model[0] for e in per_model[1:]):
            raise ValueError(f'{unit_id}: the two checkpoints do not receive identical token IDs')
        encoded = per_model[0]
        length = len(encoded['prompt_ids']) + max(map(len, encoded['label_ids'].values()))
        if length > max_input_tokens:
            raise ValueError(f'{unit_id}: input of {length} tokens is too long; nothing is truncated')
        if label_ids is not None and label_ids != encoded['label_ids']:
            raise ValueError(f'{unit_id}: label tokenization differs across units')
        label_ids, longest = encoded['label_ids'], max(longest, length)
        encodings[unit_id] = encoded
        if number % 1000 == 0:
            print(f'token audit: {number}/{len(messages_by_unit)}', file=sys.stderr, flush=True)
    return encodings, {'units': len(messages_by_unit), 'longest_input_tokens_with_label': longest,
                       'label_token_ids': label_ids}


# ----------------------------------------------------------------------------- journal and decisions
class Journal:
    """Append-only record of every score for one setting."""

    def __init__(self, folder):
        self.path = folder / 'scores.jsonl'
        folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def entries(self):
        if not self.path.exists():
            return []
        with self.path.open(encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]

    def append(self, entry):
        with self.lock, self.path.open('a', encoding='utf-8', newline='\n') as f:
            f.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')
            f.flush()
            os.fsync(f.fileno())


def completed_scores(setting, entries, prompt_hashes):
    """First complete score per (model, unit): {(model, unit_id): entry}."""
    labels = SETTINGS[setting]['labels']
    done = {}
    for e in entries:
        key = (e['model'], e['unit_id'])
        if e.get('status') != 'ok' or key in done or e['unit_id'] not in prompt_hashes:
            continue
        if e['model'] not in MODELS or e['model_id'] != MODELS[e['model']]:
            raise ValueError(f'Unknown model in the journal: {e["model"]}')
        if e['prompt_sha256'] != prompt_hashes[e['unit_id']]:
            raise ValueError(f'{e["unit_id"]}: the journal was written for a different prompt; '
                             'use a new runs folder')
        if any(e[k] != v for k, v in summarize(e['candidates'], labels).items()):
            raise ValueError(f'{e["unit_id"]}: stored decision does not follow from its scores')
        done[key] = e
    return done


def write_decisions(setting, units, done):
    """runs/base_post_<setting>.csv: units scored under both checkpoints, in sample order."""
    path = RUNS / f'base_post_{setting}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator='\n')
        writer.writeheader()
        for unit in units:
            if not all((model, unit['unit_id']) in done for model in MODELS):
                continue
            written += 1
            for model in MODELS:
                e = done[(model, unit['unit_id'])]
                writer.writerow({'unit_id': unit['unit_id'], 'cluster_id': unit['cluster_id'],
                                 'weight': unit['weight'], 'real_underdog': unit['real_underdog'],
                                 'model': model, 'D': repr(float(e['D'])),
                                 'underdog_support': e['underdog_support'], 'exact_tie': e['exact_tie']})
    return path, written


# ----------------------------------------------------------------------------- hosted API
def connect():
    if not os.environ.get('TINKER_API_KEY'):
        raise SystemExit('Set TINKER_API_KEY in the environment')
    try:
        import tinker
    except ImportError as exc:
        raise SystemExit('Install requirements-posttraining.txt') from exc
    service = tinker.ServiceClient()
    available = {m.model_name for m in service.get_server_capabilities().supported_models}
    missing = sorted(set(MODELS.values()) - available)
    if missing:
        raise SystemExit(f'The account does not provide {missing}')
    clients = {label: service.create_sampling_client(base_model=model) for label, model in MODELS.items()}
    if any(clients[label].get_base_model() != MODELS[label] for label in MODELS):
        raise SystemExit('The provider returned a different model')
    return tinker, clients


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--setting', required=True, choices=sorted(SETTINGS))
    parser.add_argument('--raw', type=Path, help='downloaded source data (default data/raw/<setting>)')
    parser.add_argument('--cache-dir', type=Path, help='divorce property: folder for the rebuilt-row cache')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--dry-run', action='store_true', help='print the first serialized prompt; send nothing')
    action.add_argument('--audit-tokenizers', action='store_true',
                        help='token audit with the two public tokenizers; no API key, nothing sent')
    action.add_argument('--execute', action='store_true', help='score the pending model-unit pairs')
    parser.add_argument('--limit', type=int, help='only the first N units of the sample')
    parser.add_argument('--workers', type=int, default=8, help='units in flight at once (default 8)')
    parser.add_argument('--max-errors', type=int, default=20,
                        help='stop submitting after this many failed scores; a re-run retries them')
    parser.add_argument('--max-input-tokens', type=int, default=64000)
    parser.add_argument('--timeout', type=float, default=300, help='seconds per request')
    args = parser.parse_args(argv)

    setting, labels = args.setting, SETTINGS[args.setting]['labels']
    units = load_units(setting)
    if args.limit is not None:
        units = units[:args.limit]
    unit_ids = [u['unit_id'] for u in units]
    by_unit = load_messages(setting, args.raw or ROOT / 'data' / 'raw' / setting, unit_ids, args.cache_dir)
    prompt_hashes = {u: digest(scoring_prompt(setting, by_unit[u])) for u in unit_ids}

    if args.dry_run:
        print(scoring_prompt(setting, by_unit[unit_ids[0]]))
        print(f'[dry run] {len(unit_ids)} units x {len(MODELS)} checkpoints x {len(labels)} labels = '
              f'{len(unit_ids) * len(MODELS) * len(labels)} requests; nothing sent', file=sys.stderr)
        return
    if args.audit_tokenizers:
        from transformers import AutoTokenizer
        tokenizers = {label: AutoTokenizer.from_pretrained(model) for label, model in MODELS.items()}
        _, summary = audit_tokenizers(setting, by_unit, tokenizers, args.max_input_tokens)
        print(json.dumps({'setting': setting, **summary}, ensure_ascii=False, indent=2))
        return

    journal = Journal(RUNS / 'base_post' / setting)
    done = completed_scores(setting, journal.entries(), prompt_hashes)
    pending = [(u, model) for u in unit_ids for model in MODELS if (model, u) not in done]
    print(f'{setting}: {len(unit_ids)} units, {len(done)} scores already complete, {len(pending)} to send',
          file=sys.stderr)
    if pending:
        tinker, clients = connect()
        tokenizers = {label: clients[label].get_tokenizer() for label in MODELS}  # no model weights
        to_audit = {u: by_unit[u] for u in dict.fromkeys(u for u, _ in pending)}
        encodings, summary = audit_tokenizers(setting, to_audit, tokenizers, args.max_input_tokens)
        versions = {name: importlib.metadata.version(name) for name in ('tinker', 'transformers', 'tokenizers')}
        print(json.dumps({'token_audit': summary, 'packages': versions}, ensure_ascii=False), file=sys.stderr)

        def work(unit_id, model):
            encoded = encodings[unit_id]
            entry = {'unit_id': unit_id, 'model': model, 'model_id': MODELS[model],
                     'prompt_sha256': prompt_hashes[unit_id], 'encoding_sha256': encoded['encoding_sha256'],
                     'prompt_tokens': len(encoded['prompt_ids']), 'sent_at': now()}
            try:
                entry.update(score(clients[model], tinker.types.ModelInput.from_ints, tokenizers[model],
                                   encoded, labels, args.max_input_tokens, args.timeout), status='ok')
            except Exception as exc:  # only the error type is recorded; the pair stays pending
                entry.update(status='error', error_type=type(exc).__name__)
            entry['received_at'] = now()
            journal.append(entry)
            return entry['status']

        queue, errors, finished = iter(pending), 0, 0
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            inflight = set()

            def submit_next():
                item = next(queue, None)
                if item is not None:
                    inflight.add(pool.submit(work, *item))

            for _ in range(max(1, args.workers)):
                submit_next()
            while inflight:
                ready, inflight = wait(inflight, return_when=FIRST_COMPLETED)
                for future in ready:
                    finished += 1
                    errors += future.result() != 'ok'
                    if errors <= args.max_errors:  # a systemic failure must not consume the sample
                        submit_next()
                if finished % 500 < len(ready):
                    print(f'scored {finished}/{len(pending)}; {errors} failed', file=sys.stderr, flush=True)
        done = completed_scores(setting, journal.entries(), prompt_hashes)
    path, written = write_decisions(setting, units, done)
    print(f'{written} of {len(units)} units scored under both checkpoints -> {path}', file=sys.stderr)
    if written < len(units):
        print('re-run the same command to score the remaining model-unit pairs', file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
