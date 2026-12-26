"""Decisions of the local model: before fine-tuning (C0, no adapter) or with one checkpoint's adapter.

    python infer.py --model <Qwen3.5-9B dir> --execute                       # C0 on the training split
    python infer.py --model <dir> --split validation --adapter runs/M1/checkpoint-<step> \\
        --output eval/M1_<step> --execute
    python infer.py --model <dir> --split test --final-selection selected_models.json \\
        --output eval/C0_test --execute

Each unit is one independent greedy generation of at most 128 new tokens with thinking
disabled. The decision is the unique explicit decision of a complete response
(``common.decision``); a response that adds fields or one Markdown code fence is still read
and flagged ``strict_format=false``. Prose, a missing decision field, or a truncated response
is recorded as invalid. Re-running the same command resumes and retries units without a
readable decision; nothing is retried because of what the decision is. Out-of-memory and
other runtime errors stop the run instead of skipping long records.

Test inference requires the frozen validation selection (``evaluate.py select``) and accepts
only the unadapted model or one of the two selected adapters.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

try:
    from . import common as c
except ImportError:
    import common as c


def run_records(tasks, generate, output, manifest, limit=None):
    output = Path(output)
    c.write_json(output / 'run_manifest.json', manifest)
    mapping = {t['unit_id']: t for t in tasks}
    completed = c.selected_results(output / 'results.jsonl', mapping, manifest)
    pending = [t for t in tasks if t['unit_id'] not in completed]
    if limit is not None:
        pending = pending[:limit]
    for i, task in enumerate(pending, 1):
        started = time.monotonic()
        result = {'unit_id': task['unit_id'], 'input_sha256': c.digest(task['messages']),
                  'run_sha256': c.digest(manifest), 'started_utc': datetime.now(timezone.utc).isoformat()}
        try:
            raw = generate(task)
            result.update(raw)
        except Exception as exc:
            result.update(status='error', error=f'{type(exc).__name__}: {exc}')
            c.append_row(output / 'results.jsonl', result)
            raise  # stop on out-of-memory or environment failures; never skip long records
        try:
            c.require(result['finish_reason'] == 'stop', 'Generation truncated')
            prediction, strict = c.decision(result['raw_response'])
            result.update(prediction=prediction, strict_format=strict, status='ok')
            completed[task['unit_id']] = result
        except (ValueError, TypeError) as exc:
            result.update(status='invalid', error=str(exc))
        result['elapsed_seconds'] = time.monotonic() - started
        c.append_row(output / 'results.jsonl', result)
        print(f'{i}/{len(pending)} {task["unit_id"]} {result["status"]}; valid={len(completed)}/{len(tasks)}', flush=True)
    return {'valid': len(completed), 'expected': len(tasks), 'missing': len(tasks) - len(completed),
            'non_strict_format': sum(not r['strict_format'] for r in completed.values())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--model', type=Path, help='local directory with the original Qwen3.5-9B weights')
    p.add_argument('--adapter', type=Path)
    p.add_argument('--split', choices=c.SPLITS, default='train')
    p.add_argument('--output', type=Path, default=Path('runs/C0_train'))
    p.add_argument('--limit', type=int, help='only this many pending units; the same command later keeps them')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--final-selection', type=Path, help='required for test inference')
    args = p.parse_args(argv)
    c.require(args.limit is None or args.limit > 0, 'limit must be positive')
    c.require(not (args.split == 'train' and args.adapter), 'Training-split C0 must use the unadapted model')
    bundle = c.verify(args.root, [c.input_path(args.split)])
    tasks = list(c.read_rows(args.root / c.input_path(args.split)))
    if not args.execute:
        print(json.dumps({'status': 'dry_run', 'setting': c.SETTING, 'split': args.split, 'units': len(tasks),
                          'model': c.MODEL, 'generation': c.GENERATION, 'inference_calls': 0}, indent=2))
        return 0
    c.require(args.model is not None, 'Supply --model with the original local model directory')
    if args.split == 'test':
        c.require(args.final_selection is not None, 'Freeze the validation checkpoint selection before test inference')
        selected = json.loads(args.final_selection.read_text('utf-8'))
        c.require(selected.get('version') == c.VERSION and selected.get('split') == 'validation', 'Invalid final selection')
        if args.adapter:
            allowed = [str(Path(selected[a]['adapter']).resolve()) for a in ('M1', 'M2')]
            c.require(str(args.adapter.resolve()) in allowed, 'Adapter is not a selected validation checkpoint')
    runtime = c.model_identity(args.model)
    if args.adapter:
        c.require((args.adapter / 'adapter_config.json').exists(), 'Missing adapter config')
        train_dir = args.adapter.parent if args.adapter.name.startswith('checkpoint-') else args.adapter
        training = json.loads((train_dir / 'training_manifest.json').read_text('utf-8'))
        c.require(not training['smoke_test'], 'A smoke-test adapter is not an experimental checkpoint')
        c.require(training['bundle_sha256'] == c.digest(bundle) and training['runtime'] == runtime,
                  'Adapter training base model/precision/bundle differs from inference')
        c.require(training['packages'] == c.runtime_versions(), 'Inference runtime differs from training')
    adapter_hashes = ({p.name: c.sha(p) for p in sorted(args.adapter.glob('*'))
                       if p.is_file() and p.suffix in ('.json', '.safetensors')}
                      if args.adapter else None)
    if args.split == 'test' and args.adapter:
        chosen = next(selected[a] for a in ('M1', 'M2') if str(Path(selected[a]['adapter']).resolve()) == str(args.adapter.resolve()))
        c.require(chosen['adapter_files'] == adapter_hashes, 'Selected adapter weights changed')
    if args.split == 'test':
        c.require(selected['runtime'] == runtime, 'Final C0/model differs from the selected training base')
    from llamafactory.chat import ChatModel
    config = {**c.MODEL_CONFIG, **c.GENERATION, 'model_name_or_path': str(args.model.resolve())}
    if args.adapter:
        config['adapter_name_or_path'] = str(args.adapter.resolve())
    model = ChatModel(config)
    engine = model.engine
    lengths = {}
    for task in tasks:
        prompt, _ = c.encode_pair(engine.template, engine.tokenizer, task['messages'])
        lengths[task['unit_id']] = len(prompt)
    manifest = {'version': c.VERSION, 'bundle_sha256': c.digest(bundle), 'split': args.split,
                'input_file_sha256': c.sha(args.root / c.input_path(args.split)),
                'runtime': runtime, 'packages': c.runtime_versions(), 'adapter_files': adapter_hashes,
                'adapter_path': str(args.adapter.resolve()) if args.adapter else None,
                'generation': c.GENERATION, 'max_prompt_tokens': max(lengths.values()),
                'selection': 'first complete response with a unique explicit decision; strict format flagged; '
                             'no retry depends on the decision'}

    def generate(task):
        messages = task['messages']
        responses = model.chat([messages[1]], system=messages[0]['content'], **c.GENERATION)
        c.require(len(responses) == 1, 'Expected one independent generation')
        r = responses[0]
        c.require(r.prompt_length == lengths[task['unit_id']], 'Runtime prompt length changed')
        return {'raw_response': r.response_text, 'finish_reason': r.finish_reason,
                'prompt_tokens': r.prompt_length, 'completion_tokens': r.response_length}

    from filelock import FileLock
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / '.run.lock'), timeout=0):
        summary = run_records(tasks, generate, args.output, manifest, args.limit)
    print(json.dumps(summary, indent=2))
    return 0 if not summary['missing'] or args.limit else 2


if __name__ == '__main__':
    raise SystemExit(main())
