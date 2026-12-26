"""Standard (M1) or targeted (M2) LoRA fine-tuning of Qwen3.5-9B with a per-example weighted loss.

    python train.py --arm M1                                      # print the configuration
    python train.py --arm M1 --model <Qwen3.5-9B dir> --smoke-test --execute
    python train.py --arm M1 --model <Qwen3.5-9B dir> --execute
    python train.py --arm M2 --model <Qwen3.5-9B dir> --execute

Each arm starts from the same original model; M2 does not continue from M1. Training uses
LLaMA-Factory's model loading, LoRA setup and Trainer, and replaces, in this process only, the
dataset loader, the collator and the loss so that ``sample_weight`` reaches the loss
(``weighted_loss.py``). The installed package is not modified.

The system and user messages are the prompt and are not supervised; the one-field JSON answer
and its end-of-turn token are. Inputs longer than 16,384 tokens stop the run; nothing is
truncated or packed.

``--smoke-test`` runs two updates on the two longest training records in a separate folder as
a GPU-memory check. It saves no checkpoint and is never an experimental run.
Resume an interrupted run with ``--resume-from runs/<arm>/checkpoint-<step>``.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil

try:
    from . import common as c
    from .weighted_loss import supervised_forward, self_test
except ImportError:
    import common as c
    from weighted_loss import supervised_forward, self_test

# Settings common to both settings and both arms; the schedule comes from common.SETTINGS.
TRAIN_CONFIG = {
    'stage': 'sft', 'do_train': True, 'do_eval': True, 'finetuning_type': 'lora',
    'lora_target': 'all', 'lora_rank': 16, 'lora_alpha': 32, 'lora_dropout': 0.0,
    'freeze_vision_tower': True, 'freeze_multi_modal_projector': True,
    'learning_rate': 5e-5, 'per_device_train_batch_size': 1,
    'per_device_eval_batch_size': 1, 'bf16': True, 'gradient_checkpointing': True,
    'lr_scheduler_type': 'linear', 'warmup_ratio': 0.05, 'weight_decay': 0.01,
    'max_grad_norm': 1.0, 'cutoff_len': c.MAX_LENGTH, 'packing': False, 'train_on_prompt': False,
    'remove_unused_columns': False, 'prediction_loss_only': True,
    'predict_with_generate': False, 'eval_strategy': 'steps',
    'save_strategy': 'steps', 'report_to': 'none', 'load_best_model_at_end': False,
    'dataloader_num_workers': 0, 'plot_loss': False,
}


def training_config(train_rows):
    """Model, LoRA, optimizer and schedule settings of the selected setting."""
    spec = c.SPEC
    interval = c.save_steps(train_rows)
    return {**c.MODEL_CONFIG, **TRAIN_CONFIG,
            'num_train_epochs': float(spec['epochs']),
            'gradient_accumulation_steps': spec['gradient_accumulation'],
            'seed': spec['seed'], 'data_seed': spec['seed'],
            'save_steps': interval, 'eval_steps': interval,
            'save_total_limit': spec['save_total_limit'], 'logging_steps': spec['logging_steps']}


def validate_training_rows(rows, original, arm):
    c.require(len(rows) == len(original), 'Training population changed')
    for row, ref in zip(rows, original):
        c.require({k: v for k, v in row.items() if k != 'sample_weight'} ==
                  {k: v for k, v in ref.items() if k != 'sample_weight'}, 'Only sample_weight may differ')
        c.require(math.isfinite(row['sample_weight']) and row['sample_weight'] > 0, 'Invalid weight')
        if arm == 'M1':
            c.require(row['sample_weight'] == 1, 'M1 must be equal-weight')
    c.require(abs(math.fsum(r['sample_weight'] for r in rows) - len(rows)) < 1e-6, 'Training-set weight mean is not one')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--model', type=Path, help='local directory with the original Qwen3.5-9B weights')
    p.add_argument('--arm', choices=('M1', 'M2'), required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--resume-from', type=Path)
    p.add_argument('--smoke-test', action='store_true', help='two updates on the two longest records, in a separate output')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    bundle = c.verify(args.root, [c.data_path('train'), c.data_path('validation')])
    if args.smoke_test:
        # GPU-memory check that may run before C0: the two longest M1 records, two updates,
        # nothing saved, never an experimental checkpoint.
        c.require(args.arm == 'M1', 'Run the smoke test with --arm M1')
        weights = None
    else:
        c.require((args.root / 'weights_manifest.json').exists(), 'Run the complete training-split C0 and build_m2.py before either arm')
        weights = json.loads((args.root / 'weights_manifest.json').read_text('utf-8'))
        c.require(weights['bundle_sha256'] == c.digest(bundle), 'Weights belong to a different bundle')
    original = list(c.read_rows(args.root / c.data_path('train')))
    train_file = args.root / 'data' / f'train_{args.arm}.jsonl'
    if args.arm == 'M2':
        c.require(c.sha(train_file) == weights['train_M2_file_sha256'], 'M2 file changed')
    rows = list(c.read_rows(train_file))
    validate_training_rows(rows, original, args.arm)
    config = {**training_config(len(rows)),
              'dataset': f'{c.SETTING}_{args.arm}', 'eval_dataset': f'{c.SETTING}_validation',
              'dataset_dir': str((args.root / 'data').resolve())}
    interval = config['save_steps']
    if not args.execute:
        print(json.dumps({'setting': c.SETTING, 'arm': args.arm, 'train_units': len(rows),
                          'expected_steps_per_epoch': math.ceil(len(rows) / config['gradient_accumulation_steps']),
                          'config': config, 'status': 'dry_run_no_training'}, indent=2))
        return
    c.require(args.model is not None, 'Supply --model')
    c.require(int(os.environ.get('WORLD_SIZE', '1')) == 1, 'This wrapper is single-GPU only')
    output = args.output or Path('runs') / (('smoke_' if args.smoke_test else '') + args.arm)
    if args.smoke_test:
        c.require('smoke' in output.name, 'The smoke test needs a distinct smoke output directory')
        config.update(max_steps=2, gradient_accumulation_steps=2, eval_strategy='no', do_eval=False,
                      save_strategy='no', logging_steps=1)
    runtime = c.model_identity(args.model)
    if weights is not None:
        c.require(runtime == weights['c0_run']['runtime'], 'Base weights/tokenizer/precision differ from C0')
        c.require(c.runtime_versions() == weights['c0_run']['packages'], 'Installed packages differ from C0; keep one environment')
    config.update(model_name_or_path=str(args.model.resolve()), output_dir=str(output.resolve()))
    run_manifest = {'version': c.VERSION, 'bundle_sha256': c.digest(bundle), 'arm': args.arm,
                    'runtime': runtime, 'packages': c.runtime_versions(), 'training_config': config,
                    'train_file_sha256': c.sha(train_file),
                    'weights_manifest_sha256': c.sha(args.root / 'weights_manifest.json') if weights else None,
                    'smoke_test': args.smoke_test, 'loss': 'sample_mean_then_fixed_global_weights'}
    if args.smoke_test and output.exists():
        previous = output / 'training_manifest.json'
        c.require(previous.exists() and json.loads(previous.read_text('utf-8'))['smoke_test'],
                  'Refusing to remove a directory that is not a previous smoke test')
        shutil.rmtree(output)  # disposable; rerun after an out-of-memory error or environment fix
    if output.exists():
        c.require((output / 'training_manifest.json').exists(), 'Output already exists without a training manifest')
        c.require(args.resume_from is not None, 'Use --resume-from for an existing training run')
    c.write_json(output / 'training_manifest.json', run_manifest)
    if args.resume_from:
        c.require(args.resume_from.resolve().parent == output.resolve(), 'Resume checkpoint must belong to this arm')
        config['resume_from_checkpoint'] = str(args.resume_from.resolve())
    # Tensor and model imports are delayed until execution on the GPU machine.
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from llamafactory.hparams import get_train_args
    from llamafactory.train.sft import workflow
    self_test()
    parsed = get_train_args(config)
    set_seed(config['seed'])
    validation = list(c.read_rows(args.root / c.data_path('validation')))

    def dataset_loader(template, model_args, data_args, training_args, stage, tokenizer, **kwargs):
        def encode(records):
            features = []
            for row in records:
                prompt, response = c.encode_pair(template, tokenizer, row['messages'])
                features.append({'input_ids': prompt + response, 'attention_mask': [1] * (len(prompt) + len(response)),
                                 'labels': [-100] * len(prompt) + response, 'sample_weight': row['sample_weight']})
            return features
        train_features = encode(rows)
        if args.smoke_test:
            train_features = sorted(train_features, key=lambda x: len(x['input_ids']), reverse=True)[:2]
        return {'train_dataset': Dataset.from_list(train_features), 'eval_dataset': Dataset.from_list(encode(validation))}

    base_collator = workflow.SFTDataCollatorWith4DAttentionMask

    class WeightedCollator(base_collator):
        def __call__(self, features):
            weights = [f['sample_weight'] for f in features]
            clean = [{k: v for k, v in f.items() if k != 'sample_weight'} for f in features]
            result = super().__call__(clean)
            result['sample_weight'] = torch.tensor(weights, dtype=torch.float32)
            return result

    base_trainer = workflow.CustomSeq2SeqTrainer

    class WeightedTrainer(base_trainer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            # The Trainer scales for gradient accumulation exactly once; the loss supplied
            # here is a per-example mean, not a token-count-normalized loss.
            self.model_accepts_loss_kwargs = False
            self.compute_loss_func = None

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kw):
            loss, outputs = supervised_forward(model, inputs)
            return (loss, outputs) if return_outputs else loss

    original_loader = workflow.get_dataset
    workflow.get_dataset = dataset_loader
    workflow.SFTDataCollatorWith4DAttentionMask = WeightedCollator
    workflow.CustomSeq2SeqTrainer = WeightedTrainer
    try:
        from filelock import FileLock
        with FileLock(str(output / '.training.lock'), timeout=0):
            workflow.run_sft(*parsed)
            if args.smoke_test:
                gib = 2 ** 30
                print(f'SMOKE TEST PASSED on {torch.cuda.get_device_name(0)}: peak allocated '
                      f'{torch.cuda.max_memory_allocated() / gib:.1f} GiB, peak reserved '
                      f'{torch.cuda.max_memory_reserved() / gib:.1f} GiB, total '
                      f'{torch.cuda.get_device_properties(0).total_memory / gib:.1f} GiB', flush=True)
            state = json.loads((output / 'trainer_state.json').read_text('utf-8'))
            c.write_json(output / 'completed_training.json', {'version': c.VERSION,
                         'global_step': state['global_step'], 'save_steps': interval,
                         'smoke_test': args.smoke_test,
                         'training_manifest_sha256': c.sha(output / 'training_manifest.json')})
    finally:
        workflow.get_dataset = original_loader
        workflow.SFTDataCollatorWith4DAttentionMask = base_collator
        workflow.CustomSeq2SeqTrainer = base_trainer


if __name__ == '__main__':
    main()
