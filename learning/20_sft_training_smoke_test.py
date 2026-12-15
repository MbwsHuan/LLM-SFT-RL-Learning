"""Day 8 / section 11.1: token-weighted, single-GPU SFT smoke test.

Uses an independent file; does not modify prior experiments.
"""
import gc
import json
import math
import mmap
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = Path('~/Levi/models/Qwen2.5-0.5B-Instruct').expanduser()
TRAIN_PATH = Path('~/Levi/datasets/align_anything_zh/processed/filtered/train_filtered.jsonl').expanduser()
REPORT_PATH = Path('~/Levi/trl/runs/day8_sft_smoke_test.json').expanduser()

SEED = 42
MAX_LENGTH = 1024
MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
OPTIMIZER_STEPS = 2  # Only 16 examples, NOT a full epoch.
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


class IndexedJSONLDataset(Dataset):
    """Index byte offsets; JSON objects are decoded on demand."""

    def __init__(self, path):
        self.path = str(path)
        self.offsets = []
        with open(self.path, 'rb') as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        self._file = None
        self._map = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if self._map is None:
            self._file = open(self.path, 'rb')
            self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self._map.seek(self.offsets[index])
        item = json.loads(self._map.readline())
        ids = item['input_ids']
        labels = item['labels']
        mask = item['attention_mask']
        if not (len(ids) == len(labels) == len(mask)):
            raise ValueError(f'Inconsistent input/label/mask lengths at index {index}')
        if not 2 <= len(ids) <= MAX_LENGTH:
            raise ValueError(f'Invalid sequence length at index {index}: {len(ids)}')
        if any(m != 1 for m in mask):
            raise ValueError('Preprocessed item unexpectedly contains padding')
        valid = sum(x != -100 for x in labels[1:])
        if valid == 0:
            raise ValueError(f'No supervised tokens after causal shift at index {index}')
        return {'input_ids': ids, 'attention_mask': mask, 'labels': labels,
                'supervised_tokens': valid, 'dataset_index': index}

    def __del__(self):
        if getattr(self, '_map', None) is not None:
            self._map.close()
        if getattr(self, '_file', None) is not None:
            self._file.close()


def to_device(sample, device):
    return {key: torch.tensor([sample[key]], dtype=torch.long, device=device)
            for key in ('input_ids', 'attention_mask', 'labels')}


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires a CUDA GPU')
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device('cuda:0')

    print('=' * 66)
    print('Day 8 / 11.1 - Real-data Full-parameter SFT Smoke Test')
    print('=' * 66)
    print('GPU:', torch.cuda.get_device_name(0))
    print('PyTorch:', torch.__version__)
    print('Model path:', MODEL_PATH)
    print('Train path:', TRAIN_PATH)

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    print('Pad token ID:', tokenizer.pad_token_id)

    dataset = IndexedJSONLDataset(TRAIN_PATH)
    print('Train samples:', len(dataset))
    assert len(dataset) == 100939, f'Unexpected dataset count: {len(dataset)}'

    # The outer DataLoader supplies one *accumulation group* of eight records.
    # GPU sees only one record at a time (micro batch size 1).
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=GRADIENT_ACCUMULATION_STEPS,
                        shuffle=True, num_workers=0, collate_fn=lambda xs: xs,
                        generator=generator, drop_last=False)

    print('\n[1] Loading model in FP32')
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH), dtype=torch.float32, low_cpu_mem_usage=True
    ).to(device)
    model.train()
    model.config.use_cache = False
    print('Model parameters:', sum(p.numel() for p in model.parameters()))
    print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY, foreach=False)
    first_parameter = next(p for p in model.parameters() if p.requires_grad)
    initial_first_tensor = first_parameter.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    records = []

    print('\n[2] Smoke training: only', OPTIMIZER_STEPS, 'optimizer updates')
    run_start = time.perf_counter()
    for step_index, group in enumerate(loader, start=1):
        if step_index > OPTIMIZER_STEPS:
            break
        # IMPORTANT: token-weight the whole group, not an unweighted mean
        # of micro-batch mean losses, since answer lengths differ.
        group_tokens = sum(sample['supervised_tokens'] for sample in group)
        if group_tokens <= 0:
            raise RuntimeError('Empty supervision group')
        weighted_loss_sum = 0.0
        lengths = []
        token_counts = []
        sample_indices = []

        step_start = time.perf_counter()
        for sample in group:
            batch = to_device(sample, device)
            lengths.append(len(sample['input_ids']))
            token_counts.append(sample['supervised_tokens'])
            sample_indices.append(sample['dataset_index'])
            outputs = model(**batch, use_cache=False)
            micro_loss = outputs.loss
            if not torch.isfinite(micro_loss).item():
                raise RuntimeError(f'Non-finite loss at optimizer step {step_index}')
            weight = sample['supervised_tokens'] / group_tokens
            (micro_loss * weight).backward()
            weighted_loss_sum += micro_loss.detach().item() * weight
            del outputs, micro_loss, batch

        # Clip after accumulation, not before; then do exactly one update.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - step_start
        record = {
            'optimizer_step': step_index,
            'micro_batches': len(group),
            'sample_indices': sample_indices,
            'sequence_lengths': lengths,
            'supervised_tokens_per_sample': token_counts,
            'total_supervised_tokens': group_tokens,
            'token_weighted_loss': weighted_loss_sum,
            'grad_norm_before_clipping': float(grad_norm.item()),
            'step_seconds': elapsed,
            'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / (1024**3),
        }
        records.append(record)
        print(f"Step {step_index}/{OPTIMIZER_STEPS} | Samples={len(group)} | "
              f"SupervisedTokens={group_tokens} | Loss={weighted_loss_sum:.6f} | "
              f"GradNorm={grad_norm.item():.4f} | Time={elapsed:.2f}s | "
              f"Peak={record['peak_allocated_gib']:.3f} GiB")

    changed = bool(torch.any(first_parameter.detach() != initial_first_tensor).item())
    print('\n[3] Verification')
    print('Optimizer updates:', len(records))
    print('Parameter update:', 'SUCCESS' if changed else 'FAILED')
    print('Peak allocated: %.3f GiB' % (torch.cuda.max_memory_allocated(device) / (1024**3)))
    print('Elapsed total: %.2f s' % (time.perf_counter() - run_start))
    if not changed:
        raise RuntimeError('No parameter change detected')

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, 'w', encoding='utf-8') as handle:
        json.dump({
            'stage': '11.1', 'name': 'Full-parameter SFT smoke test',
            'model': str(MODEL_PATH), 'dataset': str(TRAIN_PATH),
            'gpu': torch.cuda.get_device_name(0),
            'dtype': 'float32', 'micro_batch_size': MICRO_BATCH_SIZE,
            'gradient_accumulation_steps': GRADIENT_ACCUMULATION_STEPS,
            'max_sequence_length': MAX_LENGTH, 'learning_rate': LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY, 'max_grad_norm': MAX_GRAD_NORM,
            'optimizer_updates': len(records), 'parameter_updated': changed,
            'steps': records,
        }, handle, ensure_ascii=False, indent=2)
    print('Report saved:', REPORT_PATH)
    print('Day 8 smoke test completed successfully!')

    del initial_first_tensor, optimizer, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
