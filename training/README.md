# Super-Guesser Training

The Super-Guesser is a fine-tuned Qwen2.5-3B-Instruct model trained on text-only VQA data using LoRA.

## Prerequisites

```bash
pip install llamafactory
```

## Data Preparation

Convert ReXVQA public training set to LLaMA-Factory format:

```bash
python experiments/exp5_super_guesser/prepare_rexvqa_data.py --data-dir /path/to/rexvqa
```

## Training

```bash
python experiments/exp5_super_guesser/train.py
# or directly:
llamafactory-cli train experiments/exp5_super_guesser/train_config.yaml
```

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Base model | Qwen2.5-3B-Instruct |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Learning rate | 5e-5 |
| Epochs | 3 |
| Batch size | 32 (4 × 8 grad accum) |
| Scheduler | Cosine with 10% warmup |
| Precision | bfloat16 |

## Evaluation

```bash
python experiments/exp5_super_guesser/evaluate_rexvqa.py \
    --checkpoint experiments/exp5_super_guesser/checkpoints \
    --test-data /path/to/rexvqa/test.json
```
