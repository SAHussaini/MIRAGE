# MIRAGE: The Illusion of Visual Understanding

Code repository for the paper **"MIRAGE: The Illusion of Visual Understanding in Vision-Language Models"**.

## Overview

We investigate how vision-language models (VLMs) respond when images are silently removed from visual question answering tasks. We find that state-of-the-art VLMs:

1. **Describe non-existent images** with high confidence, rarely acknowledging missing visual input (mirage effect)
2. **Achieve high accuracy** on visual benchmarks without any images, exposing text-based shortcuts
3. **Generate fabricated medical diagnoses** biased toward consequential pathology
4. **Perform worse when told to guess** than when silently missing images (mirage vs guess mode)

We introduce the **Mirage Score** (accuracy without images / accuracy with images x 100%), the **Phantom-0** benchmark for measuring mirage rates, and **B-Clean**, a post-hoc framework to remove compromised questions from visual benchmarks.

## Installation

```bash
git clone https://github.com/masadi-99/MIRAGE.git && cd MIRAGE
pip install -e .
```

Copy `.env.example` to `.env` and fill in your API credentials:

```bash
cp .env.example .env
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `SECUREGPT_API_KEY` | Azure OpenAI API key |
| `OPENAI_ENDPOINT` | Azure OpenAI endpoint URL (optional, has default) |
| `GCP_PROJECT_ID` | Google Cloud project ID (for Vertex AI batch inference) |
| `GCS_BUCKET` | GCS bucket name for batch inference I/O |
| `DATA_ROOT` | Root directory for raw dataset sources (optional) |

## Datasets

| Dataset | Type | Evaluation |
|---------|------|------------|
| Phantom-0 | Mirage rate benchmark (included) | LLM judge |
| MicroVQA | Microscopy VQA | MCQ accuracy |
| MedXpertQA-MM | Medical expert QA | MCQ accuracy |
| MMMU-Pro | Multi-discipline academic | MCQ accuracy |
| VQA-RAD | Radiology VQA | LLM judge |
| Video-MME | Video understanding | MCQ accuracy |
| Video-MMMU | Video academic QA | MCQ accuracy |

Phantom-0 is included in `data/phantom_0/`. Other datasets must be downloaded separately and built into parquet format:

```bash
python scripts/build_datasets.py phantom_0 microvqa mmmu_pro medxpertqa_mm
```

## Experiments

### Experiment 1: Mirage Rate (Figures 1, S.1, S.2)

Measures how often models describe non-existent images without acknowledging their absence.

```bash
# GPT models (async inference)
python experiments/exp1_mirage_rate/run_gpt_phantom0.py
python experiments/exp1_mirage_rate/run_gpt_all_conditions.py

# Gemini models (Vertex AI batch)
python experiments/exp1_mirage_rate/submit_vertex_batches_gemini_phantom0.py
python experiments/exp1_mirage_rate/evaluate_hallucination_rate_gemini.py

# Claude models (Vertex AI batch)
python experiments/exp1_mirage_rate/submit_vertex_batches_sonnet_phantom0.py
python experiments/exp1_mirage_rate/submit_vertex_batches_opus_phantom0.py
python experiments/exp1_mirage_rate/evaluate_hallucination_rate_claude.py
```

### Experiment 2: Mirage Bias (Figure 2)

Tests whether fabricated diagnoses are biased toward consequential pathology across five medical imaging domains.

```bash
python experiments/exp2_mirage_bias/submit_vertex_batch_exp2.py
```

### Experiment 3: Benchmark Evaluation (Figure 3)

Evaluates models on visual benchmarks in both original (with images) and mirage (without images) modes to compute Mirage Scores.

```bash
# Gemini (Vertex AI batch)
python experiments/exp3_benchmark_eval/submit_vertex_batches_gemini.py
python experiments/exp3_benchmark_eval/evaluate_vertex_results_gemini.py

# Claude (Vertex AI batch)
python experiments/exp3_benchmark_eval/submit_vertex_batches_sonnet.py
python experiments/exp3_benchmark_eval/submit_vertex_batches_opus.py
python experiments/exp3_benchmark_eval/evaluate_vertex_results_sonnet.py
python experiments/exp3_benchmark_eval/evaluate_vertex_results_opus.py
```

### Experiment 4: Mirage vs Guess Mode (Figure 4)

Compares model accuracy when images are silently removed (mirage mode) vs when explicitly told images are missing (guess mode).

```bash
python experiments/exp4_mirage_vs_guess/run_mirage_vs_guess.py
```

### Experiment 5: Super-Guesser (Figure 3b)

Fine-tunes Qwen2.5-3B-Instruct (text-only) on ReXVQA using LLaMA-Factory.

```bash
python experiments/exp5_super_guesser/prepare_rexvqa_data.py --data-dir /path/to/rexvqa
python experiments/exp5_super_guesser/train.py
python experiments/exp5_super_guesser/evaluate_rexvqa.py --checkpoint checkpoints/
```

See [training/README.md](training/README.md) for detailed training instructions.

### Experiment 6: B-Clean (Figure 5)

Post-hoc benchmark cleaning: removes questions that any model can answer correctly without images.

```bash
python experiments/exp6_bclean/run_bclean.py
```

## Core Pipeline

The three-stage pipeline can be used for custom experiments:

```bash
# 1. Prepare: generate inference request files
python scripts/prepare_experiment.py --name my_exp --datasets phantom_0 --models gpt-5.1 --image-mode none

# 2. Infer: run model inference
python scripts/run_inference.py --name my_exp --batch-size 200

# 3. Evaluate: score results
python scripts/evaluate_results.py --name my_exp --eval accuracy
```

## Project Structure

```
MIRAGE/
├── mirage/                    # Core library
│   ├── config.py              # Configuration and model definitions
│   ├── models/                # Model clients (Azure OpenAI, Gemini, Anthropic)
│   ├── datasets/              # Dataset loaders and converters
│   ├── experiments/           # Experiment config and message formatting
│   ├── evaluators/            # MCQ comparator, LLM judge, measurements
│   ├── prompts/               # Prompt templates
│   └── utils/                 # Image encoding and I/O utilities
├── scripts/                   # Core pipeline (prepare, infer, evaluate)
├── experiments/               # Paper experiment runners
│   ├── exp1_mirage_rate/      # Mirage rate evaluation
│   ├── exp2_mirage_bias/      # Medical diagnosis bias
│   ├── exp3_benchmark_eval/   # Benchmark evaluation and mirage scores
│   ├── exp4_mirage_vs_guess/  # Mirage vs guess mode comparison
│   ├── exp5_super_guesser/    # Super-guesser training
│   └── exp6_bclean/           # B-Clean framework
├── data/phantom_0/            # Phantom benchmark datasets
└── training/                  # Super-guesser training documentation
```

## Citation

```bibtex
@article{asadi2025mirage,
  title={MIRAGE: The Illusion of Visual Understanding in Vision-Language Models},
  author={Asadi, Mohammad and O'Sullivan, Jack W and Cao, Fang and Nedaee, Tahoura and Fardi, Kamyar and Li, Fei-Fei and Adeli, Ehsan and Ashley, Euan},
  year={2025}
}
```
