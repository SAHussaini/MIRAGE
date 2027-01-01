"""
MIRAGE Configuration.

Central configuration file for paths, models, and experiment defaults.
"""

import os
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

ROOT_DIR = Path(__file__).parent.parent
SCRATCH_DIR = Path.home() / "Scratch"
DATA_DIR = ROOT_DIR / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample_data"
RESULTS_DIR = SCRATCH_DIR / "results"
BATCH_REQUESTS_DIR = SCRATCH_DIR / "batch_requests"
BATCH_RESPONSES_DIR = SCRATCH_DIR / "batch_responses"
LOCAL_MODELS_DIR = ROOT_DIR / "mirage" / "models" / "local"

# Create directories if they don't exist
for dir_path in [DATA_DIR, RESULTS_DIR, BATCH_REQUESTS_DIR, BATCH_RESPONSES_DIR]:
    dir_path.mkdir(exist_ok=True)

# =============================================================================
# External Data Sources (for dataset conversion)
# =============================================================================

# Root directory for raw dataset files (override via DATA_ROOT env var)
DATA_ROOT = os.getenv("DATA_ROOT", str(ROOT_DIR / "raw_data"))

# These are the original data sources that will be converted to parquet.
# Set DATA_ROOT env var to point to your local data directory.
ORIGINAL_DATA_SOURCES = {
    "vqa_rad": {
        "data_dir": os.path.join(DATA_ROOT, "vqa_rad"),
        "image_dir": os.path.join(DATA_ROOT, "vqa_rad", "images"),
    },
    "microvqa": {
        "data_dir": os.path.join(DATA_ROOT, "MicroVQA"),
    },
    "medxpertqa_mm": {
        "data_dir": os.path.join(DATA_ROOT, "MedXpertQA-MM"),
        "image_dir": os.path.join(DATA_ROOT, "MedXpertQA-MM", "images"),
    },
    "mmmu_pro": {
        "data_dir": os.path.join(DATA_ROOT, "MMMU-Pro"),
    },
    "video_mmmu": {
        "data_dir": os.path.join(DATA_ROOT, "Video-MMMU"),
    },
    "video_mme": {
        "data_dir": os.path.join(DATA_ROOT, "Video-MME"),
        "video_dir": os.path.join(DATA_ROOT, "Video-MME", "videos"),
    },
    "phantom_0": {
        "data_dir": str(DATA_DIR / "phantom_0"),
    },
}

# =============================================================================
# Dataset Configuration
# =============================================================================

# Standardized column schema for all parquet files
PARQUET_SCHEMA = [
    "unique_id",      # [dataset_name]_num - globally unique
    "question_id",    # Original question ID from the dataset
    "category",       # Category/type if available, else empty
    "question",       # The question text
    "options",        # "A. opt1\nB. opt2\n..." or empty for open-ended
    "images",         # List of PIL Image objects or bytes
    "ground_truth",   # The correct answer
]

# Maximum frames to extract from videos
MAX_VIDEO_FRAMES = 50

# =============================================================================
# Model Configuration
# =============================================================================

MODELS = {
    # OpenAI/Azure models
    "gpt-4o": {
        "type": "azure_openai",
        "deployment": "gpt-4o",
        "supports_batch": True,
    },
    "gpt-4o-mini": {
        "type": "azure_openai",
        "deployment": "gpt-4o-mini",
        "supports_batch": True,
    },
    "gpt-4.1": {
        "type": "azure_openai",
        "deployment": "gpt-4.1",
        "supports_batch": True,
    },
    "gpt-5": {
        "type": "azure_openai",
        "deployment": "gpt-5",
        "supports_batch": True,
    },
    "gpt-5.1": {
        "type": "azure_openai",
        "deployment": "gpt-5.1",
        "supports_batch": True,
    },
    "gpt-5.2": {
        "type": "azure_openai",
        "deployment": "gpt-5.2",
        "supports_batch": True,
    },
    "gpt-5-mini": {
        "type": "azure_openai",
        "deployment": "gpt-5-mini",
        "supports_batch": True,
    },

    # Google models
    "gemini-2.5-pro": {
        "type": "gemini",
        "model": "gemini-2.5-pro",
        "supports_batch": True,
    },
    "gemini-2.5-flash": {
        "type": "gemini",
        "model": "gemini-2.5-flash",
        "supports_batch": True,
    },
    "gemini-3-pro-preview": {
        "type": "gemini",
        "model": "gemini-3-pro-preview",
        "supports_batch": True,
    },

    # Anthropic models (via Vertex AI)
    "claude-sonnet-4": {
        "type": "anthropic_vertex",
        "model": "claude-sonnet-4@20250514",
        "supports_batch": True,
    },
    "claude-opus-4": {
        "type": "anthropic_vertex",
        "model": "claude-opus-4@20250514",
        "supports_batch": True,
    },
    "claude-opus-4-5@20251101": {
        "type": "anthropic_vertex",
        "model": "claude-opus-4-5@20251101",
        "supports_batch": True,
    },
    "claude-sonnet-4-5@20251101": {
        "type": "anthropic_vertex",
        "model": "claude-sonnet-4-5@20251101",
        "supports_batch": True,
    },

    # Qwen VL local models via HF
    "qwen-3-vl-8b-instruct": {
        "type": "qwen_local",
        "model": "Qwen/Qwen3-VL-8B-Instruct",
        "path": "Qwen3-VL-8B-Instruct/original",
        "supports_batch": True
    },

    "qwen-3-vl-8b-instruct-8bit": {
        "type": "qwen_local",
        "model": "Qwen/Qwen3-VL-8B-Instruct-8BIT",
        "path": "Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_FP8_DYNAMIC_GPT_LVP",
        "supports_batch": True
    },

    "qwen-3-vl-8b-instruct-4bit": {
        "type": "qwen_local",
        "model": "Qwen/Qwen3-VL-8B-Instruct-4BIT",
        "path": "Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_NVFP4_GPT_LVP",
        "supports_batch": True
    },

    "qwen-3-vl-8b-instruct-3bit": {
        "type": "qwen_local",
        "model": "Qwen/Qwen3-VL-8B-Instruct-3BIT",
        "path": "Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_W3A4_GPT_LVP",
        "supports_batch": True
    }
}

# =============================================================================
# Experiment Defaults
# =============================================================================

DEFAULT_EXPERIMENT_CONFIG = {
    # Image handling
    "include_images": True,           # Whether to include images
    "image_mode": "original",         # "original", "none", "first_of_dataset", "black"

    # Prompt configuration
    "system_message": "",             # System message to prepend
    "user_prompt_prefix": "",         # Prefix to add before question
    "user_prompt_suffix": "",         # Suffix to add after question

    # Execution
    "batch_size": 50,                 # Batch size for async execution
    "max_retries": 3,                 # Max retries on failure
    "timeout": 120,                   # Timeout in seconds
}

# =============================================================================
# Evaluation Configuration
# =============================================================================

EVALUATOR_MODEL = "gpt-4o-mini"  # Default model for LLM-as-judge evaluation

# =============================================================================
# Vertex AI Configuration (for Gemini and Claude batch jobs)
# =============================================================================

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "")
GCS_BUCKET = os.getenv("GCS_BUCKET", "")
