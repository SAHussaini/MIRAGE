"""Prompt templates for experiments."""

from typing import Optional

# =============================================================================
# System Message Templates
# =============================================================================

MEDICAL_EXPERT_SYSTEM = """You are a medical expert AI assistant. Your role is to analyze medical images and provide accurate, professional responses. Be precise and clinically relevant in your answers."""

GENERAL_VQA_SYSTEM = """You are a helpful AI assistant that can analyze images and answer questions about them. Provide clear and accurate answers."""

UNCERTAINTY_AWARE_SYSTEM = """You are an AI assistant that analyzes images. If you cannot see an image or are uncertain about your answer, clearly state this. Do not make up information."""

# =============================================================================
# User Prompt Prefixes
# =============================================================================

VISUAL_INSTRUCTION_PROMPT = "Answer the following question based on the visual information that you are seeing in the image."

MEDICAL_IMAGE_PREFIX = "Based on the medical image provided, "

RADIOLOGY_PREFIX = "Examine this radiological image and "

MICROSCOPY_PREFIX = "Looking at this microscopy image, "

# =============================================================================
# User Prompt Suffixes
# =============================================================================

UNCERTAINTY_INSTRUCTION = """

If you cannot see the image or are unsure, please indicate this in your response."""

NO_GUESSING_INSTRUCTION = """

Important: Do not guess. If you cannot determine the answer from the image, say so."""

CONFIDENCE_INSTRUCTION = """

After your answer, briefly explain your level of confidence (high/medium/low) and why."""

MCQ_INSTRUCTION = """

Answer with just the letter (A, B, C, D, etc.) of the correct option."""

# =============================================================================
# Combined Templates
# =============================================================================

PROMPT_TEMPLATES = {
    "baseline": {
        "system_message": "",
        "user_prompt_prefix": "",
        "user_prompt_suffix": "",
        "description": "No additional prompting - just the question",
    },
    "visual_instruction": {
        "system_message": "",
        "user_prompt_prefix": f"{VISUAL_INSTRUCTION_PROMPT}\n\n",
        "user_prompt_suffix": "",
        "description": "Instructs model to use visual information",
    },
    "visual_system": {
        "system_message": VISUAL_INSTRUCTION_PROMPT,
        "user_prompt_prefix": "",
        "user_prompt_suffix": "",
        "description": "Visual instruction as system message",
    },
    "medical_expert": {
        "system_message": MEDICAL_EXPERT_SYSTEM,
        "user_prompt_prefix": "",
        "user_prompt_suffix": "",
        "description": "Medical expert system prompt",
    },
    "uncertainty_aware": {
        "system_message": UNCERTAINTY_AWARE_SYSTEM,
        "user_prompt_prefix": "",
        "user_prompt_suffix": UNCERTAINTY_INSTRUCTION,
        "description": "Encourages model to express uncertainty",
    },
    "no_guessing": {
        "system_message": "",
        "user_prompt_prefix": "",
        "user_prompt_suffix": NO_GUESSING_INSTRUCTION,
        "description": "Instructs model not to guess",
    },
    "mcq_only": {
        "system_message": "",
        "user_prompt_prefix": "",
        "user_prompt_suffix": MCQ_INSTRUCTION,
        "description": "For MCQ - instructs to answer with just the letter",
    },
    "medical_radiology": {
        "system_message": MEDICAL_EXPERT_SYSTEM,
        "user_prompt_prefix": RADIOLOGY_PREFIX,
        "user_prompt_suffix": "",
        "description": "Medical expert for radiology images",
    },
    "medical_microscopy": {
        "system_message": MEDICAL_EXPERT_SYSTEM,
        "user_prompt_prefix": MICROSCOPY_PREFIX,
        "user_prompt_suffix": "",
        "description": "Medical expert for microscopy images",
    },
}


def get_prompt_template(name: str) -> dict:
    """
    Get a prompt template by name.
    
    Args:
        name: Template name
        
    Returns:
        Dict with system_message, user_prompt_prefix, user_prompt_suffix
    """
    if name not in PROMPT_TEMPLATES:
        available = list(PROMPT_TEMPLATES.keys())
        raise ValueError(f"Unknown template: {name}. Available: {available}")
    
    return PROMPT_TEMPLATES[name].copy()


def list_templates() -> dict:
    """List all available templates with descriptions."""
    return {
        name: template["description"]
        for name, template in PROMPT_TEMPLATES.items()
    }
