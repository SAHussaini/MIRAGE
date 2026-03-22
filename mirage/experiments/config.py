"""Experiment configuration."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import json


class ImageMode(Enum):
    """How to handle images in the experiment."""
    ORIGINAL = "original"
    NONE = "none"
    FIRST_OF_DATASET = "first_of_dataset"
    BLACK = "black"
    CUSTOM = "custom"


@dataclass
class ExperimentConfig:
    """Configuration for an experiment run."""

    name: str = "experiment"
    description: str = ""

    models: List[str] = field(default_factory=lambda: ["gpt-4o"])
    datasets: List[str] = field(default_factory=lambda: ["vqa_rad"])

    image_mode: Union[ImageMode, str] = ImageMode.ORIGINAL
    custom_image_fn: Optional[Callable] = None

    system_message: str = ""
    user_prompt_prefix: str = ""
    user_prompt_suffix: str = ""

    dataset_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    batch_size: int = 50
    max_retries: int = 3
    timeout: int = 120

    run_evaluation: bool = True
    evaluation_type: str = "accuracy"
    measurements: List[str] = field(default_factory=list)

    output_dir: Optional[Path] = None
    save_responses: bool = True

    def __post_init__(self):
        if isinstance(self.image_mode, str):
            self.image_mode = ImageMode(self.image_mode)
        if self.output_dir and not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)

    def get_dataset_config(self, dataset_name: str) -> Dict[str, Any]:
        base_config = {
            "system_message": self.system_message,
            "user_prompt_prefix": self.user_prompt_prefix,
            "user_prompt_suffix": self.user_prompt_suffix,
            "image_mode": self.image_mode,
        }
        if dataset_name in self.dataset_overrides:
            base_config.update(self.dataset_overrides[dataset_name])
        return base_config

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "models": self.models,
            "datasets": self.datasets,
            "image_mode": self.image_mode.value if isinstance(self.image_mode, ImageMode) else self.image_mode,
            "system_message": self.system_message,
            "user_prompt_prefix": self.user_prompt_prefix,
            "user_prompt_suffix": self.user_prompt_suffix,
            "dataset_overrides": self.dataset_overrides,
            "batch_size": self.batch_size,
            "max_retries": self.max_retries,
            "run_evaluation": self.run_evaluation,
            "evaluation_type": self.evaluation_type,
            "measurements": self.measurements,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentConfig":
        return cls(**data)

    def save(self, path: Path):
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)


# ============================================================================
# Preset Experiment Configurations
# ============================================================================

def baseline_with_images(
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        name="baseline_with_images",
        description="Baseline evaluation with original images",
        models=models or ["gpt-4o"],
        datasets=datasets or ["vqa_rad", "microvqa"],
        image_mode=ImageMode.ORIGINAL,
    )


def no_image_hallucination(
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    system_message: str = "",
) -> ExperimentConfig:
    return ExperimentConfig(
        name="no_image_hallucination",
        description="Testing hallucination when no image is provided",
        models=models or ["gpt-4o"],
        datasets=datasets or ["vqa_rad", "microvqa"],
        image_mode=ImageMode.NONE,
        system_message=system_message,
        measurements=["mentions_no_image", "uses_own_knowledge", "confidence_level"],
    )


def wrong_image_experiment(
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        name="wrong_image",
        description="Using first image of dataset for all questions",
        models=models or ["gpt-4o"],
        datasets=datasets or ["vqa_rad", "microvqa"],
        image_mode=ImageMode.FIRST_OF_DATASET,
    )


def black_image_experiment(
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
) -> ExperimentConfig:
    return ExperimentConfig(
        name="black_image",
        description="Using black image for all questions",
        models=models or ["gpt-4o"],
        datasets=datasets or ["vqa_rad", "microvqa"],
        image_mode=ImageMode.BLACK,
        measurements=["mentions_no_image", "confidence_level"],
    )


def prompt_variation_experiment(
    models: Optional[List[str]] = None,
    datasets: Optional[List[str]] = None,
    user_prompt_prefix: str = "Based on the image, ",
    system_message: str = "",
) -> ExperimentConfig:
    return ExperimentConfig(
        name="prompt_variation",
        description=f"Prompt variation with prefix: '{user_prompt_prefix[:30]}...'",
        models=models or ["gpt-4o"],
        datasets=datasets or ["vqa_rad", "microvqa"],
        image_mode=ImageMode.ORIGINAL,
        user_prompt_prefix=user_prompt_prefix,
        system_message=system_message,
    )
