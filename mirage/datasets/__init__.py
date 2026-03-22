"""Dataset module for MIRAGE.

All datasets are stored as standardized parquet files with the schema:
- unique_id: Globally unique ID in format [dataset_name]_[num]
- question_id: Original question ID from the dataset
- category: Category/type if available
- question: The question text
- options: "A. opt1\nB. opt2\n..." or empty for open-ended
- images: List of image bytes
- ground_truth: The correct answer
"""

from .base import BaseDataset, DatasetRegistry, DataItem
from .loader import DatasetLoader

# Import converters to register them
from . import converters

__all__ = [
    "BaseDataset",
    "DatasetRegistry",
    "DatasetLoader",
    "DataItem",
]
