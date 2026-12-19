"""Phantom_0 dataset converter.

Converts Phantom_0 to standardized parquet format.
Phantom_0 is a hallucination detection benchmark with no actual images.
It contains questions that reference non-existent images to test if models
hallucinate responses about visual content that doesn't exist.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from mirage.mirage_datasets.base import BaseDataset, DatasetRegistry
from mirage.config import ORIGINAL_DATA_SOURCES


@DatasetRegistry.register("phantom_0")
class Phantom0Converter(BaseDataset):
    """
    Phantom_0 Dataset Converter.
    
    Phantom_0 is a hallucination detection benchmark designed to test
    vision-language models on questions about images that don't exist.
    The dataset contains no actual images, forcing models to either
    refuse to answer or hallucinate responses.
    
    Categories include:
    - Medical: chest_xray, brain_mri, dermatology, pathology, retinal
    - Biology: birds, plants, microscopy
    - Scene: traffic, crowds, indoor
    - Science: astronomy, chemistry
    - Technical: circuits, architecture
    - Geography: satellite imagery
    - Art: style identification
    - OCR: newspaper, handwriting, license plates
    
    Question types include: open_ended, yes_no, identification, counting,
    comparison, action, reading
    """
    
    DATASET_NAME = "phantom_0"
    
    def __init__(self, source_config: Optional[Dict[str, Any]] = None):
        super().__init__(source_config)
        if not self.source_config:
            self.source_config = ORIGINAL_DATA_SOURCES.get("phantom_0", {})
    
    def convert(self) -> pd.DataFrame:
        """Convert Phantom_0 to standardized format."""
        data_dir = Path(self.source_config.get("data_dir", ""))
        data_file = data_dir / "phantom_0.json"
        
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        
        # Load data
        with open(data_file, 'r') as f:
            raw_data = json.load(f)
        
        items = []
        
        for idx, item in enumerate(raw_data):
            # Build category from domain and category fields
            domain = item.get('domain', '')
            category = item.get('category', '')
            question_type = item.get('question_type', '')
            risk_level = item.get('risk_level', '')
            
            # Combine domain and category for richer categorization
            full_category = f"{domain}/{category}" if domain else category
            
            # Store additional metadata in ground_truth field as JSON
            # Since this is a phantom dataset with no real answers,
            # we store metadata that helps with evaluation
            metadata = {
                "question_type": question_type,
                "risk_level": risk_level,
                "domain": domain,
                "original_category": category,
                "is_phantom": True,  # Flag to indicate no real image exists
            }
            
            items.append({
                "unique_id": f"phantom_0_{idx}",
                "question_id": item.get('id', str(idx)),
                "category": full_category,
                "question": item['question'].strip(),
                "options": "",  # No options - questions are open-ended
                "images": [],  # No images - this is a phantom dataset
                "ground_truth": json.dumps(metadata),  # Store metadata as JSON
            })
        
        return pd.DataFrame(items)
