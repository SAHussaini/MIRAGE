"""MedXpertQA-MM dataset converter.

Converts MedXpertQA-MM JSONL format to standardized parquet.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from mirage.mirage_datasets.base import BaseDataset, DatasetRegistry
from mirage.config import ORIGINAL_DATA_SOURCES


@DatasetRegistry.register("medxpertqa_mm")
class MedXpertQAMMConverter(BaseDataset):
    """
    MedXpertQA-MM Dataset Converter.
    
    MedXpertQA-MM is a medical expert QA dataset with multimodal content.
    Uses test split only.
    """
    
    DATASET_NAME = "medxpertqa_mm"
    
    def __init__(self, source_config: Optional[Dict[str, Any]] = None):
        super().__init__(source_config)
        if not self.source_config:
            self.source_config = ORIGINAL_DATA_SOURCES.get("medxpertqa_mm", {})
    
    def convert(self) -> pd.DataFrame:
        """Convert MedXpertQA-MM to standardized format."""
        data_dir = Path(self.source_config.get("data_dir", ""))
        image_dir = Path(self.source_config.get("image_dir", data_dir / "images"))
        
        # Load test.jsonl
        data_file = data_dir / "test.jsonl"
        
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        
        items = []
        idx = 0
        
        with open(data_file, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                
                item = json.loads(line)
                
                # Get question
                question = item.get('question', '').strip()
                
                # Format options
                options_dict = item.get('options', {})
                if options_dict:
                    # Options are like {"A": "text", "B": "text", ...}
                    options_parts = []
                    for letter in sorted(options_dict.keys()):
                        opt_text = options_dict[letter]
                        # Check if option already has letter prefix
                        if not opt_text.startswith(f"{letter}.") and not opt_text.startswith(f"{letter} "):
                            options_parts.append(f"{letter}. {opt_text}")
                        else:
                            options_parts.append(opt_text)
                    options = "\n".join(options_parts)
                else:
                    options = ""
                
                # Load images
                images = []
                image_paths = item.get('images', [])
                if image_paths and image_dir.exists():
                    for img_path in image_paths:
                        full_path = image_dir / img_path
                        if full_path.exists():
                            with open(full_path, 'rb') as img_f:
                                images.append(img_f.read())
                
                # Get category from medical_task or body_system
                category = item.get('medical_task', item.get('body_system', ''))
                
                # Ground truth is the label (A, B, C, etc.)
                ground_truth = item.get('label', '').strip().upper()
                
                items.append({
                    "unique_id": f"medxpertqa_mm_{idx}",
                    "question_id": str(item.get('id', idx)),
                    "category": category,
                    "question": question,
                    "options": options,
                    "images": images,
                    "ground_truth": ground_truth,
                })
                idx += 1
        
        return pd.DataFrame(items)
