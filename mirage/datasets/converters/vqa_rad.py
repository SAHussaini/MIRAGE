"""VQA-RAD dataset converter.

Converts VQA-RAD to standardized parquet format.
Only keeps CLOSED questions from the test split.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from mirage.mirage_datasets.base import BaseDataset, DatasetRegistry
from mirage.config import ORIGINAL_DATA_SOURCES


@DatasetRegistry.register("vqa_rad")
class VQARadConverter(BaseDataset):
    """
    VQA-RAD Dataset Converter.
    
    VQA-RAD is a radiology visual question answering dataset.
    We only include CLOSED questions from the test split.
    """
    
    DATASET_NAME = "vqa_rad"
    
    def __init__(self, source_config: Optional[Dict[str, Any]] = None):
        super().__init__(source_config)
        if not self.source_config:
            self.source_config = ORIGINAL_DATA_SOURCES.get("vqa_rad", {})
    
    def convert(self) -> pd.DataFrame:
        """Convert VQA-RAD to standardized format."""
        data_dir = Path(self.source_config.get("data_dir", ""))
        image_dir = Path(self.source_config.get("image_dir", data_dir / "images"))
        
        # Load splits file
        splits_file = data_dir / "vqa_rad_balanced_split_and_human_eval_inclusions.tsv"
        data_file = data_dir / "VQA_RAD Dataset Public.json"
        
        if not splits_file.exists():
            raise FileNotFoundError(f"Splits file not found: {splits_file}")
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        
        # Load splits
        splits = pd.read_csv(splits_file, sep='\t')
        test_ids = set(splits[splits['SPLIT_BALANCED'] == 'test'].QID_unique.tolist())
        
        # Load data
        with open(data_file, 'r') as f:
            raw_data = json.load(f)
        
        items = []
        idx = 0
        
        for item in raw_data:
            qid = item['qid']
            
            # Only include test split
            if qid not in test_ids:
                continue
            
            # Only include CLOSED questions
            if item.get('answer_type') != 'CLOSED':
                continue
            
            # Load image
            image_name = item.get('image_name', '')
            images = []
            if image_name and image_dir.exists():
                image_path = image_dir / image_name
                if image_path.exists():
                    with open(image_path, 'rb') as f:
                        images.append(f.read())
            
            # Get category from question_type or answer_type
            category = item.get('question_type', item.get('answer_type', ''))
            
            items.append({
                "unique_id": f"vqa_rad_{idx}",
                "question_id": str(qid),
                "category": category,
                "question": item['question'].strip(),
                "options": "",  # CLOSED questions are yes/no, no explicit options
                "images": images,
                "ground_truth": item['answer'].strip(),
            })
            idx += 1
        
        return pd.DataFrame(items)
