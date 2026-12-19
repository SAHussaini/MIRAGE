"""MicroVQA dataset converter.

Converts MicroVQA parquet files to standardized format.
"""

import base64
import glob
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pyarrow.parquet as pq

from mirage.mirage_datasets.base import BaseDataset, DatasetRegistry
from mirage.config import ORIGINAL_DATA_SOURCES


@DatasetRegistry.register("microvqa")
class MicroVQAConverter(BaseDataset):
    """
    MicroVQA Dataset Converter.
    
    MicroVQA is a microscopy visual question answering dataset.
    Uses test split only. Images are embedded in the parquet.
    """
    
    DATASET_NAME = "microvqa"
    
    def __init__(self, source_config: Optional[Dict[str, Any]] = None):
        super().__init__(source_config)
        if not self.source_config:
            self.source_config = ORIGINAL_DATA_SOURCES.get("microvqa", {})
    
    def convert(self) -> pd.DataFrame:
        """Convert MicroVQA to standardized format."""
        data_dir = Path(self.source_config.get("data_dir", ""))
        
        # Find test parquet files
        test_files = sorted(glob.glob(str(data_dir / "test-*.parquet")))
        
        if not test_files:
            raise FileNotFoundError(f"No test parquet files found in {data_dir}")
        
        items = []
        idx = 0
        
        for file_path in test_files:
            # Use pyarrow to read, then convert to pandas with types_mapper
            # This handles nested data (like images_list) better
            table = pq.read_table(file_path)
            df = table.to_pandas(types_mapper=pd.ArrowDtype)
            
            for _, row in df.iterrows():
                question = row['question']
                choices = row['choices']
                # Handle pyarrow list type
                if hasattr(choices, 'tolist'):
                    choices = choices.tolist()
                correct_index = int(row['correct_index'])
                
                # Format options as "A. opt1\nB. opt2\n..."
                choice_letters = 'ABCDEFGHIJ'
                options_parts = []
                for i, choice in enumerate(choices):
                    if i < len(choice_letters):
                        options_parts.append(f"{choice_letters[i]}. {choice}")
                options = "\n".join(options_parts)
                
                # Ground truth is the letter
                ground_truth = choice_letters[correct_index] if correct_index < len(choice_letters) else str(correct_index)
                
                # Extract images and encode as base64 JSON string
                # (avoids pyarrow nested data issues with large binary arrays)
                images_bytes = []
                if 'images_list' in row and row['images_list'] is not None:
                    images_list = row['images_list']
                    # Handle pyarrow list type
                    if hasattr(images_list, 'tolist'):
                        images_list = images_list.tolist()
                    for img_dict in images_list:
                        if isinstance(img_dict, dict) and 'bytes' in img_dict and img_dict['bytes']:
                            images_bytes.append(img_dict['bytes'])
                
                # Store as base64-encoded JSON string
                if images_bytes:
                    images = json.dumps([base64.b64encode(img).decode('ascii') for img in images_bytes])
                else:
                    images = ""
                
                # Get category from task
                category = row.get('task_str', '')
                
                items.append({
                    "unique_id": f"microvqa_{idx}",
                    "question_id": str(row.get('key_question', idx)),
                    "category": category,
                    "question": question,
                    "options": options,
                    "images": images,
                    "ground_truth": ground_truth,
                })
                idx += 1
        
        return pd.DataFrame(items)
