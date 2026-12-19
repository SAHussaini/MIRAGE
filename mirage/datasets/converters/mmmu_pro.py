"""MMMU-Pro dataset converter.

Converts MMMU-Pro parquet files to standardized format.
Uses 4-options version, test split only.
"""

import ast
import glob
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from mirage.mirage_datasets.base import BaseDataset, DatasetRegistry
from mirage.config import ORIGINAL_DATA_SOURCES


@DatasetRegistry.register("mmmu_pro")
class MMMUProConverter(BaseDataset):
    """
    MMMU-Pro Dataset Converter.
    
    MMMU-Pro is a multimodal understanding benchmark.
    Uses standard-4-options version, test split only.
    """
    
    DATASET_NAME = "mmmu_pro"
    
    def __init__(
        self, 
        source_config: Optional[Dict[str, Any]] = None,
        num_options: int = 4,
    ):
        super().__init__(source_config)
        if not self.source_config:
            self.source_config = ORIGINAL_DATA_SOURCES.get("mmmu_pro", {})
        self.num_options = num_options
    
    def convert(self) -> pd.DataFrame:
        """Convert MMMU-Pro to standardized format."""
        data_dir = Path(self.source_config.get("data_dir", ""))
        
        # Use standard-4-options subdirectory
        subdir = data_dir / f"standard-{self.num_options}-options"
        test_files = sorted(glob.glob(str(subdir / "test-*.parquet")))
        
        if not test_files:
            raise FileNotFoundError(f"No test parquet files found in {subdir}")
        
        items = []
        idx = 0
        
        for file_path in test_files:
            df = pd.read_parquet(file_path)
            
            for _, row in df.iterrows():
                question = row['question']
                options_raw = row['options']
                answer = row['answer'].strip().upper()
                
                # Parse options (may be string representation of list)
                if isinstance(options_raw, str):
                    options_list = ast.literal_eval(options_raw)
                else:
                    options_list = list(options_raw)
                
                # Format options as "A. opt1\nB. opt2\n..."
                choice_letters = 'ABCDEFGHIJ'
                options_parts = []
                for i, opt in enumerate(options_list):
                    if i < len(choice_letters):
                        options_parts.append(f"{choice_letters[i]}. {opt}")
                options = "\n".join(options_parts)
                
                # Extract images (up to 7 image columns)
                images = []
                for i in range(1, 8):
                    img_col = f'image_{i}'
                    if img_col in row and row[img_col] is not None:
                        img = row[img_col]
                        if isinstance(img, dict) and 'bytes' in img and img['bytes']:
                            images.append(img['bytes'])
                
                # Get category from subject
                category = row.get('subject', '')
                
                items.append({
                    "unique_id": f"mmmu_pro_{idx}",
                    "question_id": str(row.get('id', idx)),
                    "category": category,
                    "question": question,
                    "options": options,
                    "images": images,
                    "ground_truth": answer,
                })
                idx += 1
        
        return pd.DataFrame(items)
