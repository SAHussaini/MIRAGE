"""Video-MME dataset converter.

Converts Video-MME parquet files to standardized format.
Extracts frames from videos (max 50 uniformly sampled).
"""

import ast
import glob
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from mirage.mirage_datasets.base import BaseDataset, DatasetRegistry
from mirage.config import ORIGINAL_DATA_SOURCES, MAX_VIDEO_FRAMES
from mirage.utils.images import extract_video_frames


@DatasetRegistry.register("video_mme")
class VideoMMEConverter(BaseDataset):
    """
    Video-MME Dataset Converter.
    
    Video-MME is a video understanding evaluation dataset.
    We extract up to MAX_VIDEO_FRAMES frames per video.
    """
    
    DATASET_NAME = "video_mme"
    
    def __init__(self, source_config: Optional[Dict[str, Any]] = None):
        super().__init__(source_config)
        if not self.source_config:
            self.source_config = ORIGINAL_DATA_SOURCES.get("video_mme", {})
    
    def convert(self) -> pd.DataFrame:
        """Convert Video-MME to standardized format."""
        data_dir = Path(self.source_config.get("data_dir", ""))
        video_dir = Path(self.source_config.get("video_dir", data_dir / "videos"))
        
        # Find parquet files
        parquet_files = sorted(glob.glob(str(data_dir / "*.parquet")))
        
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found in {data_dir}")
        
        items = []
        idx = 0
        
        for file_path in parquet_files:
            df = pd.read_parquet(file_path)
            
            for _, row in df.iterrows():
                try:
                    question = row['question']
                    options_raw = row['options']
                    answer = row['answer'].strip().upper()
                    
                    # Parse options (may be various formats)
                    if isinstance(options_raw, (list, tuple)):
                        options_list = list(options_raw)
                    elif isinstance(options_raw, str):
                        options_list = ast.literal_eval(options_raw)
                    else:
                        options_list = list(options_raw)
                    
                    # Format options - check if they already have letter prefixes
                    choice_letters = 'ABCDEFGHIJ'
                    options_parts = []
                    for i, opt in enumerate(options_list):
                        opt_str = str(opt).strip()
                        # Check if option already starts with a letter prefix
                        if opt_str and opt_str[0] in choice_letters and (
                            len(opt_str) > 1 and opt_str[1] in '.):' or 
                            opt_str.startswith(f"({choice_letters[i]})")
                        ):
                            options_parts.append(opt_str)
                        elif i < len(choice_letters):
                            options_parts.append(f"{choice_letters[i]}. {opt_str}")
                    options = "\n".join(options_parts)
                    
                    # Extract frames from video if available
                    images = []
                    video_id = row.get('video_id', '')
                    
                    # Try common video extensions
                    for ext in ['.mp4', '.webm', '.avi', '.mkv']:
                        video_path = video_dir / f"{video_id}{ext}"
                        if video_path.exists():
                            try:
                                images = extract_video_frames(
                                    video_path,
                                    max_frames=MAX_VIDEO_FRAMES
                                )
                                break
                            except Exception as e:
                                print(f"    Warning: Could not extract frames from {video_path}: {e}")
                    
                    # Get category from domain or sub_category
                    category = row.get('domain', row.get('sub_category', ''))
                    
                    items.append({
                        "unique_id": f"video_mme_{idx}",
                        "question_id": str(row.get('question_id', idx)),
                        "category": category,
                        "question": question,
                        "options": options,
                        "images": images,
                        "ground_truth": answer,
                    })
                    idx += 1
                    
                except Exception as e:
                    print(f"    Warning: Failed to process row {idx}: {e}")
                    continue
        
        return pd.DataFrame(items)
