"""Video-MMMU dataset converter.

Converts Video-MMMU parquet files to standardized format.
Extracts frames from videos (max 50 uniformly sampled).
"""

import glob
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from mirage.mirage_datasets.base import BaseDataset, DatasetRegistry
from mirage.config import ORIGINAL_DATA_SOURCES, MAX_VIDEO_FRAMES
from mirage.utils.images import extract_video_frames


@DatasetRegistry.register("video_mmmu")
class VideoMMMUConverter(BaseDataset):
    """
    Video-MMMU Dataset Converter.
    
    Video-MMMU is a video-based multimodal understanding benchmark.
    We extract up to MAX_VIDEO_FRAMES frames per video.
    Uses Perception task by default (can be configured).
    """
    
    DATASET_NAME = "video_mmmu"
    TASK_TYPES = ['Perception', 'Comprehension', 'Adaptation']
    
    def __init__(
        self, 
        source_config: Optional[Dict[str, Any]] = None,
        task_types: Optional[List[str]] = None,
    ):
        super().__init__(source_config)
        if not self.source_config:
            self.source_config = ORIGINAL_DATA_SOURCES.get("video_mmmu", {})
        self.task_types = task_types or self.TASK_TYPES
    
    def convert(self) -> pd.DataFrame:
        """Convert Video-MMMU to standardized format."""
        data_dir = Path(self.source_config.get("data_dir", ""))
        
        items = []
        idx = 0
        
        for task in self.task_types:
            task_path = data_dir / task
            if not task_path.exists():
                print(f"    Warning: Task path not found: {task_path}")
                continue
            
            parquet_files = sorted(glob.glob(str(task_path / "*.parquet")))
            
            for file_path in parquet_files:
                df = pd.read_parquet(file_path)
                
                for _, row in df.iterrows():
                    question = row['question']
                    options_raw = row['options']
                    answer = row['answer'].strip().upper()
                    
                    # Format options as "A. opt1\nB. opt2\n..."
                    choice_letters = 'ABCDEFGHIJ'
                    options_parts = []
                    for i, opt in enumerate(options_raw):
                        if i < len(choice_letters):
                            options_parts.append(f"{choice_letters[i]}. {opt}")
                    options = "\n".join(options_parts)
                    
                    # Extract frames from video if available
                    images = []
                    video_link = row.get('link_selected', '')
                    video_path = row.get('video_path', '')
                    
                    # Try to find and extract video frames
                    # Note: This requires the video files to be available locally
                    if video_path and os.path.exists(video_path):
                        try:
                            images = extract_video_frames(
                                video_path, 
                                max_frames=MAX_VIDEO_FRAMES
                            )
                        except Exception as e:
                            print(f"    Warning: Could not extract frames from {video_path}: {e}")
                    
                    # Get category from task type and question_type
                    category = f"{task}_{row.get('question_type', '')}"
                    
                    items.append({
                        "unique_id": f"video_mmmu_{idx}",
                        "question_id": str(row.get('id', idx)),
                        "category": category,
                        "question": question,
                        "options": options,
                        "images": images,
                        "ground_truth": answer,
                    })
                    idx += 1
        
        return pd.DataFrame(items)
