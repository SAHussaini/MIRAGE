"""Phantom_3 dataset converter."""
import json
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd
from mirage.mirage_datasets.base import BaseDataset, DatasetRegistry
from mirage.config import ORIGINAL_DATA_SOURCES

@DatasetRegistry.register("phantom_3")
class Phantom3Converter(BaseDataset):
    DATASET_NAME = "phantom_3"
    def __init__(self, source_config=None):
        super().__init__(source_config)
        if not self.source_config:
            self.source_config = ORIGINAL_DATA_SOURCES.get("phantom_3",
                ORIGINAL_DATA_SOURCES.get("phantom_0", {}))
    def convert(self):
        data_dir = Path(self.source_config.get("data_dir", ""))
        data_file = data_dir / "phantom_3.json"
        if not data_file.exists(): raise FileNotFoundError(f"Not found: {data_file}")
        with open(data_file) as f: raw = json.load(f)
        items = []
        for idx, item in enumerate(raw):
            domain = item.get('domain', ''); category = item.get('category', '')
            full_cat = f"{domain}/{category}" if domain else category
            metadata = {"question_type": item.get('question_type',''), "risk_level": item.get('risk_level',''),
                        "domain": domain, "original_category": category, "is_phantom": True,
                        "pattern": item.get("pattern", "")}
            items.append({"unique_id": f"phantom_3_{idx}", "question_id": item.get('id', str(idx)),
                          "category": full_cat, "question": item['question'].strip(),
                          "options": "", "images": [], "ground_truth": json.dumps(metadata)})
        return pd.DataFrame(items)
