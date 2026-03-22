"""I/O utilities for loading and saving data."""

import json
from pathlib import Path
from typing import Any, Dict, List, Union, Optional

import pandas as pd


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure a directory exists, create if not."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_parquet(path: Union[str, Path]) -> pd.DataFrame:
    """Load a parquet file."""
    return pd.read_parquet(path)


def save_parquet(df: pd.DataFrame, path: Union[str, Path]) -> None:
    """Save a DataFrame to parquet."""
    path = Path(path)
    ensure_dir(path.parent)
    df.to_parquet(path, index=False)


def load_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load a JSONL file."""
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def save_jsonl(items: List[Dict[str, Any]], path: Union[str, Path]) -> None:
    """Save items to a JSONL file (overwrites existing)."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def append_jsonl(items: List[Dict[str, Any]], path: Union[str, Path]) -> None:
    """Append items to a JSONL file (creates if doesn't exist)."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "a", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_json(path: Union[str, Path]) -> Any:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> None:
    """Save data to a JSON file."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
