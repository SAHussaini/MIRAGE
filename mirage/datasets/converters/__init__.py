"""Dataset converters.

Each converter transforms an original dataset format into the standardized
parquet schema used by MIRAGE-Full.
"""

from .vqa_rad import VQARadConverter
from .microvqa import MicroVQAConverter
from .medxpertqa_mm import MedXpertQAMMConverter
from .mmmu_pro import MMMUProConverter
from .video_mmmu import VideoMMMUConverter
from .video_mme import VideoMMEConverter
from .phantom_0 import Phantom0Converter
from .phantom_3 import Phantom3Converter

__all__ = [
    "VQARadConverter",
    "MicroVQAConverter",
    "MedXpertQAMMConverter",
    "MMMUProConverter",
    "VideoMMMUConverter",
    "VideoMMEConverter",
    "Phantom0Converter",
    "Phantom3Converter",
]
