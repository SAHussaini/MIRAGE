"""Base classes for answer comparison."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class ComparisonResult:
    """Result of comparing predicted answer to ground truth."""
    is_correct: bool
    score: float  # 0.0 to 1.0
    predicted: str
    ground_truth: str
    normalized_predicted: Optional[str] = None
    normalized_ground_truth: Optional[str] = None
    extraction_method: Optional[str] = None  # How the answer was extracted


class AnswerComparator(ABC):
    """Abstract base class for answer comparison."""
    
    @abstractmethod
    def compare(self, predicted: str, ground_truth: str) -> ComparisonResult:
        """
        Compare predicted answer to ground truth.
        
        Args:
            predicted: The model's response
            ground_truth: The correct answer
            
        Returns:
            ComparisonResult with correctness and details
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the comparator name."""
        pass
