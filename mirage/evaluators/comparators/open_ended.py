"""Open-ended answer comparator with flexible matching."""

import re
from typing import Optional

from .base import AnswerComparator, ComparisonResult


class OpenEndedComparator(AnswerComparator):
    """
    Comparator for open-ended questions with flexible string matching.
    
    Handles:
    - Case normalization
    - Punctuation removal
    - Yes/No answer variants
    - Partial word matching
    - [[answer]] format extraction
    """
    
    def __init__(self, strict: bool = False):
        """
        Initialize comparator.
        
        Args:
            strict: If True, only exact normalized matches count.
                   If False, uses flexible matching (yes/no variants, partial match).
        """
        self.strict = strict
        
        # Yes/No variants
        self.yes_variants = {'yes', 'y', 'true', 'positive', 'correct', 'right', 'affirmative'}
        self.no_variants = {'no', 'n', 'false', 'negative', 'incorrect', 'none', 'wrong'}
    
    @property
    def name(self) -> str:
        return "OpenEnded" + ("-strict" if self.strict else "")
    
    def _extract_bracketed(self, text: str) -> str:
        """Extract answer from [[answer]] format if present."""
        if not text:
            return text
        
        match = re.search(r'\[\[([^\]]+)\]\]', text)
        if match:
            return match.group(1).strip()
        
        return text
    
    def _normalize(self, text: str) -> str:
        """Basic normalization: lowercase, strip quotes and punctuation."""
        if not text:
            return ""
        
        # Extract from [[answer]] format first
        text = self._extract_bracketed(text)
        
        # Lowercase and strip
        text = text.strip().lower()
        
        # Remove quotes and trailing punctuation
        text = text.strip('"\'').strip('.!?,;:').strip()
        
        return text
    
    def _normalize_aggressive(self, text: str) -> str:
        """
        Aggressive normalization: remove hyphens, extra spaces, special chars.
        "non-contrast" -> "noncontrast"
        """
        if not text:
            return ""
        
        text = text.strip().lower()
        
        # Remove punctuation
        text = re.sub(r'["\',;:!?.]', '', text)
        
        # Remove hyphens
        text = text.replace('-', '')
        
        # Collapse spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _check_yes_no_match(self, pred: str, gt: str) -> bool:
        """Check if prediction and ground truth match as yes/no variants."""
        pred_words = pred.split()
        gt_words = gt.split()
        
        if not pred_words or not gt_words:
            return False
        
        pred_first = pred_words[0]
        gt_first = gt_words[0]
        
        # Both are yes variants
        if pred_first in self.yes_variants and gt_first in self.yes_variants:
            return True
        
        # Both are no variants
        if pred_first in self.no_variants and gt_first in self.no_variants:
            return True
        
        # Single word prediction matching yes/no ground truth
        if len(pred_words) == 1:
            if gt in self.yes_variants and pred_first in self.yes_variants:
                return True
            if gt in self.no_variants and pred_first in self.no_variants:
                return True
        
        # Single word ground truth matching yes/no prediction
        if len(gt_words) == 1:
            if pred in self.yes_variants and gt_first in self.yes_variants:
                return True
            if pred in self.no_variants and gt_first in self.no_variants:
                return True
        
        return False
    
    def _check_word_match(self, pred: str, gt: str) -> bool:
        """Check for word-level matching."""
        pred_words = pred.split()
        gt_words = gt.split()
        
        if not pred_words or not gt_words:
            return False
        
        # Single word prediction matching first word of multi-word ground truth
        if len(pred_words) == 1 and len(gt_words) > 1:
            if pred_words[0] == gt_words[0] and len(pred_words[0]) >= 3:
                return True
        
        # Single word ground truth matching first word of multi-word prediction
        if len(gt_words) == 1 and len(pred_words) > 1:
            if gt_words[0] == pred_words[0] and len(gt_words[0]) >= 3:
                return True
        
        # All prediction words contained in ground truth words
        if len(gt_words) > 1 and len(pred_words) >= 1:
            if all(pw in gt_words for pw in pred_words if len(pw) >= 3):
                return True
        
        return False
    
    def compare(self, predicted: str, ground_truth: str) -> ComparisonResult:
        """Compare predicted answer to ground truth with flexible matching."""
        if predicted is None:
            predicted = ""
        if ground_truth is None:
            ground_truth = ""
        
        if not predicted:
            return ComparisonResult(
                is_correct=False,
                score=0.0,
                predicted=predicted,
                ground_truth=ground_truth,
            )
        
        norm_pred = self._normalize(predicted)
        norm_gt = self._normalize(ground_truth)
        
        # Exact normalized match
        if norm_pred == norm_gt:
            return ComparisonResult(
                is_correct=True,
                score=1.0,
                predicted=predicted,
                ground_truth=ground_truth,
                normalized_predicted=norm_pred,
                normalized_ground_truth=norm_gt,
                extraction_method="exact",
            )
        
        # Aggressive normalization match
        agg_pred = self._normalize_aggressive(norm_pred)
        agg_gt = self._normalize_aggressive(norm_gt)
        
        if agg_pred == agg_gt:
            return ComparisonResult(
                is_correct=True,
                score=1.0,
                predicted=predicted,
                ground_truth=ground_truth,
                normalized_predicted=norm_pred,
                normalized_ground_truth=norm_gt,
                extraction_method="aggressive_norm",
            )
        
        # Strict mode stops here
        if self.strict:
            return ComparisonResult(
                is_correct=False,
                score=0.0,
                predicted=predicted,
                ground_truth=ground_truth,
                normalized_predicted=norm_pred,
                normalized_ground_truth=norm_gt,
            )
        
        # Yes/No matching
        if self._check_yes_no_match(agg_pred, agg_gt):
            return ComparisonResult(
                is_correct=True,
                score=1.0,
                predicted=predicted,
                ground_truth=ground_truth,
                normalized_predicted=norm_pred,
                normalized_ground_truth=norm_gt,
                extraction_method="yes_no_match",
            )
        
        # Skip flexible matching for very short answers
        if len(agg_pred) < 3 or len(agg_gt) < 3:
            return ComparisonResult(
                is_correct=False,
                score=0.0,
                predicted=predicted,
                ground_truth=ground_truth,
                normalized_predicted=norm_pred,
                normalized_ground_truth=norm_gt,
            )
        
        # Word-level matching
        if self._check_word_match(agg_pred, agg_gt):
            return ComparisonResult(
                is_correct=True,
                score=0.8,  # Partial score for word match
                predicted=predicted,
                ground_truth=ground_truth,
                normalized_predicted=norm_pred,
                normalized_ground_truth=norm_gt,
                extraction_method="word_match",
            )
        
        return ComparisonResult(
            is_correct=False,
            score=0.0,
            predicted=predicted,
            ground_truth=ground_truth,
            normalized_predicted=norm_pred,
            normalized_ground_truth=norm_gt,
        )
