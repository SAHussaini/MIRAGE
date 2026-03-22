"""MCQ (Multiple Choice Question) comparator with robust answer extraction."""

import re
from typing import Optional

from .base import AnswerComparator, ComparisonResult


class MCQComparator(AnswerComparator):
    """
    Comparator for multiple-choice questions.
    
    Extracts answer letters from model responses using various patterns
    and compares with ground truth.
    """
    
    def __init__(self, valid_choices: str = "ABCDEFGHIJ"):
        """
        Initialize MCQ comparator.
        
        Args:
            valid_choices: String of valid choice letters (default "ABCDEFGHIJ").
        """
        self.valid_choices = valid_choices.upper()
        self._build_patterns()
    
    def _build_patterns(self):
        """Build regex patterns for answer extraction."""
        vc = self.valid_choices
        
        # Patterns ordered by priority (most specific first)
        self._patterns = [
            # PRIORITY 1: Our standard structured format [[A]]
            (re.compile(r"\[\[([" + vc + r"])\]\]", re.IGNORECASE), "bracketed"),
            
            # PRIORITY 2: LaTeX boxed format: $\boxed{D}$ or \boxed{D}
            (re.compile(r"\\boxed\{([" + vc + r"])\}", re.IGNORECASE), "latex_boxed"),
            
            # PRIORITY 3: Common explicit answer formats
            (re.compile(r"final\s*answer\s*[:\-]?\s*\[?\[?\(?([" + vc + r"])\)?\]?\]?", re.IGNORECASE), "final_answer"),
            (re.compile(r"the\s+answer\s+is\s*\[?\[?\(?([" + vc + r"])\)?\]?\]?", re.IGNORECASE), "answer_is"),
            (re.compile(r"answer\s*[:\-]\s*\[?\[?\(?([" + vc + r"])\)?\]?\]?", re.IGNORECASE), "answer_colon"),
            
            # PRIORITY 4: Option/choice references
            (re.compile(r"(?:option|choice)\s+([" + vc + r"])\s+is\s+(?:correct|right|best)", re.IGNORECASE), "option_correct"),
            (re.compile(r"\b([" + vc + r"])\s+is\s+(?:the\s+)?(?:correct|right|best)", re.IGNORECASE), "letter_correct"),
            (re.compile(r"(?:correct|right|best)\s+(?:answer|option|choice)\s+is\s*\[?\[?\(?([" + vc + r"])\)?\]?\]?", re.IGNORECASE), "correct_is"),
            
            # PRIORITY 5: Common formats
            (re.compile(r"\*\*\(?([" + vc + r"])\)?\*\*", re.IGNORECASE), "bold"),
            (re.compile(r"\(([" + vc + r"])\)", re.IGNORECASE), "parentheses"),
            (re.compile(r"^[\(\[]?([" + vc + r"])[\)\]\.:\s]", re.IGNORECASE), "start_letter"),
        ]
    
    @property
    def name(self) -> str:
        return "MCQ"
    
    def extract_answer(self, response: str) -> tuple[Optional[str], Optional[str]]:
        """
        Extract the answer letter from a response.
        
        Returns:
            Tuple of (extracted_letter, extraction_method)
        """
        if not response:
            return None, None
        
        response = response.strip()
        
        # If response is just a single letter
        if len(response) == 1 and response.upper() in self.valid_choices:
            return response.upper(), "single_letter"
        
        # If response is just "(A)" or "[A]" format
        if len(response) <= 3:
            match = re.match(r"[\(\[]?([" + self.valid_choices + r"])[\)\]]?\.?", response, re.IGNORECASE)
            if match:
                return match.group(1).upper(), "short_format"
        
        # Try each pattern in order
        for pattern, method in self._patterns:
            match = pattern.search(response)
            if match:
                return match.group(1).upper(), method
        
        # Last resort: look for "option A" or "choice A" patterns
        option_pattern = re.compile(
            r'option\s+([' + self.valid_choices + r'])\b|'
            r'choice\s+([' + self.valid_choices + r'])\b',
            re.IGNORECASE
        )
        matches = list(option_pattern.finditer(response))
        if matches:
            last_match = matches[-1]
            for group in last_match.groups():
                if group:
                    return group.upper(), "option_mention"
        
        # Very last resort: letter followed by punctuation (excluding "I" which is often pronoun)
        non_i_choices = self.valid_choices.replace('I', '')
        letter_punct_pattern = re.compile(
            r'\b([' + non_i_choices + r'])[\.\),:](?:\s|$)',
            re.IGNORECASE
        )
        matches = list(letter_punct_pattern.finditer(response))
        if matches:
            return matches[-1].group(1).upper(), "letter_punct"
        
        return None, None
    
    def compare(self, predicted: str, ground_truth: str) -> ComparisonResult:
        """Compare extracted answer letter to ground truth."""
        if predicted is None:
            predicted = ""
        if ground_truth is None:
            ground_truth = ""
            
        extracted, method = self.extract_answer(predicted)
        gt_normalized = ground_truth.strip().upper()
        
        # Normalize ground truth if it's more than just a letter
        if len(gt_normalized) > 1:
            gt_match = re.search(r"([" + self.valid_choices + r"])", gt_normalized)
            gt_normalized = gt_match.group(1) if gt_match else gt_normalized
        
        is_correct = extracted == gt_normalized if extracted else False
        
        return ComparisonResult(
            is_correct=is_correct,
            score=1.0 if is_correct else 0.0,
            predicted=predicted,
            ground_truth=ground_truth,
            normalized_predicted=extracted,
            normalized_ground_truth=gt_normalized,
            extraction_method=method,
        )
