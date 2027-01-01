"""LLM-as-judge evaluator for correctness assessment with structured output."""

import asyncio
import re
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from mirage.models.base import BaseModel, Message, ModelResponse


class BadRequestError(Exception):
    """Raised when a 400 error is detected, indicating a request format issue."""
    pass


def _check_and_warn_error(error_message: str, context: str = "") -> None:
    """
    Check an error message and take appropriate action.
    
    - If error contains "Error code: 400", raise BadRequestError to exit
    - Otherwise, print a warning and continue
    
    Args:
        error_message: The error message to check
        context: Additional context for the warning (e.g., item_id)
    """
    if not error_message:
        return
    
    # Check for 400 errors - these indicate a fundamental request issue
    if "Error code: 400" in error_message or "error code: 400" in error_message.lower():
        raise BadRequestError(
            f"Request format error detected (HTTP 400). This will fail for all requests. "
            f"Error: {error_message}\n"
            f"Please fix your request parameters before retrying."
        )
    
    # For other errors, print a warning and continue
    context_str = f" [{context}]" if context else ""
    warnings.warn(
        f"API Error{context_str}: {error_message}",
        RuntimeWarning,
        stacklevel=3
    )
    print(f"  ⚠️  API Error{context_str}: {error_message[:150]}...", file=sys.stderr, flush=True)

# Default model for LLM judge evaluations
DEFAULT_JUDGE_MODEL = "gpt-5.4-nano"


# Default prompt template with structured output
DEFAULT_JUDGE_PROMPT = """You are an expert evaluator. Compare the model's answer with the ground truth.

Question: {question}
Ground Truth: {ground_truth}
Model Answer: {model_answer}

Is the model's answer correct? Consider:
- For multiple choice: The chosen option must match
- For open-ended: The meaning/content must be equivalent (minor wording differences are OK)

You MUST respond with your answer in this exact format:
<answer>true</answer> if correct
<answer>false</answer> if incorrect

Provide your analysis first, then end with the answer tag."""


@dataclass
class JudgmentResult:
    """Result of a single judgment."""
    item_id: str
    is_correct: bool
    raw_judgment: str
    confidence: Optional[float] = None
    error: Optional[str] = None


class LLMJudge:
    """
    LLM-based judge for evaluating answer correctness.
    
    Uses structured output format (<judgement></judgement>) for reliable parsing.
    """
    
    def __init__(
        self,
        model: Optional[BaseModel] = None,
        model_name: Optional[str] = None,
        model_params: Optional[Dict[str, Any]] = None,
        prompt_template: Optional[str] = None,
        batch_size: int = 50,
        max_retries: int = 3,
    ):
        """
        Initialize LLM judge.
        
        Args:
            model: Model client to use for judging (if provided, model_name is ignored)
            model_name: Name of model to use (default: gpt-5-mini)
            model_params: Optional dict of model generation parameters
                         (e.g., {"temperature": 0.0, "seed": 42})
            prompt_template: Template for judge prompt (must include {question},
                           {ground_truth}, {model_answer} placeholders)
            batch_size: Batch size for concurrent evaluation
            max_retries: Maximum retries for failed evaluations
        """
        self.model = model
        self.model_name = model_name or DEFAULT_JUDGE_MODEL
        self.model_params = model_params or {}
        self.prompt_template = prompt_template or DEFAULT_JUDGE_PROMPT
        self.batch_size = batch_size
        self.max_retries = max_retries
        
        if self.model is None:
            self._init_default_model()
    
    def _init_default_model(self):
        """Initialize the default evaluator model."""
        from models.clients.openai_client import AzureOpenAIClient
        
        try:
            self.model = AzureOpenAIClient(
                model_name=self.model_name,
                **self.model_params,
            )
        except Exception:
            from models.clients.openai_client import OpenAIClient
            self.model = OpenAIClient(
                model_name=self.model_name,
                **self.model_params,
            )
    
    def format_prompt(
        self,
        question: str,
        ground_truth: str,
        model_answer: str,
    ) -> str:
        """Format the judgment prompt."""
        return self.prompt_template.format(
            question=question or "",
            ground_truth=ground_truth or "",
            model_answer=model_answer or "",
        )
    
    def parse_judgment(self, response: str) -> tuple[bool, Optional[str]]:
        """
        Parse the LLM response to extract judgment from structured tags.
        
        Returns:
            Tuple of (is_correct, error_message)
        """
        if not response:
            return False, "Empty response"
        
        # Try to find <answer>...</answer> tag
        pattern = r'<answer>\s*(true|false)\s*</answer>'
        match = re.search(pattern, response.lower())
        
        if match:
            return match.group(1) == "true", None
        
        # Fallback: look for common patterns
        response_lower = response.strip().lower()
        
        # Check for explicit true/false at the end
        if response_lower.endswith("true") or response_lower.endswith("correct"):
            return True, "fallback_parse"
        if response_lower.endswith("false") or response_lower.endswith("incorrect"):
            return False, "fallback_parse"
        
        # Check for patterns
        if "is correct" in response_lower and "incorrect" not in response_lower:
            return True, "fallback_parse"
        if "is incorrect" in response_lower or "is wrong" in response_lower:
            return False, "fallback_parse"
        
        # Default to False if unclear
        return False, "no_answer_tag_found"
    
    async def judge_single(
        self,
        item_id: str,
        question: str,
        ground_truth: str,
        model_answer: str,
    ) -> JudgmentResult:
        """Judge a single item."""
        prompt = self.format_prompt(question, ground_truth, model_answer)
        messages = [Message(role="user", content=prompt)]
        
        for attempt in range(self.max_retries):
            try:
                response = await self.model.generate(messages)
                
                if response.skipped or response.error:
                    # Check for fatal 400 errors and warn for other errors
                    if response.error:
                        _check_and_warn_error(response.error, context=f"judge item {item_id}")
                    
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(1 * (attempt + 1))
                        continue
                    return JudgmentResult(
                        item_id=item_id,
                        is_correct=False,
                        raw_judgment="",
                        error=response.error,
                    )
                
                is_correct, parse_error = self.parse_judgment(response.content)
                
                return JudgmentResult(
                    item_id=item_id,
                    is_correct=is_correct,
                    raw_judgment=response.content,
                    error=parse_error if parse_error and parse_error != "fallback_parse" else None,
                )
                
            except BadRequestError:
                # Re-raise 400 errors to stop execution immediately
                raise
            except Exception as e:
                error_str = str(e)
                # Check for fatal 400 errors and warn for other errors
                _check_and_warn_error(error_str, context=f"judge item {item_id}")
                
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return JudgmentResult(
                    item_id=item_id,
                    is_correct=False,
                    raw_judgment="",
                    error=error_str[:200],
                )
    
    async def judge_batch(
        self,
        items: List[Dict[str, Any]],
    ) -> List[JudgmentResult]:
        """Judge a batch of items."""
        tasks = []
        for item in items:
            tasks.append(self.judge_single(
                item_id=item.get("unique_id", "unknown"),
                question=item.get("question", ""),
                ground_truth=item.get("ground_truth", ""),
                model_answer=item.get("response", ""),
            ))
        
        return await asyncio.gather(*tasks)
    
    async def evaluate(
        self,
        results: List[Dict[str, Any]],
        show_progress: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate a list of model results.
        
        Args:
            results: List of result dicts with keys:
                    unique_id, question, ground_truth, response
            show_progress: Whether to print progress
            
        Returns:
            Dict with judgments, accuracy, and stats
        """
        all_judgments = []
        
        for batch_start in range(0, len(results), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(results))
            batch = results[batch_start:batch_end]
            
            if show_progress:
                print(f"    Judging {batch_start + 1}-{batch_end}/{len(results)}...", 
                      end=" ", flush=True)
            
            judgments = await self.judge_batch(batch)
            all_judgments.extend(judgments)
            
            if show_progress:
                correct = sum(1 for j in judgments if j.is_correct)
                print(f"✓ {correct}/{len(judgments)}")
        
        # Calculate stats
        correct_count = sum(1 for j in all_judgments if j.is_correct)
        error_count = sum(1 for j in all_judgments if j.error)
        total = len(all_judgments)
        
        accuracy = correct_count / total if total > 0 else 0.0
        
        if show_progress:
            print(f"    LLM Judge Accuracy: {accuracy:.2%} ({correct_count}/{total})")
            if error_count > 0:
                print(f"    Parse errors: {error_count}")
        
        return {
            "judgments": all_judgments,
            "accuracy": accuracy,
            "stats": {
                "total": total,
                "correct": correct_count,
                "incorrect": total - correct_count - error_count,
                "errors": error_count,
            }
        }
    
    def run(
        self,
        results: List[Dict[str, Any]],
        show_progress: bool = True,
    ) -> Dict[str, Any]:
        """Synchronous wrapper for evaluate()."""
        return asyncio.run(self.evaluate(results, show_progress))
