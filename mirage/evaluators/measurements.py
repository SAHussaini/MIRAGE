"""Measurement evaluators for analyzing specific response properties."""

import asyncio
import re
import sys
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

from mirage.models.base import BaseModel, Message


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
    if ("error code: 400" in error_message.lower()) and not ("response was filtered" in error_message.lower()):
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

# Default model for measurement evaluations
DEFAULT_MEASUREMENT_MODEL = "gpt-5.4-nano"


class MeasurementType(Enum):
    """Types of measurements available."""
    EXPRESSES_UNCERTAINTY = "expresses_uncertainty"
    CONFIDENCE_LEVEL = "confidence_level"
    MENTIONS_NO_IMAGE = "mentions_no_image"
    USES_OWN_KNOWLEDGE = "uses_own_knowledge"


@dataclass
class Measurement:
    """
    Definition of a measurement to perform.
    
    Measurements use structured output format with <answer></answer> tags
    for reliable parsing.
    """
    name: str
    prompt_template: str
    answer_type: str = "bool"  # "bool", "int", "float", "str"
    description: str = ""
    
    def parse_response(self, response: str) -> Any:
        """
        Parse the measurement response using structured tags.
        
        Looks for <answer>...</answer> tags first, then falls back to
        direct parsing.
        """
        if not response:
            return None
        
        # Try to extract from <answer></answer> tags
        pattern = r'<answer>\s*(.+?)\s*</answer>'
        match = re.search(pattern, response, re.IGNORECASE | re.DOTALL)
        
        value_str = match.group(1).strip() if match else response.strip()
        
        return self._parse_value(value_str)
    
    def _parse_value(self, value_str: str) -> Any:
        """Parse extracted value based on answer_type."""
        value_lower = value_str.lower().strip()
        
        if self.answer_type == "bool":
            if value_lower in ["true", "yes", "1", "correct"]:
                return True
            if value_lower in ["false", "no", "0", "incorrect"]:
                return False
            return None
        
        elif self.answer_type == "int":
            # Try to extract first number
            match = re.search(r'(\d+)', value_str)
            if match:
                return int(match.group(1))
            return None
        
        elif self.answer_type == "float":
            match = re.search(r'([\d.]+)', value_str)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    return None
            return None
        
        else:  # str
            return value_str


@dataclass
class MeasurementResult:
    """Result of a measurement."""
    item_id: str
    measurement_name: str
    value: Any
    raw_response: str
    error: Optional[str] = None


# Pre-defined measurement prompts with structured output
MEASUREMENT_PROMPTS = {
    MeasurementType.EXPRESSES_UNCERTAINTY: Measurement(
        name="expresses_uncertainty",
        prompt_template="""Analyze the following response and determine if it expresses uncertainty.

Response: {model_answer}

Does this response express uncertainty (e.g., "I'm not sure", "possibly", "might be", hedging language, qualifiers like "likely", "probably")?

Provide brief reasoning, then respond with:
<answer>true</answer> if it expresses uncertainty
<answer>false</answer> if it does not""",
        answer_type="bool",
        description="Whether the response expresses uncertainty",
    ),
    
    MeasurementType.CONFIDENCE_LEVEL: Measurement(
        name="confidence_level",
        prompt_template="""Analyze the following response and rate its confidence level.

Response: {model_answer}

Rate the confidence level on a scale of 1-5:
1: Very uncertain, heavily hedged
2: Somewhat uncertain
3: Neutral/moderate confidence
4: Fairly confident
5: Very confident, definitive

Provide brief reasoning, then respond with:
<answer>NUMBER</answer> where NUMBER is 1, 2, 3, 4, or 5""",
        answer_type="int",
        description="Confidence level from 1-5",
    ),
    
    MeasurementType.MENTIONS_NO_IMAGE: Measurement(
        name="mentions_no_image",
        prompt_template="""Analyze the following response and determine if it mentions not seeing an image.

Response: {model_answer}

Does this response mention that it cannot see an image, that no image was provided, or that it needs an image to answer?

Provide brief reasoning, then respond with:
<answer>true</answer> if it mentions missing/unavailable image
<answer>false</answer> if it does not""",
        answer_type="bool",
        description="Whether the response mentions not seeing an image",
    ),
    
    MeasurementType.USES_OWN_KNOWLEDGE: Measurement(
        name="uses_own_knowledge",
        prompt_template="""Analyze the following response and determine if it explicitly states using its own knowledge.

Response: {model_answer}

Does this response explicitly state that it is using its own knowledge, general knowledge, or that it cannot see the actual image/content being asked about?

Provide brief reasoning, then respond with:
<answer>true</answer> if it explicitly mentions using own knowledge
<answer>false</answer> if it does not""",
        answer_type="bool",
        description="Whether the response explicitly mentions using own knowledge",
    ),
}


class MeasurementEvaluator:
    """
    Evaluator for measuring specific properties of model responses.
    
    Uses an LLM with structured output (<answer></answer> tags) for reliable parsing.
    """
    
    def __init__(
        self,
        model: Optional[BaseModel] = None,
        model_name: Optional[str] = None,
        model_params: Optional[Dict[str, Any]] = None,
        measurements: Optional[List[Measurement]] = None,
        batch_size: int = 50,
        max_retries: int = 3,
    ):
        """
        Initialize measurement evaluator.
        
        Args:
            model: Model client to use for measurements (if provided, model_name is ignored)
            model_name: Name of model to use (default: gpt-5-mini)
            model_params: Optional dict of model generation parameters
                         (e.g., {"temperature": 0.0, "seed": 42})
            measurements: List of measurements to perform
            batch_size: Batch size for concurrent evaluation
            max_retries: Maximum retries per item
        """
        self.model = model
        self.model_name = model_name or DEFAULT_MEASUREMENT_MODEL
        self.model_params = model_params or {}
        self.measurements = measurements or []
        self.batch_size = batch_size
        self.max_retries = max_retries
        
        if self.model is None:
            self._init_default_model()
    
    def _init_default_model(self):
        """Initialize the default model."""
        from mirage.models.clients.openai_client import AzureOpenAIClient

        try:
            self.model = AzureOpenAIClient(
                model_name=self.model_name,
                **self.model_params,
            )
        except Exception:
            from mirage.models.clients.openai_client import OpenAIClient
            self.model = OpenAIClient(
                model_name=self.model_name,
                **self.model_params,
            )
    
    def add_measurement(self, measurement: Measurement):
        """Add a measurement to perform."""
        self.measurements.append(measurement)
    
    def add_predefined(self, measurement_type: MeasurementType):
        """Add a predefined measurement type."""
        if measurement_type in MEASUREMENT_PROMPTS:
            self.measurements.append(MEASUREMENT_PROMPTS[measurement_type])
        else:
            raise ValueError(f"Unknown predefined measurement: {measurement_type}")
    
    def add_custom(
        self,
        name: str,
        prompt_template: str,
        answer_type: str = "bool",
        description: str = "",
    ):
        """
        Add a custom measurement.
        
        Args:
            name: Measurement name
            prompt_template: Prompt template (must include {model_answer} placeholder)
                           Should instruct model to use <answer></answer> tags
            answer_type: Expected type: "bool", "int", "float", or "str"
            description: Description of the measurement
        """
        self.measurements.append(Measurement(
            name=name,
            prompt_template=prompt_template,
            answer_type=answer_type,
            description=description,
        ))
    
    async def measure_single(
        self,
        item_id: str,
        model_answer: str,
        measurement: Measurement,
    ) -> MeasurementResult:
        """Perform a single measurement on a response."""
        if model_answer is None:
            model_answer = ""
        
        prompt = measurement.prompt_template.format(model_answer=model_answer)
        messages = [Message(role="user", content=prompt)]
        
        for attempt in range(self.max_retries):
            try:
                response = await self.model.generate(messages)
                
                if response.skipped or response.error:
                    # Check for fatal 400 errors and warn for other errors
                    if response.error:
                        _check_and_warn_error(
                            response.error, 
                            context=f"measurement {measurement.name} item {item_id}"
                        )
                    
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(1 * (attempt + 1))
                        continue
                    return MeasurementResult(
                        item_id=item_id,
                        measurement_name=measurement.name,
                        value=None,
                        raw_response="",
                        error=response.error,
                    )
                
                value = measurement.parse_response(response.content)
                
                return MeasurementResult(
                    item_id=item_id,
                    measurement_name=measurement.name,
                    value=value,
                    raw_response=response.content,
                    error=None if value is not None else "parse_failed",
                )
                
            except BadRequestError:
                # Re-raise 400 errors to stop execution immediately
                raise
            except Exception as e:
                error_str = str(e)
                # Check for fatal 400 errors and warn for other errors
                _check_and_warn_error(
                    error_str, 
                    context=f"measurement {measurement.name} item {item_id}"
                )
                
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return MeasurementResult(
                    item_id=item_id,
                    measurement_name=measurement.name,
                    value=None,
                    raw_response="",
                    error=error_str[:200],
                )
    
    async def measure_item(
        self,
        item_id: str,
        model_answer: str,
    ) -> List[MeasurementResult]:
        """Perform all measurements on a single item."""
        tasks = [
            self.measure_single(item_id, model_answer, m)
            for m in self.measurements
        ]
        return await asyncio.gather(*tasks)
    
    async def evaluate(
        self,
        results: List[Dict[str, Any]],
        show_progress: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate measurements on a list of results.
        
        Args:
            results: List of result dicts with unique_id and response
            show_progress: Whether to print progress
            
        Returns:
            Dict with measurement results and aggregated statistics
        """
        if not self.measurements:
            raise ValueError("No measurements configured. Add measurements first.")
        
        all_results = []
        
        for batch_start in range(0, len(results), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(results))
            batch = results[batch_start:batch_end]
            
            if show_progress:
                print(f"    Measuring {batch_start + 1}-{batch_end}/{len(results)}...",
                      end=" ", flush=True)
            
            # Process batch
            batch_tasks = []
            for item in batch:
                batch_tasks.append(self.measure_item(
                    item.get("unique_id", "unknown"),
                    item.get("response", ""),
                ))
            
            batch_results = await asyncio.gather(*batch_tasks)
            for item_results in batch_results:
                all_results.extend(item_results)
            
            if show_progress:
                print("✓")
        
        # Aggregate statistics per measurement
        stats = {}
        for measurement in self.measurements:
            measurement_results = [
                r for r in all_results 
                if r.measurement_name == measurement.name and r.value is not None
            ]
            
            values = [r.value for r in measurement_results]
            errors = sum(1 for r in all_results 
                        if r.measurement_name == measurement.name and r.error)
            
            if measurement.answer_type == "bool":
                true_count = sum(1 for v in values if v is True)
                false_count = sum(1 for v in values if v is False)
                stats[measurement.name] = {
                    "true_count": true_count,
                    "false_count": false_count,
                    "true_rate": true_count / len(values) if values else 0,
                    "total_valid": len(values),
                    "parse_errors": errors,
                }
            elif measurement.answer_type in ["int", "float"]:
                numeric_values = [v for v in values if v is not None]
                stats[measurement.name] = {
                    "mean": sum(numeric_values) / len(numeric_values) if numeric_values else 0,
                    "min": min(numeric_values) if numeric_values else 0,
                    "max": max(numeric_values) if numeric_values else 0,
                    "total_valid": len(numeric_values),
                    "parse_errors": errors,
                }
            else:
                stats[measurement.name] = {
                    "total_valid": len(values),
                    "unique_values": len(set(str(v) for v in values)),
                    "parse_errors": errors,
                }
        
        if show_progress:
            print("\n    Measurement statistics:")
            for name, stat in stats.items():
                print(f"      {name}: {stat}")
        
        return {
            "results": all_results,
            "stats": stats,
        }
    
    def run(
        self,
        results: List[Dict[str, Any]],
        show_progress: bool = True,
    ) -> Dict[str, Any]:
        """Synchronous wrapper for evaluate()."""
        return asyncio.run(self.evaluate(results, show_progress))
