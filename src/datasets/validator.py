"""
Dataset Validator

Validates and cleans datasets for fine-tuning.
Supports CSV, JSONL, and TXT formats.
"""

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import tiktoken

from src.config import settings


class DatasetFormat(str, Enum):
    """Supported dataset formats."""
    CSV = "csv"
    JSONL = "jsonl"
    TXT = "txt"


@dataclass
class ValidationError:
    """Represents a validation error."""
    row: int
    field: str
    message: str
    severity: str = "error"  # error, warning


@dataclass
class ValidationResult:
    """Result of dataset validation."""
    is_valid: bool
    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationError] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetStatistics:
    """Statistics about a dataset."""
    total_examples: int = 0
    total_tokens: int = 0
    avg_tokens_per_example: float = 0.0
    min_tokens: int = 0
    max_tokens: int = 0
    token_distribution: Dict[str, int] = field(default_factory=dict)
    prompt_avg_tokens: float = 0.0
    completion_avg_tokens: float = 0.0


class DatasetValidator:
    """
    Validates datasets for LLM fine-tuning.

    Handles CSV, JSONL, and TXT formats with comprehensive validation
    and automatic cleaning capabilities.
    """

    # OpenAI's recommended limits
    MAX_TOKENS_PER_EXAMPLE = 4096
    MIN_EXAMPLES = 10
    RECOMMENDED_MIN_EXAMPLES = 50

    def __init__(self, encoding_name: str = "cl100k_base"):
        """
        Initialize validator.

        Args:
            encoding_name: Tiktoken encoding to use for token counting.
        """
        self.encoding = tiktoken.get_encoding(encoding_name)

    def detect_format(self, file_path: Path) -> DatasetFormat:
        """Detect the format of a dataset file."""
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            return DatasetFormat.CSV
        elif suffix in [".jsonl", ".json"]:
            return DatasetFormat.JSONL
        elif suffix == ".txt":
            return DatasetFormat.TXT
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string."""
        return len(self.encoding.encode(text))

    def validate(self, file_path: Path) -> ValidationResult:
        """
        Validate a dataset file.

        Args:
            file_path: Path to the dataset file.

        Returns:
            ValidationResult with validation status and details.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            return ValidationResult(
                is_valid=False,
                errors=[ValidationError(0, "file", "File does not exist")]
            )

        format_type = self.detect_format(file_path)

        if format_type == DatasetFormat.CSV:
            return self._validate_csv(file_path)
        elif format_type == DatasetFormat.JSONL:
            return self._validate_jsonl(file_path)
        elif format_type == DatasetFormat.TXT:
            return self._validate_txt(file_path)

    def _validate_csv(self, file_path: Path) -> ValidationResult:
        """Validate a CSV dataset."""
        errors = []
        warnings = []

        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            return ValidationResult(
                is_valid=False,
                errors=[ValidationError(0, "file", f"Failed to parse CSV: {str(e)}")]
            )

        # Check required columns
        required_cols = {"prompt", "completion"}
        optional_cols = {"system", "messages"}

        has_prompt_completion = required_cols.issubset(set(df.columns))
        has_messages = "messages" in df.columns

        if not has_prompt_completion and not has_messages:
            errors.append(ValidationError(
                0, "columns",
                f"CSV must have either 'prompt'/'completion' columns or 'messages' column. "
                f"Found: {list(df.columns)}"
            ))
            return ValidationResult(is_valid=False, errors=errors)

        # Validate each row
        stats = self._calculate_stats_csv(df, has_prompt_completion)

        for idx, row in df.iterrows():
            row_errors = self._validate_row(idx, row, has_prompt_completion)
            errors.extend([e for e in row_errors if e.severity == "error"])
            warnings.extend([e for e in row_errors if e.severity == "warning"])

        # Check minimum examples
        if len(df) < self.MIN_EXAMPLES:
            errors.append(ValidationError(
                0, "count",
                f"Dataset has {len(df)} examples, minimum required is {self.MIN_EXAMPLES}"
            ))

        if len(df) < self.RECOMMENDED_MIN_EXAMPLES:
            warnings.append(ValidationError(
                0, "count",
                f"Dataset has {len(df)} examples, recommended minimum is {self.RECOMMENDED_MIN_EXAMPLES}",
                severity="warning"
            ))

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            stats=stats
        )

    def _validate_jsonl(self, file_path: Path) -> ValidationResult:
        """Validate a JSONL dataset."""
        errors = []
        warnings = []
        examples = []

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if not line.strip():
                        continue
                    try:
                        example = json.loads(line)
                        examples.append(example)

                        # Validate structure
                        row_errors = self._validate_jsonl_example(idx, example)
                        errors.extend([e for e in row_errors if e.severity == "error"])
                        warnings.extend([e for e in row_errors if e.severity == "warning"])

                    except json.JSONDecodeError as e:
                        errors.append(ValidationError(
                            idx, "json", f"Invalid JSON on line {idx + 1}: {str(e)}"
                        ))
        except Exception as e:
            return ValidationResult(
                is_valid=False,
                errors=[ValidationError(0, "file", f"Failed to read file: {str(e)}")]
            )

        # Calculate stats
        stats = self._calculate_stats_jsonl(examples)

        # Check minimum examples
        if len(examples) < self.MIN_EXAMPLES:
            errors.append(ValidationError(
                0, "count",
                f"Dataset has {len(examples)} examples, minimum required is {self.MIN_EXAMPLES}"
            ))

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            stats=stats
        )

    def _validate_txt(self, file_path: Path) -> ValidationResult:
        """Validate a TXT dataset (newline-separated examples)."""
        errors = []
        warnings = []
        examples = []

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                # Split by double newline or separator
                examples = [ex.strip() for ex in re.split(r'\n\n+|---+', content) if ex.strip()]
        except Exception as e:
            return ValidationResult(
                is_valid=False,
                errors=[ValidationError(0, "file", f"Failed to read file: {str(e)}")]
            )

        # Check each example
        token_counts = []
        for idx, example in enumerate(examples):
            tokens = self.count_tokens(example)
            token_counts.append(tokens)

            if tokens > self.MAX_TOKENS_PER_EXAMPLE:
                warnings.append(ValidationError(
                    idx, "tokens",
                    f"Example {idx + 1} has {tokens} tokens, exceeds {self.MAX_TOKENS_PER_EXAMPLE}",
                    severity="warning"
                ))

            if len(example) < 10:
                warnings.append(ValidationError(
                    idx, "length",
                    f"Example {idx + 1} is very short ({len(example)} chars)",
                    severity="warning"
                ))

        stats = {
            "total_examples": len(examples),
            "total_tokens": sum(token_counts),
            "avg_tokens_per_example": sum(token_counts) / len(token_counts) if token_counts else 0,
            "min_tokens": min(token_counts) if token_counts else 0,
            "max_tokens": max(token_counts) if token_counts else 0,
        }

        if len(examples) < self.MIN_EXAMPLES:
            errors.append(ValidationError(
                0, "count",
                f"Dataset has {len(examples)} examples, minimum required is {self.MIN_EXAMPLES}"
            ))

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            stats=stats
        )

    def _validate_row(self, idx: int, row: pd.Series, is_prompt_completion: bool) -> List[ValidationError]:
        """Validate a single row in CSV format."""
        errors = []

        if is_prompt_completion:
            prompt = str(row.get("prompt", ""))
            completion = str(row.get("completion", ""))

            if not prompt.strip():
                errors.append(ValidationError(idx, "prompt", "Empty prompt"))
            if not completion.strip():
                errors.append(ValidationError(idx, "completion", "Empty completion"))

            total_tokens = self.count_tokens(prompt) + self.count_tokens(completion)
            if total_tokens > self.MAX_TOKENS_PER_EXAMPLE:
                errors.append(ValidationError(
                    idx, "tokens",
                    f"Total tokens ({total_tokens}) exceeds limit ({self.MAX_TOKENS_PER_EXAMPLE})",
                    severity="warning"
                ))
        else:
            messages = row.get("messages")
            if pd.isna(messages) or not messages:
                errors.append(ValidationError(idx, "messages", "Empty messages"))

        return errors

    def _validate_jsonl_example(self, idx: int, example: dict) -> List[ValidationError]:
        """Validate a single JSONL example."""
        errors = []

        # Check for OpenAI chat format
        if "messages" in example:
            messages = example["messages"]
            if not isinstance(messages, list):
                errors.append(ValidationError(
                    idx, "messages", "messages must be a list"
                ))
            else:
                total_tokens = 0
                for msg_idx, msg in enumerate(messages):
                    if not isinstance(msg, dict):
                        errors.append(ValidationError(
                            idx, f"messages[{msg_idx}]", "Each message must be a dict"
                        ))
                        continue

                    role = msg.get("role")
                    content = msg.get("content", "")

                    if role not in ["system", "user", "assistant"]:
                        errors.append(ValidationError(
                            idx, f"messages[{msg_idx}].role",
                            f"Invalid role: {role}. Must be system, user, or assistant"
                        ))

                    if not content.strip():
                        errors.append(ValidationError(
                            idx, f"messages[{msg_idx}].content",
                            "Empty message content",
                            severity="warning"
                        ))

                    total_tokens += self.count_tokens(content)

                if total_tokens > self.MAX_TOKENS_PER_EXAMPLE:
                    errors.append(ValidationError(
                        idx, "tokens",
                        f"Total tokens ({total_tokens}) exceeds limit",
                        severity="warning"
                    ))

        # Check for prompt/completion format
        elif "prompt" in example or "completion" in example:
            prompt = example.get("prompt", "")
            completion = example.get("completion", "")

            if not prompt:
                errors.append(ValidationError(idx, "prompt", "Missing prompt"))
            if not completion:
                errors.append(ValidationError(idx, "completion", "Missing completion"))

        else:
            errors.append(ValidationError(
                idx, "format",
                "Example must have either 'messages' or 'prompt'/'completion' fields"
            ))

        return errors

    def _calculate_stats_csv(self, df: pd.DataFrame, is_prompt_completion: bool) -> dict:
        """Calculate statistics for a CSV dataset."""
        token_counts = []

        if is_prompt_completion:
            prompt_tokens = []
            completion_tokens = []

            for _, row in df.iterrows():
                p_tokens = self.count_tokens(str(row.get("prompt", "")))
                c_tokens = self.count_tokens(str(row.get("completion", "")))
                prompt_tokens.append(p_tokens)
                completion_tokens.append(c_tokens)
                token_counts.append(p_tokens + c_tokens)

            return {
                "total_examples": len(df),
                "total_tokens": sum(token_counts),
                "avg_tokens_per_example": sum(token_counts) / len(token_counts) if token_counts else 0,
                "min_tokens": min(token_counts) if token_counts else 0,
                "max_tokens": max(token_counts) if token_counts else 0,
                "prompt_avg_tokens": sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else 0,
                "completion_avg_tokens": sum(completion_tokens) / len(completion_tokens) if completion_tokens else 0,
            }
        else:
            return {
                "total_examples": len(df),
                "total_tokens": 0,
                "avg_tokens_per_example": 0,
            }

    def _calculate_stats_jsonl(self, examples: List[dict]) -> dict:
        """Calculate statistics for a JSONL dataset."""
        if not examples:
            return {"total_examples": 0, "total_tokens": 0}

        token_counts = []
        for example in examples:
            if "messages" in example:
                tokens = sum(
                    self.count_tokens(msg.get("content", ""))
                    for msg in example["messages"]
                )
            else:
                tokens = (
                    self.count_tokens(example.get("prompt", "")) +
                    self.count_tokens(example.get("completion", ""))
                )
            token_counts.append(tokens)

        return {
            "total_examples": len(examples),
            "total_tokens": sum(token_counts),
            "avg_tokens_per_example": sum(token_counts) / len(token_counts),
            "min_tokens": min(token_counts),
            "max_tokens": max(token_counts),
        }

    def clean_dataset(self, file_path: Path, output_path: Path) -> Tuple[Path, dict]:
        """
        Clean and normalize a dataset.

        Removes empty rows, trims whitespace, and fixes common issues.

        Args:
            file_path: Input file path
            output_path: Output file path

        Returns:
            Tuple of (output_path, cleaning_stats)
        """
        file_path = Path(file_path)
        output_path = Path(output_path)
        format_type = self.detect_format(file_path)

        stats = {
            "original_count": 0,
            "cleaned_count": 0,
            "removed_empty": 0,
            "trimmed": 0,
        }

        if format_type == DatasetFormat.CSV:
            df = pd.read_csv(file_path)
            stats["original_count"] = len(df)

            # Remove empty rows
            df = df.dropna(subset=["prompt", "completion"], how="all")
            stats["removed_empty"] = stats["original_count"] - len(df)

            # Trim whitespace
            for col in ["prompt", "completion", "system"]:
                if col in df.columns:
                    df[col] = df[col].astype(str).str.strip()
                    stats["trimmed"] += (df[col] != df[col]).sum()

            # Remove rows where both prompt and completion are just whitespace
            df = df[
                (df["prompt"].str.len() > 0) & (df["completion"].str.len() > 0)
            ]
            stats["cleaned_count"] = len(df)

            df.to_csv(output_path, index=False)

        elif format_type == DatasetFormat.JSONL:
            cleaned_examples = []

            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    stats["original_count"] += 1

                    try:
                        example = json.loads(line)
                        cleaned = self._clean_jsonl_example(example)
                        if cleaned:
                            cleaned_examples.append(cleaned)
                    except json.JSONDecodeError:
                        stats["removed_empty"] += 1

            stats["cleaned_count"] = len(cleaned_examples)
            stats["removed_empty"] = stats["original_count"] - stats["cleaned_count"]

            with open(output_path, "w", encoding="utf-8") as f:
                for example in cleaned_examples:
                    f.write(json.dumps(example) + "\n")

        return output_path, stats

    def _clean_jsonl_example(self, example: dict) -> Optional[dict]:
        """Clean a single JSONL example."""
        if "messages" in example:
            messages = example["messages"]
            cleaned_messages = []
            for msg in messages:
                content = msg.get("content", "").strip()
                if content:
                    cleaned_messages.append({
                        "role": msg.get("role", "user"),
                        "content": content
                    })
            if cleaned_messages:
                return {"messages": cleaned_messages}
            return None
        else:
            prompt = example.get("prompt", "").strip()
            completion = example.get("completion", "").strip()
            if prompt and completion:
                return {"prompt": prompt, "completion": completion}
            return None

    def convert_to_openai_format(self, file_path: Path, output_path: Path) -> Path:
        """
        Convert dataset to OpenAI fine-tuning format (chat completions).

        Args:
            file_path: Input file path
            output_path: Output JSONL path

        Returns:
            Path to converted file
        """
        file_path = Path(file_path)
        output_path = Path(output_path)
        format_type = self.detect_format(file_path)

        examples = []

        if format_type == DatasetFormat.CSV:
            df = pd.read_csv(file_path)
            for _, row in df.iterrows():
                messages = []
                if "system" in row and pd.notna(row["system"]):
                    messages.append({"role": "system", "content": str(row["system"]).strip()})
                messages.append({"role": "user", "content": str(row["prompt"]).strip()})
                messages.append({"role": "assistant", "content": str(row["completion"]).strip()})
                examples.append({"messages": messages})

        elif format_type == DatasetFormat.JSONL:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    example = json.loads(line)
                    if "messages" in example:
                        examples.append(example)
                    else:
                        messages = [
                            {"role": "user", "content": example.get("prompt", "")},
                            {"role": "assistant", "content": example.get("completion", "")}
                        ]
                        examples.append({"messages": messages})

        elif format_type == DatasetFormat.TXT:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                parts = re.split(r'\n\n+|---+', content)
                for part in parts:
                    if part.strip():
                        # For TXT, assume each part is a completion example
                        examples.append({
                            "messages": [
                                {"role": "user", "content": "Continue the text:"},
                                {"role": "assistant", "content": part.strip()}
                            ]
                        })

        # Write output
        with open(output_path, "w", encoding="utf-8") as f:
            for example in examples:
                f.write(json.dumps(example) + "\n")

        return output_path
