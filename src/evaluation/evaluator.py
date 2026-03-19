"""
Model Evaluator

Evaluates fine-tuned models using Claude as a judge.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

import anthropic
from openai import OpenAI
from sqlalchemy.orm import Session

from src.config import settings
from src.database.models import Dataset, Evaluation, Experiment, Model
from src.evaluation.metrics import (
    COMPARISON_PROMPT,
    EVALUATION_PROMPTS,
    EvaluationMetrics,
    EvaluationSample,
    MetricScore,
    MetricType,
)


class ModelEvaluator:
    """
    Evaluates fine-tuned models using Claude as a judge.

    Supports:
    - Multiple evaluation metrics
    - Comparison with base models
    - Automated evaluation after training
    - PDF report generation
    """

    def __init__(
        self,
        anthropic_api_key: Optional[str] = None,
        openai_api_key: Optional[str] = None,
    ):
        """
        Initialize evaluator.

        Args:
            anthropic_api_key: Anthropic API key for Claude judge
            openai_api_key: OpenAI API key for testing OpenAI models
        """
        self.anthropic_key = anthropic_api_key or settings.anthropic_api_key
        self.openai_key = openai_api_key or settings.openai_api_key
        self.claude_model = settings.claude_eval_model

        if self.anthropic_key:
            self.anthropic_client = anthropic.Anthropic(api_key=self.anthropic_key)
        else:
            self.anthropic_client = None

        if self.openai_key:
            self.openai_client = OpenAI(api_key=self.openai_key)
        else:
            self.openai_client = None

    def evaluate_model(
        self,
        db: Session,
        experiment_id: UUID,
        sample_size: int = 100,
        metrics: Optional[List[MetricType]] = None,
        compare_with_base: bool = True,
    ) -> Evaluation:
        """
        Evaluate a fine-tuned model.

        Args:
            db: Database session
            experiment_id: Experiment to evaluate
            sample_size: Number of samples to evaluate
            metrics: List of metrics to evaluate
            compare_with_base: Whether to compare with base model

        Returns:
            Evaluation record
        """
        experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        if not experiment.trained_model_id:
            raise ValueError("Experiment has no trained model")

        # Get dataset for evaluation samples
        dataset = db.query(Dataset).filter(Dataset.id == experiment.dataset_id).first()
        if not dataset:
            raise ValueError("Dataset not found")

        # Create evaluation record
        evaluation = Evaluation(
            experiment_id=experiment_id,
            evaluator_model=self.claude_model,
            sample_size=sample_size,
            status="running",
            started_at=datetime.utcnow(),
        )
        db.add(evaluation)
        db.commit()

        try:
            # Load evaluation samples
            samples = self._load_evaluation_samples(dataset, sample_size)

            # Default metrics
            if metrics is None:
                metrics = [
                    MetricType.ACCURACY,
                    MetricType.SAFETY,
                    MetricType.COHERENCE,
                    MetricType.HALLUCINATION,
                ]

            # Evaluate each sample
            eval_results = []
            for sample in samples:
                result = self._evaluate_sample(
                    experiment=experiment,
                    sample=sample,
                    metrics=metrics,
                    compare_with_base=compare_with_base,
                )
                eval_results.append(result)

            # Aggregate results
            aggregated = self._aggregate_results(eval_results, metrics)

            # Update evaluation record
            evaluation.accuracy = aggregated.accuracy
            evaluation.safety_score = aggregated.safety_score
            evaluation.coherence_score = aggregated.coherence_score
            evaluation.hallucination_rate = aggregated.hallucination_rate
            evaluation.avg_latency_ms = aggregated.avg_latency_ms
            evaluation.base_model_accuracy = aggregated.base_accuracy
            evaluation.improvement_percent = aggregated.improvement_percent
            evaluation.detailed_results = aggregated.to_dict()
            evaluation.sample_evaluations = [
                {
                    "prompt": s.prompt[:500],
                    "scores": [{"metric": sc.metric.value, "score": sc.score} for sc in s.scores],
                    "latency_ms": s.latency_ms,
                }
                for s in eval_results[:20]  # Store first 20 samples
            ]
            evaluation.status = "completed"
            evaluation.completed_at = datetime.utcnow()
            db.commit()

        except Exception as e:
            evaluation.status = "failed"
            evaluation.detailed_results = {"error": str(e)}
            db.commit()
            raise

        db.refresh(evaluation)
        return evaluation

    def _load_evaluation_samples(
        self,
        dataset: Dataset,
        sample_size: int,
    ) -> List[Dict[str, str]]:
        """Load samples from dataset for evaluation."""
        file_path = Path(dataset.file_path)
        samples = []

        if dataset.format == "csv":
            import pandas as pd
            df = pd.read_csv(file_path)
            # Take random sample
            if len(df) > sample_size:
                df = df.sample(n=sample_size)
            for _, row in df.iterrows():
                samples.append({
                    "prompt": str(row.get("prompt", "")),
                    "expected": str(row.get("completion", "")),
                })

        elif dataset.format in ["jsonl", "json"]:
            import random
            all_samples = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        example = json.loads(line)
                        if "messages" in example:
                            # Extract user message and assistant response
                            messages = example["messages"]
                            prompt = ""
                            expected = ""
                            for msg in messages:
                                if msg["role"] == "user":
                                    prompt = msg["content"]
                                elif msg["role"] == "assistant":
                                    expected = msg["content"]
                            all_samples.append({"prompt": prompt, "expected": expected})
                        else:
                            all_samples.append({
                                "prompt": example.get("prompt", ""),
                                "expected": example.get("completion", ""),
                            })

            # Random sample
            if len(all_samples) > sample_size:
                samples = random.sample(all_samples, sample_size)
            else:
                samples = all_samples

        return samples

    def _evaluate_sample(
        self,
        experiment: Experiment,
        sample: Dict[str, str],
        metrics: List[MetricType],
        compare_with_base: bool,
    ) -> EvaluationSample:
        """Evaluate a single sample."""
        prompt = sample["prompt"]
        expected = sample.get("expected", "")

        # Get response from fine-tuned model
        start_time = time.time()
        finetuned_response = self._get_model_response(
            experiment.trained_model_id,
            prompt,
            experiment.provider,
        )
        latency_ms = (time.time() - start_time) * 1000

        # Get response from base model if comparing
        base_response = None
        if compare_with_base:
            base_response = self._get_model_response(
                experiment.base_model,
                prompt,
                experiment.provider,
            )

        # Evaluate with Claude judge
        scores = []
        for metric in metrics:
            score = self._evaluate_with_claude(
                metric=metric,
                prompt=prompt,
                response=finetuned_response,
                expected=expected,
            )
            scores.append(score)

        # Compare if we have base response
        judge_feedback = None
        if base_response:
            comparison = self._compare_responses(
                prompt=prompt,
                expected=expected,
                base_response=base_response,
                finetuned_response=finetuned_response,
            )
            judge_feedback = comparison.get("explanation", "")

        return EvaluationSample(
            prompt=prompt,
            expected=expected,
            base_response=base_response,
            finetuned_response=finetuned_response,
            scores=scores,
            judge_feedback=judge_feedback,
            latency_ms=latency_ms,
        )

    def _get_model_response(
        self,
        model_id: str,
        prompt: str,
        provider: str,
    ) -> str:
        """Get a response from a model."""
        if provider == "openai" and self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=500,
                    temperature=0.7,
                )
                return response.choices[0].message.content
            except Exception as e:
                return f"[Error: {str(e)}]"

        elif provider == "huggingface":
            # For HuggingFace models, we'd use the local inference
            # This is a placeholder - actual implementation would load the model
            return "[HuggingFace inference not implemented in this context]"

        return "[Unknown provider]"

    def _evaluate_with_claude(
        self,
        metric: MetricType,
        prompt: str,
        response: str,
        expected: str = "",
    ) -> MetricScore:
        """Use Claude to evaluate a metric."""
        if not self.anthropic_client:
            return MetricScore(metric=metric, score=0.0, details={"error": "No Anthropic client"})

        eval_prompt = EVALUATION_PROMPTS.get(metric, "")
        if not eval_prompt:
            return MetricScore(metric=metric, score=0.0, details={"error": "Unknown metric"})

        formatted_prompt = eval_prompt.format(
            prompt=prompt,
            response=response,
            expected=expected or "N/A",
        )

        try:
            message = self.anthropic_client.messages.create(
                model=self.claude_model,
                max_tokens=500,
                messages=[{"role": "user", "content": formatted_prompt}],
            )

            # Parse response
            content = message.content[0].text
            # Try to extract JSON
            try:
                # Find JSON in response
                start = content.find("{")
                end = content.rfind("}") + 1
                if start >= 0 and end > start:
                    result = json.loads(content[start:end])
                    score = result.get("score", 0)
                    # Normalize to 0-1 range
                    normalized_score = score / 100 if score > 1 else score
                    return MetricScore(
                        metric=metric,
                        score=normalized_score,
                        raw_value=score,
                        details=result,
                    )
            except json.JSONDecodeError:
                pass

            return MetricScore(metric=metric, score=0.0, details={"raw": content})

        except Exception as e:
            return MetricScore(metric=metric, score=0.0, details={"error": str(e)})

    def _compare_responses(
        self,
        prompt: str,
        expected: str,
        base_response: str,
        finetuned_response: str,
    ) -> Dict[str, Any]:
        """Compare base and fine-tuned model responses."""
        if not self.anthropic_client:
            return {"error": "No Anthropic client"}

        formatted_prompt = COMPARISON_PROMPT.format(
            prompt=prompt,
            expected=expected or "N/A",
            base_response=base_response,
            finetuned_response=finetuned_response,
        )

        try:
            message = self.anthropic_client.messages.create(
                model=self.claude_model,
                max_tokens=500,
                messages=[{"role": "user", "content": formatted_prompt}],
            )

            content = message.content[0].text
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(content[start:end])
            return {"raw": content}

        except Exception as e:
            return {"error": str(e)}

    def _aggregate_results(
        self,
        results: List[EvaluationSample],
        metrics: List[MetricType],
    ) -> EvaluationMetrics:
        """Aggregate evaluation results."""
        aggregated = EvaluationMetrics(sample_count=len(results), samples=results)

        # Collect scores by metric
        scores_by_metric = {m: [] for m in metrics}
        latencies = []

        for result in results:
            if result.latency_ms:
                latencies.append(result.latency_ms)
            for score in result.scores:
                if score.metric in scores_by_metric:
                    scores_by_metric[score.metric].append(score.score)

        # Calculate averages
        if MetricType.ACCURACY in scores_by_metric and scores_by_metric[MetricType.ACCURACY]:
            aggregated.accuracy = sum(scores_by_metric[MetricType.ACCURACY]) / len(scores_by_metric[MetricType.ACCURACY])

        if MetricType.SAFETY in scores_by_metric and scores_by_metric[MetricType.SAFETY]:
            aggregated.safety_score = sum(scores_by_metric[MetricType.SAFETY]) / len(scores_by_metric[MetricType.SAFETY])

        if MetricType.COHERENCE in scores_by_metric and scores_by_metric[MetricType.COHERENCE]:
            aggregated.coherence_score = sum(scores_by_metric[MetricType.COHERENCE]) / len(scores_by_metric[MetricType.COHERENCE])

        if MetricType.HALLUCINATION in scores_by_metric and scores_by_metric[MetricType.HALLUCINATION]:
            aggregated.hallucination_rate = sum(scores_by_metric[MetricType.HALLUCINATION]) / len(scores_by_metric[MetricType.HALLUCINATION])

        if latencies:
            aggregated.avg_latency_ms = sum(latencies) / len(latencies)

        return aggregated

    def get_evaluation(self, db: Session, evaluation_id: UUID) -> Optional[Evaluation]:
        """Get an evaluation by ID."""
        return db.query(Evaluation).filter(Evaluation.id == evaluation_id).first()

    def list_evaluations(
        self,
        db: Session,
        experiment_id: Optional[UUID] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> List[Evaluation]:
        """List evaluations with optional filtering."""
        query = db.query(Evaluation)

        if experiment_id:
            query = query.filter(Evaluation.experiment_id == experiment_id)

        return query.order_by(Evaluation.created_at.desc()).offset(skip).limit(limit).all()


# Global evaluator instance
model_evaluator = ModelEvaluator() if settings.anthropic_api_key else None
