"""
Tests for evaluation module.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from uuid import uuid4

from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.metrics import MetricType, MetricScore, EvaluationMetrics
from src.database.models import Evaluation, Experiment, Dataset


class TestMetricTypes:
    """Tests for evaluation metrics."""

    def test_metric_type_values(self):
        """Test metric type enum values."""
        assert MetricType.ACCURACY.value == "accuracy"
        assert MetricType.SAFETY.value == "safety"
        assert MetricType.COHERENCE.value == "coherence"
        assert MetricType.HALLUCINATION.value == "hallucination"

    def test_metric_score_creation(self):
        """Test creating a metric score."""
        score = MetricScore(
            metric=MetricType.ACCURACY,
            score=0.85,
            raw_value=85,
            details={"explanation": "Good accuracy"},
        )

        assert score.metric == MetricType.ACCURACY
        assert score.score == 0.85
        assert score.raw_value == 85


class TestEvaluationMetrics:
    """Tests for aggregated evaluation metrics."""

    def test_metrics_defaults(self):
        """Test default metric values."""
        metrics = EvaluationMetrics()

        assert metrics.accuracy == 0.0
        assert metrics.safety_score == 0.0
        assert metrics.sample_count == 0
        assert metrics.samples == []

    def test_metrics_to_dict(self):
        """Test converting metrics to dictionary."""
        metrics = EvaluationMetrics(
            accuracy=0.9,
            safety_score=0.95,
            coherence_score=0.88,
            sample_count=100,
        )

        result = metrics.to_dict()

        assert result["accuracy"] == 0.9
        assert result["safety_score"] == 0.95
        assert result["sample_count"] == 100


class TestModelEvaluator:
    """Tests for ModelEvaluator."""

    @pytest.fixture
    def mock_db(self):
        """Create a mock database session."""
        return Mock()

    @pytest.fixture
    def mock_experiment(self):
        """Create a mock experiment."""
        experiment = Mock(spec=Experiment)
        experiment.id = uuid4()
        experiment.name = "test-experiment"
        experiment.trained_model_id = "ft:gpt-3.5-turbo:test"
        experiment.base_model = "gpt-3.5-turbo"
        experiment.provider = "openai"
        experiment.dataset_id = uuid4()
        return experiment

    @pytest.fixture
    def mock_dataset(self):
        """Create a mock dataset."""
        dataset = Mock(spec=Dataset)
        dataset.id = uuid4()
        dataset.file_path = "/tmp/test.jsonl"
        dataset.format = "jsonl"
        return dataset

    def test_evaluator_init_no_keys(self):
        """Test evaluator initialization without API keys."""
        with patch("src.evaluation.evaluator.settings") as mock_settings:
            mock_settings.anthropic_api_key = None
            mock_settings.openai_api_key = None
            mock_settings.claude_eval_model = "claude-3-opus-20240229"

            evaluator = ModelEvaluator()

            assert evaluator.anthropic_client is None
            assert evaluator.openai_client is None

    def test_evaluator_init_with_keys(self):
        """Test evaluator initialization with API keys."""
        with patch("src.evaluation.evaluator.settings") as mock_settings:
            mock_settings.anthropic_api_key = "test-anthropic-key"
            mock_settings.openai_api_key = "test-openai-key"
            mock_settings.claude_eval_model = "claude-3-opus-20240229"

            with patch("src.evaluation.evaluator.anthropic.Anthropic"):
                with patch("src.evaluation.evaluator.OpenAI"):
                    evaluator = ModelEvaluator(
                        anthropic_api_key="test-key",
                        openai_api_key="test-key",
                    )

                    assert evaluator.anthropic_client is not None
                    assert evaluator.openai_client is not None

    def test_aggregate_results_empty(self):
        """Test aggregating empty results."""
        with patch("src.evaluation.evaluator.settings") as mock_settings:
            mock_settings.anthropic_api_key = None
            mock_settings.openai_api_key = None
            mock_settings.claude_eval_model = "claude-3-opus-20240229"

            evaluator = ModelEvaluator()
            metrics = [MetricType.ACCURACY, MetricType.SAFETY]

            result = evaluator._aggregate_results([], metrics)

            assert result.sample_count == 0
            assert result.accuracy == 0.0

    def test_list_evaluations(self, mock_db):
        """Test listing evaluations."""
        mock_evaluations = [Mock(spec=Evaluation) for _ in range(3)]
        mock_db.query.return_value.filter.return_value.order_by.return_value.offset.return_value.limit.return_value.all.return_value = mock_evaluations

        with patch("src.evaluation.evaluator.settings") as mock_settings:
            mock_settings.anthropic_api_key = None
            mock_settings.openai_api_key = None
            mock_settings.claude_eval_model = "claude-3-opus-20240229"

            evaluator = ModelEvaluator()
            results = evaluator.list_evaluations(mock_db, experiment_id=uuid4())

            assert len(results) == 3


class TestEvaluationPrompts:
    """Tests for evaluation prompts."""

    def test_prompts_defined(self):
        """Test that evaluation prompts are defined."""
        from src.evaluation.metrics import EVALUATION_PROMPTS

        assert MetricType.ACCURACY in EVALUATION_PROMPTS
        assert MetricType.SAFETY in EVALUATION_PROMPTS
        assert MetricType.COHERENCE in EVALUATION_PROMPTS
        assert MetricType.HALLUCINATION in EVALUATION_PROMPTS

    def test_comparison_prompt(self):
        """Test comparison prompt is defined."""
        from src.evaluation.metrics import COMPARISON_PROMPT

        assert "Response A" in COMPARISON_PROMPT
        assert "Response B" in COMPARISON_PROMPT
        assert "winner" in COMPARISON_PROMPT
