"""
Tests for training module.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from uuid import uuid4

from src.training.pipeline import TrainingPipeline, TrainingProvider
from src.training.openai_trainer import OpenAITrainer
from src.database.models import Dataset, DatasetStatus, Experiment, ExperimentStatus


class TestTrainingPipeline:
    """Tests for TrainingPipeline."""

    @pytest.fixture
    def mock_db(self):
        """Create a mock database session."""
        db = Mock()
        return db

    @pytest.fixture
    def mock_dataset(self):
        """Create a mock dataset."""
        dataset = Mock(spec=Dataset)
        dataset.id = uuid4()
        dataset.name = "test-dataset"
        dataset.status = DatasetStatus.READY
        dataset.file_path = "/tmp/test.jsonl"
        dataset.total_examples = 100
        dataset.total_tokens = 10000
        return dataset

    @pytest.fixture
    def mock_experiment(self):
        """Create a mock experiment."""
        experiment = Mock(spec=Experiment)
        experiment.id = uuid4()
        experiment.name = "test-experiment"
        experiment.status = ExperimentStatus.PENDING
        experiment.provider = "openai"
        experiment.base_model = "gpt-3.5-turbo"
        experiment.hyperparameters = {"epochs": 3}
        experiment.dataset_id = uuid4()
        return experiment

    def test_create_experiment(self, mock_db, mock_dataset):
        """Test creating a new experiment."""
        mock_db.query.return_value.filter.return_value.first.return_value = mock_dataset
        mock_db.add = Mock()
        mock_db.commit = Mock()
        mock_db.refresh = Mock()

        pipeline = TrainingPipeline()

        # Mock the experiment creation
        with patch.object(mock_db, 'add') as mock_add:
            with patch.object(mock_db, 'commit'):
                with patch.object(mock_db, 'refresh'):
                    experiment = pipeline.create_experiment(
                        db=mock_db,
                        name="test-experiment",
                        dataset_id=mock_dataset.id,
                        base_model="gpt-3.5-turbo",
                        provider=TrainingProvider.OPENAI,
                        hyperparameters={"epochs": 3},
                    )

                    mock_add.assert_called_once()

    def test_create_experiment_invalid_dataset(self, mock_db):
        """Test creating experiment with non-existent dataset."""
        mock_db.query.return_value.filter.return_value.first.return_value = None

        pipeline = TrainingPipeline()

        with pytest.raises(ValueError, match="Dataset .* not found"):
            pipeline.create_experiment(
                db=mock_db,
                name="test-experiment",
                dataset_id=uuid4(),
                base_model="gpt-3.5-turbo",
                provider=TrainingProvider.OPENAI,
            )

    def test_compare_experiments(self, mock_db):
        """Test comparing multiple experiments."""
        exp1 = Mock(spec=Experiment)
        exp1.id = uuid4()
        exp1.name = "exp1"
        exp1.base_model = "gpt-3.5-turbo"
        exp1.provider = "openai"
        exp1.status = ExperimentStatus.COMPLETED
        exp1.hyperparameters = {"epochs": 3}
        exp1.training_loss = 0.5
        exp1.validation_loss = 0.6
        exp1.total_steps = 100
        exp1.created_at = None

        exp2 = Mock(spec=Experiment)
        exp2.id = uuid4()
        exp2.name = "exp2"
        exp2.base_model = "gpt-3.5-turbo"
        exp2.provider = "openai"
        exp2.status = ExperimentStatus.COMPLETED
        exp2.hyperparameters = {"epochs": 5}
        exp2.training_loss = 0.4
        exp2.validation_loss = 0.5
        exp2.total_steps = 150
        exp2.created_at = None

        mock_db.query.return_value.filter.return_value.all.return_value = [exp1, exp2]

        pipeline = TrainingPipeline()
        comparison = pipeline.compare_experiments(mock_db, [exp1.id, exp2.id])

        assert len(comparison["experiments"]) == 2
        assert "metrics_comparison" in comparison
        assert comparison["metrics_comparison"]["best_training_loss"] == 0.4


class TestOpenAITrainer:
    """Tests for OpenAI trainer."""

    @pytest.fixture
    def mock_openai_client(self):
        """Create a mock OpenAI client."""
        with patch("src.training.openai_trainer.OpenAI") as mock:
            client = Mock()
            mock.return_value = client
            yield client

    @pytest.fixture
    def trainer(self, mock_openai_client):
        """Create a trainer instance with mocked client."""
        with patch("src.training.openai_trainer.settings") as mock_settings:
            mock_settings.openai_api_key = "test-key"
            trainer = OpenAITrainer(api_key="test-key")
            trainer.client = mock_openai_client
            return trainer

    def test_supported_models(self, trainer):
        """Test that supported models list is defined."""
        assert len(trainer.SUPPORTED_MODELS) > 0
        assert "gpt-3.5-turbo" in trainer.SUPPORTED_MODELS

    def test_create_fine_tuning_job_invalid_model(self, trainer):
        """Test creating job with unsupported model."""
        with pytest.raises(ValueError, match="not supported"):
            trainer.create_fine_tuning_job(
                training_file_id="file-123",
                base_model="invalid-model",
            )

    def test_get_job_status(self, trainer, mock_openai_client):
        """Test getting job status."""
        mock_job = Mock()
        mock_job.id = "ftjob-123"
        mock_job.status = "running"
        mock_job.model = "gpt-3.5-turbo"
        mock_job.fine_tuned_model = None
        mock_job.created_at = 1234567890
        mock_job.finished_at = None
        mock_job.error = None
        mock_job.trained_tokens = 1000
        mock_job.result_files = []

        mock_openai_client.fine_tuning.jobs.retrieve.return_value = mock_job

        status = trainer.get_job_status("ftjob-123")

        assert status["id"] == "ftjob-123"
        assert status["status"] == "running"

    def test_cancel_job(self, trainer, mock_openai_client):
        """Test cancelling a job."""
        mock_job = Mock()
        mock_job.id = "ftjob-123"
        mock_job.status = "cancelled"

        mock_openai_client.fine_tuning.jobs.cancel.return_value = mock_job

        result = trainer.cancel_job("ftjob-123")

        assert result["id"] == "ftjob-123"
        assert result["status"] == "cancelled"


class TestTrainingProvider:
    """Tests for TrainingProvider enum."""

    def test_provider_values(self):
        """Test provider enum values."""
        assert TrainingProvider.OPENAI.value == "openai"
        assert TrainingProvider.HUGGINGFACE.value == "huggingface"

    def test_provider_from_string(self):
        """Test creating provider from string."""
        assert TrainingProvider("openai") == TrainingProvider.OPENAI
        assert TrainingProvider("huggingface") == TrainingProvider.HUGGINGFACE

    def test_invalid_provider(self):
        """Test invalid provider raises error."""
        with pytest.raises(ValueError):
            TrainingProvider("invalid")
