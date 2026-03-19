"""
Training Pipeline

Orchestrates the fine-tuning process across different providers.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from src.config import settings
from src.database.models import Dataset, Experiment, ExperimentStatus, Model, ModelStatus
from src.training.openai_trainer import OpenAITrainer
from src.training.huggingface_trainer import HuggingFaceTrainer


class TrainingProvider(str, Enum):
    """Supported training providers."""
    OPENAI = "openai"
    HUGGINGFACE = "huggingface"


class TrainingPipeline:
    """
    Unified training pipeline for all providers.

    Handles:
    - Experiment creation
    - Training job submission
    - Status monitoring
    - Model registration
    """

    def __init__(self):
        """Initialize pipeline with available trainers."""
        self.openai_trainer = None
        self.huggingface_trainer = None

        if settings.openai_api_key:
            self.openai_trainer = OpenAITrainer()

        if settings.huggingface_token:
            self.huggingface_trainer = HuggingFaceTrainer()

    def create_experiment(
        self,
        db: Session,
        name: str,
        dataset_id: UUID,
        base_model: str,
        provider: TrainingProvider,
        hyperparameters: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Experiment:
        """
        Create a new training experiment.

        Args:
            db: Database session
            name: Experiment name
            dataset_id: ID of the training dataset
            base_model: Base model to fine-tune
            provider: Training provider (openai or huggingface)
            hyperparameters: Training hyperparameters
            description: Optional description
            tags: Optional list of tags

        Returns:
            Created Experiment model
        """
        # Verify dataset exists
        dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        if not dataset:
            raise ValueError(f"Dataset {dataset_id} not found")

        # Set default hyperparameters
        default_hp = {
            "epochs": settings.default_epochs,
            "batch_size": settings.default_batch_size,
            "learning_rate": settings.default_learning_rate,
        }
        if hyperparameters:
            default_hp.update(hyperparameters)

        # Create experiment
        experiment = Experiment(
            name=name,
            description=description,
            dataset_id=dataset_id,
            base_model=base_model,
            provider=provider.value,
            hyperparameters=default_hp,
            status=ExperimentStatus.PENDING,
            tags=tags or [],
        )

        db.add(experiment)
        db.commit()
        db.refresh(experiment)
        return experiment

    def start_training(
        self,
        db: Session,
        experiment_id: UUID,
    ) -> Experiment:
        """
        Start training for an experiment.

        Args:
            db: Database session
            experiment_id: Experiment ID

        Returns:
            Updated experiment
        """
        experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        if experiment.status not in [ExperimentStatus.PENDING, ExperimentStatus.FAILED]:
            raise ValueError(f"Experiment cannot be started (status: {experiment.status})")

        dataset = db.query(Dataset).filter(Dataset.id == experiment.dataset_id).first()
        if not dataset:
            raise ValueError("Dataset not found")

        provider = TrainingProvider(experiment.provider)

        try:
            experiment.status = ExperimentStatus.QUEUED
            experiment.started_at = datetime.utcnow()
            db.commit()

            if provider == TrainingProvider.OPENAI:
                result = self._start_openai_training(experiment, dataset)
            elif provider == TrainingProvider.HUGGINGFACE:
                result = self._start_huggingface_training(experiment, dataset)
            else:
                raise ValueError(f"Unsupported provider: {provider}")

            # Update experiment with job info
            experiment.external_job_id = result.get("job_id")
            experiment.status = ExperimentStatus.RUNNING
            db.commit()

        except Exception as e:
            experiment.status = ExperimentStatus.FAILED
            experiment.error_message = str(e)
            db.commit()
            raise

        db.refresh(experiment)
        return experiment

    def _start_openai_training(
        self,
        experiment: Experiment,
        dataset: Dataset,
    ) -> Dict[str, Any]:
        """Start OpenAI fine-tuning job."""
        if not self.openai_trainer:
            raise ValueError("OpenAI trainer not configured")

        # Upload dataset to OpenAI
        file_id = self.openai_trainer.prepare_dataset(dataset)

        # Create fine-tuning job
        job = self.openai_trainer.create_fine_tuning_job(
            training_file_id=file_id,
            base_model=experiment.base_model,
            hyperparameters=experiment.hyperparameters,
            suffix=experiment.name.lower().replace(" ", "-")[:18],
        )

        return {
            "job_id": job["id"],
            "file_id": file_id,
        }

    def _start_huggingface_training(
        self,
        experiment: Experiment,
        dataset: Dataset,
    ) -> Dict[str, Any]:
        """Start Hugging Face training job."""
        if not self.huggingface_trainer:
            raise ValueError("Hugging Face trainer not configured")

        # For HuggingFace, training is synchronous within Celery task
        # Return a placeholder job ID
        return {
            "job_id": f"hf-{experiment.id}",
        }

    def cancel_training(
        self,
        db: Session,
        experiment_id: UUID,
    ) -> Experiment:
        """
        Cancel a running training job.

        Args:
            db: Database session
            experiment_id: Experiment ID

        Returns:
            Updated experiment
        """
        experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        if experiment.status not in [ExperimentStatus.QUEUED, ExperimentStatus.RUNNING]:
            raise ValueError(f"Experiment cannot be cancelled (status: {experiment.status})")

        provider = TrainingProvider(experiment.provider)

        try:
            if provider == TrainingProvider.OPENAI and experiment.external_job_id:
                self.openai_trainer.cancel_job(experiment.external_job_id)

            experiment.status = ExperimentStatus.CANCELLED
            experiment.completed_at = datetime.utcnow()
            db.commit()

        except Exception as e:
            experiment.error_message = f"Cancel failed: {str(e)}"
            db.commit()
            raise

        db.refresh(experiment)
        return experiment

    def sync_status(
        self,
        db: Session,
        experiment_id: UUID,
    ) -> Experiment:
        """
        Sync experiment status with the training provider.

        Args:
            db: Database session
            experiment_id: Experiment ID

        Returns:
            Updated experiment
        """
        experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        if experiment.status not in [ExperimentStatus.QUEUED, ExperimentStatus.RUNNING]:
            return experiment

        provider = TrainingProvider(experiment.provider)

        if provider == TrainingProvider.OPENAI:
            return self.openai_trainer.sync_experiment_status(db, experiment)

        return experiment

    def register_model(
        self,
        db: Session,
        experiment_id: UUID,
        name: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Model:
        """
        Register a trained model in the registry.

        Args:
            db: Database session
            experiment_id: Completed experiment ID
            name: Optional model name (defaults to experiment name)
            description: Optional description

        Returns:
            Created Model
        """
        experiment = db.query(Experiment).filter(Experiment.id == experiment_id).first()
        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        if experiment.status != ExperimentStatus.COMPLETED:
            raise ValueError("Experiment must be completed before registering model")

        if not experiment.trained_model_id:
            raise ValueError("No trained model ID found")

        # Check for existing model versions
        model_name = name or experiment.name
        existing = db.query(Model).filter(Model.name == model_name).order_by(
            Model.version.desc()
        ).first()
        version = (existing.version + 1) if existing else 1

        # Get dataset info
        dataset = db.query(Dataset).filter(Dataset.id == experiment.dataset_id).first()
        dataset_info = {
            "id": str(dataset.id),
            "name": dataset.name,
            "total_examples": dataset.total_examples,
            "total_tokens": dataset.total_tokens,
        } if dataset else {}

        # Create model
        model = Model(
            name=model_name,
            version=version,
            description=description or experiment.description,
            experiment_id=experiment.id,
            base_model=experiment.base_model,
            provider=experiment.provider,
            external_model_id=experiment.trained_model_id,
            status=ModelStatus.STAGING,
            hyperparameters=experiment.hyperparameters,
            training_metrics={
                "training_loss": experiment.training_loss,
                "validation_loss": experiment.validation_loss,
                "total_steps": experiment.total_steps,
            },
            dataset_info=dataset_info,
            tags=experiment.tags,
        )

        db.add(model)
        db.commit()
        db.refresh(model)
        return model

    def get_experiment(self, db: Session, experiment_id: UUID) -> Optional[Experiment]:
        """Get an experiment by ID."""
        return db.query(Experiment).filter(Experiment.id == experiment_id).first()

    def list_experiments(
        self,
        db: Session,
        status: Optional[ExperimentStatus] = None,
        provider: Optional[TrainingProvider] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> List[Experiment]:
        """
        List experiments with optional filtering.

        Args:
            db: Database session
            status: Filter by status
            provider: Filter by provider
            skip: Records to skip
            limit: Max records to return

        Returns:
            List of experiments
        """
        query = db.query(Experiment)

        if status:
            query = query.filter(Experiment.status == status)
        if provider:
            query = query.filter(Experiment.provider == provider.value)

        return query.order_by(Experiment.created_at.desc()).offset(skip).limit(limit).all()

    def compare_experiments(
        self,
        db: Session,
        experiment_ids: List[UUID],
    ) -> Dict[str, Any]:
        """
        Compare multiple experiments.

        Args:
            db: Database session
            experiment_ids: List of experiment IDs to compare

        Returns:
            Comparison data
        """
        experiments = db.query(Experiment).filter(
            Experiment.id.in_(experiment_ids)
        ).all()

        comparison = {
            "experiments": [],
            "metrics_comparison": {},
        }

        for exp in experiments:
            comparison["experiments"].append({
                "id": str(exp.id),
                "name": exp.name,
                "base_model": exp.base_model,
                "provider": exp.provider,
                "status": exp.status.value,
                "hyperparameters": exp.hyperparameters,
                "training_loss": exp.training_loss,
                "validation_loss": exp.validation_loss,
                "total_steps": exp.total_steps,
                "created_at": exp.created_at.isoformat() if exp.created_at else None,
            })

        # Calculate metrics comparison
        losses = [e.training_loss for e in experiments if e.training_loss]
        if losses:
            comparison["metrics_comparison"] = {
                "best_training_loss": min(losses),
                "worst_training_loss": max(losses),
                "avg_training_loss": sum(losses) / len(losses),
            }

        return comparison


# Global pipeline instance
training_pipeline = TrainingPipeline()
