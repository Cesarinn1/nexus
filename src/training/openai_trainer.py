"""
OpenAI Fine-tuning Trainer

Handles fine-tuning jobs using OpenAI's API.
"""

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

import openai
from openai import OpenAI
from sqlalchemy.orm import Session

from src.config import settings
from src.database.models import Dataset, Experiment, ExperimentStatus
from src.datasets.validator import DatasetValidator


class OpenAITrainer:
    """
    Manages OpenAI fine-tuning jobs.

    Handles:
    - File upload to OpenAI
    - Fine-tuning job creation
    - Job status monitoring
    - Job cancellation
    """

    # Supported base models for fine-tuning
    SUPPORTED_MODELS = [
        "gpt-3.5-turbo",
        "gpt-3.5-turbo-0125",
        "gpt-3.5-turbo-1106",
        "gpt-4-0613",
        "gpt-4o-mini-2024-07-18",
        "gpt-4o-2024-08-06",
        "babbage-002",
        "davinci-002",
    ]

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize trainer.

        Args:
            api_key: OpenAI API key. Uses settings if not provided.
        """
        self.api_key = api_key or settings.openai_api_key
        if not self.api_key:
            raise ValueError("OpenAI API key is required")

        self.client = OpenAI(api_key=self.api_key)
        self.validator = DatasetValidator()

    def prepare_dataset(self, dataset: Dataset) -> str:
        """
        Prepare and upload a dataset to OpenAI.

        Converts the dataset to OpenAI's required format if necessary
        and uploads it for fine-tuning.

        Args:
            dataset: Dataset model to prepare

        Returns:
            OpenAI file ID
        """
        file_path = Path(dataset.file_path)

        # Convert to OpenAI format if needed
        if dataset.format == "csv":
            output_path = file_path.with_suffix(".openai.jsonl")
            self.validator.convert_to_openai_format(file_path, output_path)
            upload_path = output_path
        else:
            upload_path = file_path

        # Upload to OpenAI
        with open(upload_path, "rb") as f:
            response = self.client.files.create(file=f, purpose="fine-tune")

        return response.id

    def create_fine_tuning_job(
        self,
        training_file_id: str,
        base_model: str,
        hyperparameters: Optional[Dict[str, Any]] = None,
        suffix: Optional[str] = None,
        validation_file_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create a fine-tuning job.

        Args:
            training_file_id: OpenAI file ID for training data
            base_model: Base model to fine-tune
            hyperparameters: Training hyperparameters
            suffix: Custom suffix for the fine-tuned model name
            validation_file_id: Optional validation file ID

        Returns:
            Job creation response
        """
        if base_model not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Model {base_model} not supported. "
                f"Supported: {self.SUPPORTED_MODELS}"
            )

        # Build hyperparameters
        hp = {}
        if hyperparameters:
            if "epochs" in hyperparameters:
                hp["n_epochs"] = hyperparameters["epochs"]
            if "batch_size" in hyperparameters:
                hp["batch_size"] = hyperparameters["batch_size"]
            if "learning_rate" in hyperparameters:
                hp["learning_rate_multiplier"] = hyperparameters["learning_rate"]

        # Create job
        job_params = {
            "training_file": training_file_id,
            "model": base_model,
        }

        if hp:
            job_params["hyperparameters"] = hp
        if suffix:
            job_params["suffix"] = suffix
        if validation_file_id:
            job_params["validation_file"] = validation_file_id

        job = self.client.fine_tuning.jobs.create(**job_params)

        return {
            "id": job.id,
            "model": job.model,
            "status": job.status,
            "created_at": job.created_at,
            "training_file": job.training_file,
            "hyperparameters": job.hyperparameters.model_dump() if job.hyperparameters else {},
        }

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """
        Get the status of a fine-tuning job.

        Args:
            job_id: OpenAI fine-tuning job ID

        Returns:
            Job status details
        """
        job = self.client.fine_tuning.jobs.retrieve(job_id)

        result = {
            "id": job.id,
            "status": job.status,
            "model": job.model,
            "fine_tuned_model": job.fine_tuned_model,
            "created_at": job.created_at,
            "finished_at": job.finished_at,
            "error": job.error.model_dump() if job.error else None,
            "trained_tokens": job.trained_tokens,
        }

        # Get training metrics if available
        if job.result_files:
            try:
                # Get the result file content
                result_file = self.client.files.retrieve(job.result_files[0])
                result["result_file"] = result_file.id
            except Exception:
                pass

        return result

    def list_events(self, job_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """
        List events for a fine-tuning job.

        Args:
            job_id: OpenAI fine-tuning job ID
            limit: Maximum number of events to return

        Returns:
            List of job events
        """
        events = self.client.fine_tuning.jobs.list_events(
            fine_tuning_job_id=job_id,
            limit=limit,
        )

        return [
            {
                "id": event.id,
                "level": event.level,
                "message": event.message,
                "created_at": event.created_at,
                "data": event.data,
            }
            for event in events.data
        ]

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """
        Cancel a running fine-tuning job.

        Args:
            job_id: OpenAI fine-tuning job ID

        Returns:
            Cancellation response
        """
        job = self.client.fine_tuning.jobs.cancel(job_id)

        return {
            "id": job.id,
            "status": job.status,
        }

    def delete_model(self, model_id: str) -> bool:
        """
        Delete a fine-tuned model.

        Args:
            model_id: Fine-tuned model ID

        Returns:
            True if deleted successfully
        """
        try:
            self.client.models.delete(model_id)
            return True
        except Exception:
            return False

    def get_training_metrics(self, job_id: str) -> Dict[str, Any]:
        """
        Extract training metrics from job events.

        Args:
            job_id: OpenAI fine-tuning job ID

        Returns:
            Training metrics including loss history
        """
        events = self.list_events(job_id, limit=100)

        metrics = {
            "loss_history": [],
            "steps": [],
            "final_loss": None,
            "total_steps": 0,
        }

        for event in events:
            if event.get("data"):
                data = event["data"]
                if "step" in data and "train_loss" in data:
                    metrics["loss_history"].append(data["train_loss"])
                    metrics["steps"].append(data["step"])
                    metrics["total_steps"] = max(metrics["total_steps"], data["step"])

        if metrics["loss_history"]:
            metrics["final_loss"] = metrics["loss_history"][-1]

        return metrics

    def sync_experiment_status(
        self,
        db: Session,
        experiment: Experiment,
    ) -> Experiment:
        """
        Sync experiment status with OpenAI job.

        Updates the experiment based on the current OpenAI job status.

        Args:
            db: Database session
            experiment: Experiment to sync

        Returns:
            Updated experiment
        """
        if not experiment.external_job_id:
            return experiment

        job_status = self.get_job_status(experiment.external_job_id)

        # Map OpenAI status to our status
        status_map = {
            "validating_files": ExperimentStatus.QUEUED,
            "queued": ExperimentStatus.QUEUED,
            "running": ExperimentStatus.RUNNING,
            "succeeded": ExperimentStatus.COMPLETED,
            "failed": ExperimentStatus.FAILED,
            "cancelled": ExperimentStatus.CANCELLED,
        }

        new_status = status_map.get(job_status["status"], experiment.status)

        # Update experiment
        experiment.status = new_status

        if job_status["fine_tuned_model"]:
            experiment.trained_model_id = job_status["fine_tuned_model"]

        if job_status["error"]:
            experiment.error_message = str(job_status["error"])

        if job_status["finished_at"]:
            experiment.completed_at = datetime.fromtimestamp(job_status["finished_at"])

        # Get metrics
        if new_status in [ExperimentStatus.RUNNING, ExperimentStatus.COMPLETED]:
            metrics = self.get_training_metrics(experiment.external_job_id)
            experiment.loss_history = metrics["loss_history"]
            experiment.total_steps = metrics["total_steps"]
            if metrics["final_loss"]:
                experiment.training_loss = metrics["final_loss"]

            # Calculate progress
            if experiment.total_steps:
                current_step = len(metrics["steps"])
                experiment.current_step = current_step
                experiment.progress_percent = (current_step / experiment.total_steps) * 100

        db.commit()
        db.refresh(experiment)
        return experiment


# Global trainer instance
openai_trainer = OpenAITrainer() if settings.openai_api_key else None
