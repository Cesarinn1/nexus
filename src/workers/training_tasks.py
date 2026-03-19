"""
Training Tasks

Celery tasks for training jobs.
"""

from celery import shared_task
from sqlalchemy.orm import Session

from src.database.models import Experiment, ExperimentStatus
from src.database.postgres import get_db_context
from src.workers.celery_app import celery_app


@celery_app.task(bind=True, max_retries=3)
def run_openai_training(self, experiment_id: str):
    """
    Run OpenAI fine-tuning job.

    This task monitors an OpenAI fine-tuning job until completion.
    """
    from src.training.openai_trainer import OpenAITrainer
    from src.config import settings
    from uuid import UUID
    import time

    if not settings.openai_api_key:
        raise ValueError("OpenAI API key not configured")

    trainer = OpenAITrainer()

    with get_db_context() as db:
        experiment = db.query(Experiment).filter(
            Experiment.id == UUID(experiment_id)
        ).first()

        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        # Sync status until complete
        while experiment.status in [ExperimentStatus.QUEUED, ExperimentStatus.RUNNING]:
            experiment = trainer.sync_experiment_status(db, experiment)

            if experiment.status == ExperimentStatus.COMPLETED:
                # Trigger evaluation
                run_evaluation.delay(experiment_id)
                break
            elif experiment.status == ExperimentStatus.FAILED:
                break

            time.sleep(30)  # Check every 30 seconds

        return {
            "experiment_id": experiment_id,
            "status": experiment.status.value,
            "trained_model_id": experiment.trained_model_id,
        }


@celery_app.task(bind=True, max_retries=3)
def run_huggingface_training(self, experiment_id: str):
    """
    Run Hugging Face fine-tuning job.

    This task runs the actual training locally.
    """
    from src.training.huggingface_trainer import HuggingFaceTrainer
    from src.database.models import Dataset
    from src.config import settings
    from uuid import UUID
    from datetime import datetime

    if not settings.huggingface_token:
        raise ValueError("Hugging Face token not configured")

    trainer = HuggingFaceTrainer()

    with get_db_context() as db:
        experiment = db.query(Experiment).filter(
            Experiment.id == UUID(experiment_id)
        ).first()

        if not experiment:
            raise ValueError(f"Experiment {experiment_id} not found")

        dataset = db.query(Dataset).filter(
            Dataset.id == experiment.dataset_id
        ).first()

        if not dataset:
            raise ValueError("Dataset not found")

        # Update status
        experiment.status = ExperimentStatus.RUNNING
        experiment.started_at = datetime.utcnow()
        db.commit()

        def on_progress(step: int, total: int, loss: float):
            """Callback for progress updates."""
            experiment.current_step = step
            experiment.total_steps = total
            experiment.progress_percent = (step / total) * 100 if total else 0
            experiment.loss_history = experiment.loss_history or []
            experiment.loss_history.append(loss)
            db.commit()

        try:
            result = trainer.train(
                experiment=experiment,
                dataset=dataset,
                hyperparameters=experiment.hyperparameters,
                on_progress=on_progress,
            )

            # Update experiment
            experiment.status = ExperimentStatus.COMPLETED
            experiment.trained_model_id = result.get("output_dir")
            experiment.training_loss = result.get("final_loss")
            experiment.completed_at = datetime.utcnow()
            db.commit()

            # Trigger evaluation
            run_evaluation.delay(experiment_id)

            return {
                "experiment_id": experiment_id,
                "status": "completed",
                "output_dir": result.get("output_dir"),
            }

        except Exception as e:
            experiment.status = ExperimentStatus.FAILED
            experiment.error_message = str(e)
            experiment.completed_at = datetime.utcnow()
            db.commit()
            raise


@celery_app.task(bind=True)
def run_evaluation(self, experiment_id: str):
    """
    Run automatic evaluation after training.
    """
    from src.evaluation.evaluator import ModelEvaluator
    from src.evaluation.reporter import EvaluationReporter
    from src.config import settings
    from uuid import UUID

    if not settings.anthropic_api_key:
        return {"error": "Anthropic API key not configured"}

    evaluator = ModelEvaluator()
    reporter = EvaluationReporter()

    with get_db_context() as db:
        try:
            evaluation = evaluator.evaluate_model(
                db=db,
                experiment_id=UUID(experiment_id),
                sample_size=settings.evaluation_samples,
            )

            # Generate PDF report
            report_path = reporter.generate_report(db, evaluation.id)

            return {
                "evaluation_id": str(evaluation.id),
                "status": evaluation.status,
                "accuracy": evaluation.accuracy,
                "report_path": report_path,
            }

        except Exception as e:
            return {"error": str(e)}


@celery_app.task
def sync_all_training_jobs():
    """
    Periodic task to sync all running training jobs.
    """
    from src.training.openai_trainer import OpenAITrainer
    from src.config import settings

    if not settings.openai_api_key:
        return {"synced": 0}

    trainer = OpenAITrainer()

    with get_db_context() as db:
        experiments = db.query(Experiment).filter(
            Experiment.status.in_([ExperimentStatus.QUEUED, ExperimentStatus.RUNNING]),
            Experiment.provider == "openai",
        ).all()

        synced = 0
        for experiment in experiments:
            try:
                trainer.sync_experiment_status(db, experiment)
                synced += 1
            except Exception:
                pass

        return {"synced": synced}
