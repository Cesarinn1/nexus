"""
Evaluation Tasks

Celery tasks for model evaluation.
"""

from celery import shared_task
from uuid import UUID

from src.workers.celery_app import celery_app
from src.database.postgres import get_db_context


@celery_app.task(bind=True, max_retries=2)
def evaluate_model(self, experiment_id: str, sample_size: int = 100):
    """
    Evaluate a fine-tuned model.

    Args:
        experiment_id: Experiment ID to evaluate
        sample_size: Number of samples to evaluate
    """
    from src.evaluation.evaluator import ModelEvaluator
    from src.evaluation.reporter import EvaluationReporter
    from src.config import settings

    if not settings.anthropic_api_key:
        return {"error": "Anthropic API key not configured"}

    evaluator = ModelEvaluator()
    reporter = EvaluationReporter()

    with get_db_context() as db:
        try:
            evaluation = evaluator.evaluate_model(
                db=db,
                experiment_id=UUID(experiment_id),
                sample_size=sample_size,
            )

            # Generate report
            report_path = reporter.generate_report(db, evaluation.id)

            return {
                "evaluation_id": str(evaluation.id),
                "status": evaluation.status,
                "accuracy": evaluation.accuracy,
                "safety_score": evaluation.safety_score,
                "coherence_score": evaluation.coherence_score,
                "hallucination_rate": evaluation.hallucination_rate,
                "report_path": report_path,
            }

        except Exception as e:
            return {"error": str(e)}


@celery_app.task(bind=True)
def generate_evaluation_report(self, evaluation_id: str):
    """
    Generate a PDF evaluation report.

    Args:
        evaluation_id: Evaluation ID
    """
    from src.evaluation.reporter import EvaluationReporter

    reporter = EvaluationReporter()

    with get_db_context() as db:
        try:
            report_path = reporter.generate_report(db, UUID(evaluation_id))
            return {"report_path": report_path}
        except Exception as e:
            return {"error": str(e)}


@celery_app.task
def batch_evaluate_models(experiment_ids: list, sample_size: int = 50):
    """
    Evaluate multiple models in batch.

    Args:
        experiment_ids: List of experiment IDs
        sample_size: Samples per evaluation
    """
    results = []

    for exp_id in experiment_ids:
        result = evaluate_model.delay(exp_id, sample_size)
        results.append({"experiment_id": exp_id, "task_id": result.id})

    return {"queued": len(results), "tasks": results}
