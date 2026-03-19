"""
Celery Application Configuration

Handles background jobs for training, evaluation, and other long-running tasks.
"""

from celery import Celery
from celery.schedules import crontab

from src.config import settings

# Create Celery app
celery_app = Celery(
    "nexus",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=[
        "src.workers.training_tasks",
        "src.workers.evaluation_tasks",
        "src.workers.deployment_tasks",
    ],
)

# Celery configuration
celery_app.conf.update(
    # Task settings
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,

    # Task execution
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_track_started=True,

    # Long-running task support
    task_time_limit=7200,  # 2 hours hard limit
    task_soft_time_limit=6600,  # 1 hour 50 min soft limit
    worker_prefetch_multiplier=1,  # Don't prefetch, process one at a time

    # Result backend settings
    result_expires=86400,  # Results expire after 24 hours

    # Worker settings
    worker_max_tasks_per_child=10,  # Restart worker after 10 tasks (prevent memory leaks)
    worker_disable_rate_limits=True,

    # Retry settings
    task_default_retry_delay=60,  # 1 minute
    task_max_retries=3,

    # Queue routing
    task_routes={
        "src.workers.training_tasks.*": {"queue": "training"},
        "src.workers.evaluation_tasks.*": {"queue": "evaluation"},
        "src.workers.deployment_tasks.*": {"queue": "default"},
    },

    # Scheduled tasks
    beat_schedule={
        "sync-openai-training-status": {
            "task": "src.workers.training_tasks.sync_all_training_jobs",
            "schedule": 30.0,  # Every 30 seconds
        },
        "cleanup-old-logs": {
            "task": "src.workers.deployment_tasks.cleanup_old_request_logs",
            "schedule": crontab(hour=3, minute=0),  # Daily at 3 AM
        },
        "sync-argos-metrics": {
            "task": "src.workers.deployment_tasks.sync_argos_metrics",
            "schedule": 60.0,  # Every minute
        },
    },
)


# Create queues
celery_app.conf.task_queues = {
    "default": {
        "exchange": "default",
        "routing_key": "default",
    },
    "training": {
        "exchange": "training",
        "routing_key": "training",
    },
    "evaluation": {
        "exchange": "evaluation",
        "routing_key": "evaluation",
    },
}


@celery_app.task(bind=True)
def debug_task(self):
    """Debug task to verify Celery is working."""
    return f"Request: {self.request!r}"
