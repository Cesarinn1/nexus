"""
Deployment Tasks

Celery tasks for deployment management.
"""

from datetime import datetime, timedelta

from src.workers.celery_app import celery_app
from src.database.postgres import get_db_context


@celery_app.task
def cleanup_old_request_logs(days: int = 30):
    """
    Clean up old request logs.

    Args:
        days: Delete logs older than this many days
    """
    from src.database.models import RequestLog

    cutoff = datetime.utcnow() - timedelta(days=days)

    with get_db_context() as db:
        deleted = db.query(RequestLog).filter(
            RequestLog.created_at < cutoff
        ).delete()

        db.commit()

        return {"deleted": deleted}


@celery_app.task
def sync_argos_metrics():
    """
    Sync metrics to Argos for all connected deployments.
    """
    from src.integrations.argos import argos_integration

    with get_db_context() as db:
        result = argos_integration.sync_all_deployments(db)
        return result


@celery_app.task
def check_deployment_health():
    """
    Check health of all active deployments.
    """
    from src.database.models import Deployment, DeploymentStatus

    with get_db_context() as db:
        deployments = db.query(Deployment).filter(
            Deployment.status == DeploymentStatus.ACTIVE
        ).all()

        results = []
        for deployment in deployments:
            # Calculate error rate
            error_rate = deployment.error_count / max(deployment.total_requests, 1)

            health = "healthy"
            if error_rate > 0.1:
                health = "degraded"
            elif error_rate > 0.25:
                health = "unhealthy"

            results.append({
                "deployment_id": str(deployment.id),
                "endpoint": deployment.endpoint_name,
                "health": health,
                "error_rate": round(error_rate * 100, 2),
                "avg_latency_ms": deployment.avg_latency_ms,
            })

        return {"deployments": results}


@celery_app.task
def aggregate_daily_metrics():
    """
    Aggregate daily metrics for reporting.
    """
    from src.database.models import Deployment, RequestLog
    from sqlalchemy import func

    yesterday = datetime.utcnow().date() - timedelta(days=1)
    start_of_day = datetime.combine(yesterday, datetime.min.time())
    end_of_day = datetime.combine(yesterday, datetime.max.time())

    with get_db_context() as db:
        # Aggregate by deployment
        stats = db.query(
            RequestLog.deployment_id,
            func.count(RequestLog.id).label("requests"),
            func.sum(RequestLog.total_tokens).label("tokens"),
            func.avg(RequestLog.latency_ms).label("avg_latency"),
            func.sum(
                func.cast(RequestLog.status_code != 200, func.Integer)
            ).label("errors"),
        ).filter(
            RequestLog.created_at >= start_of_day,
            RequestLog.created_at <= end_of_day,
        ).group_by(RequestLog.deployment_id).all()

        results = []
        for stat in stats:
            results.append({
                "deployment_id": str(stat.deployment_id),
                "date": yesterday.isoformat(),
                "requests": stat.requests,
                "tokens": stat.tokens or 0,
                "avg_latency_ms": round(stat.avg_latency or 0, 2),
                "errors": stat.errors or 0,
            })

        return {"date": yesterday.isoformat(), "stats": results}
