"""
Argos Integration

Connects Nexus deployments to Argos for real-time monitoring.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

import httpx
from sqlalchemy.orm import Session

from src.config import settings
from src.database.models import Deployment, DeploymentStatus


class ArgosClient:
    """
    Client for Argos monitoring integration.

    Argos provides:
    - Real-time metrics collection
    - Alerting on model degradation
    - Performance dashboards
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        """
        Initialize Argos client.

        Args:
            api_url: Argos API URL
            api_key: Argos API key
        """
        self.api_url = api_url or settings.argos_api_url
        self.api_key = api_key or settings.argos_api_key
        self.enabled = bool(self.api_url and self.api_key)

        if self.enabled:
            self.client = httpx.Client(
                base_url=self.api_url,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30.0,
            )
        else:
            self.client = None

    def register_monitor(
        self,
        deployment_id: str,
        endpoint_name: str,
        model_name: str,
        model_provider: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Register a deployment with Argos for monitoring.

        Args:
            deployment_id: Nexus deployment ID
            endpoint_name: Endpoint name
            model_name: Model name
            model_provider: Model provider
            config: Optional monitoring configuration

        Returns:
            Argos monitor registration response
        """
        if not self.enabled:
            return {"error": "Argos integration not configured"}

        payload = {
            "external_id": deployment_id,
            "name": endpoint_name,
            "type": "llm_deployment",
            "metadata": {
                "model_name": model_name,
                "provider": model_provider,
                "source": "nexus",
            },
            "config": config or {
                "collect_metrics": True,
                "collect_traces": False,
                "alert_on_degradation": True,
                "latency_threshold_ms": 1000,
                "error_rate_threshold": 0.05,
            },
        }

        try:
            response = self.client.post("/api/v1/monitors", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            return {"error": str(e)}

    def unregister_monitor(self, monitor_id: str) -> bool:
        """
        Unregister a monitor from Argos.

        Args:
            monitor_id: Argos monitor ID

        Returns:
            True if successful
        """
        if not self.enabled:
            return False

        try:
            response = self.client.delete(f"/api/v1/monitors/{monitor_id}")
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    def send_metrics(
        self,
        monitor_id: str,
        metrics: Dict[str, Any],
    ) -> bool:
        """
        Send metrics to Argos.

        Args:
            monitor_id: Argos monitor ID
            metrics: Metrics data

        Returns:
            True if successful
        """
        if not self.enabled:
            return False

        payload = {
            "monitor_id": monitor_id,
            "timestamp": datetime.utcnow().isoformat(),
            "metrics": metrics,
        }

        try:
            response = self.client.post("/api/v1/metrics", json=payload)
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    def get_metrics(
        self,
        monitor_id: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Get metrics from Argos.

        Args:
            monitor_id: Argos monitor ID
            start_time: Start of time range
            end_time: End of time range

        Returns:
            Metrics data
        """
        if not self.enabled:
            return {"error": "Argos integration not configured"}

        params = {}
        if start_time:
            params["start"] = start_time.isoformat()
        if end_time:
            params["end"] = end_time.isoformat()

        try:
            response = self.client.get(
                f"/api/v1/monitors/{monitor_id}/metrics",
                params=params,
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            return {"error": str(e)}

    def get_alerts(
        self,
        monitor_id: str,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get alerts for a monitor.

        Args:
            monitor_id: Argos monitor ID
            status: Filter by alert status

        Returns:
            List of alerts
        """
        if not self.enabled:
            return []

        params = {}
        if status:
            params["status"] = status

        try:
            response = self.client.get(
                f"/api/v1/monitors/{monitor_id}/alerts",
                params=params,
            )
            response.raise_for_status()
            return response.json().get("alerts", [])
        except httpx.HTTPError:
            return []

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Acknowledge an alert."""
        if not self.enabled:
            return False

        try:
            response = self.client.post(f"/api/v1/alerts/{alert_id}/acknowledge")
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False


class ArgosIntegration:
    """
    High-level Argos integration for Nexus deployments.

    Manages the lifecycle of Argos monitors for deployments.
    """

    def __init__(self):
        """Initialize integration."""
        self.client = ArgosClient()

    def connect_deployment(
        self,
        db: Session,
        deployment_id: UUID,
    ) -> Dict[str, Any]:
        """
        Connect a deployment to Argos.

        Args:
            db: Database session
            deployment_id: Deployment to connect

        Returns:
            Connection result
        """
        from src.registry.model_registry import model_registry

        deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
        if not deployment:
            return {"error": "Deployment not found"}

        if deployment.status != DeploymentStatus.ACTIVE:
            return {"error": "Deployment must be active"}

        if deployment.argos_connected:
            return {"error": "Already connected to Argos"}

        model = model_registry.get_model(db, deployment.model_id)
        if not model:
            return {"error": "Model not found"}

        # Register with Argos
        result = self.client.register_monitor(
            deployment_id=str(deployment.id),
            endpoint_name=deployment.endpoint_name,
            model_name=model.name,
            model_provider=model.provider,
        )

        if "error" not in result:
            deployment.argos_connected = True
            deployment.argos_monitor_id = result.get("id")
            db.commit()

        return result

    def disconnect_deployment(
        self,
        db: Session,
        deployment_id: UUID,
    ) -> bool:
        """
        Disconnect a deployment from Argos.

        Args:
            db: Database session
            deployment_id: Deployment to disconnect

        Returns:
            True if successful
        """
        deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
        if not deployment:
            return False

        if not deployment.argos_connected:
            return True

        if deployment.argos_monitor_id:
            self.client.unregister_monitor(deployment.argos_monitor_id)

        deployment.argos_connected = False
        deployment.argos_monitor_id = None
        db.commit()
        return True

    def sync_metrics(
        self,
        db: Session,
        deployment_id: UUID,
    ) -> bool:
        """
        Sync deployment metrics to Argos.

        Args:
            db: Database session
            deployment_id: Deployment ID

        Returns:
            True if successful
        """
        deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
        if not deployment or not deployment.argos_connected:
            return False

        metrics = {
            "total_requests": deployment.total_requests,
            "total_tokens": deployment.total_tokens,
            "avg_latency_ms": deployment.avg_latency_ms,
            "error_count": deployment.error_count,
            "error_rate": deployment.error_count / max(deployment.total_requests, 1),
        }

        return self.client.send_metrics(deployment.argos_monitor_id, metrics)

    def get_deployment_metrics(
        self,
        db: Session,
        deployment_id: UUID,
        hours: int = 24,
    ) -> Dict[str, Any]:
        """
        Get Argos metrics for a deployment.

        Args:
            db: Database session
            deployment_id: Deployment ID
            hours: Hours of history

        Returns:
            Metrics from Argos
        """
        from datetime import timedelta

        deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
        if not deployment or not deployment.argos_connected:
            return {"error": "Deployment not connected to Argos"}

        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=hours)

        return self.client.get_metrics(
            deployment.argos_monitor_id,
            start_time=start_time,
            end_time=end_time,
        )

    def get_deployment_alerts(
        self,
        db: Session,
        deployment_id: UUID,
    ) -> List[Dict[str, Any]]:
        """
        Get alerts for a deployment.

        Args:
            db: Database session
            deployment_id: Deployment ID

        Returns:
            List of alerts
        """
        deployment = db.query(Deployment).filter(Deployment.id == deployment_id).first()
        if not deployment or not deployment.argos_connected:
            return []

        return self.client.get_alerts(deployment.argos_monitor_id)

    def sync_all_deployments(self, db: Session) -> Dict[str, int]:
        """
        Sync metrics for all connected deployments.

        Args:
            db: Database session

        Returns:
            Sync statistics
        """
        deployments = db.query(Deployment).filter(
            Deployment.argos_connected == True,
            Deployment.status == DeploymentStatus.ACTIVE,
        ).all()

        success = 0
        failed = 0

        for deployment in deployments:
            if self.sync_metrics(db, deployment.id):
                success += 1
            else:
                failed += 1

        return {"synced": success, "failed": failed}


# Global integration instance
argos_integration = ArgosIntegration()
