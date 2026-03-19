"""
Model Registry

Centralized registry for managing trained models.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from src.config import settings
from src.database.models import Model, ModelAPIKey, ModelStatus, Experiment


class ModelRegistry:
    """
    Model registry for versioning and managing trained models.

    Features:
    - Model versioning
    - Status management (staging, production, archived)
    - API key management
    - Model metadata tracking
    """

    def register_model(
        self,
        db: Session,
        name: str,
        base_model: str,
        provider: str,
        external_model_id: str,
        experiment_id: Optional[UUID] = None,
        description: Optional[str] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        training_metrics: Optional[Dict[str, Any]] = None,
        dataset_info: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
    ) -> Model:
        """
        Register a new model in the registry.

        Args:
            db: Database session
            name: Model name
            base_model: Base model used for training
            provider: Training provider
            external_model_id: External model ID (OpenAI/HF)
            experiment_id: Optional experiment ID
            description: Model description
            hyperparameters: Training hyperparameters
            training_metrics: Training metrics
            dataset_info: Dataset information
            tags: Model tags

        Returns:
            Created Model
        """
        # Get next version
        existing = db.query(Model).filter(Model.name == name).order_by(
            Model.version.desc()
        ).first()
        version = (existing.version + 1) if existing else 1

        model = Model(
            name=name,
            version=version,
            description=description,
            experiment_id=experiment_id,
            base_model=base_model,
            provider=provider,
            external_model_id=external_model_id,
            status=ModelStatus.STAGING,
            hyperparameters=hyperparameters or {},
            training_metrics=training_metrics or {},
            dataset_info=dataset_info or {},
            tags=tags or [],
        )

        db.add(model)
        db.commit()
        db.refresh(model)
        return model

    def get_model(self, db: Session, model_id: UUID) -> Optional[Model]:
        """Get a model by ID."""
        return db.query(Model).filter(Model.id == model_id).first()

    def get_model_by_name(
        self,
        db: Session,
        name: str,
        version: Optional[int] = None,
    ) -> Optional[Model]:
        """
        Get a model by name and optional version.

        If version is not specified, returns the latest version.
        """
        query = db.query(Model).filter(Model.name == name)

        if version:
            query = query.filter(Model.version == version)
        else:
            query = query.order_by(Model.version.desc())

        return query.first()

    def list_models(
        self,
        db: Session,
        status: Optional[ModelStatus] = None,
        provider: Optional[str] = None,
        name_filter: Optional[str] = None,
        tags: Optional[List[str]] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> List[Model]:
        """
        List models with optional filtering.

        Args:
            db: Database session
            status: Filter by status
            provider: Filter by provider
            name_filter: Filter by name (partial match)
            tags: Filter by tags
            skip: Records to skip
            limit: Max records

        Returns:
            List of models
        """
        query = db.query(Model)

        if status:
            query = query.filter(Model.status == status)
        if provider:
            query = query.filter(Model.provider == provider)
        if name_filter:
            query = query.filter(Model.name.ilike(f"%{name_filter}%"))
        if tags:
            for tag in tags:
                query = query.filter(Model.tags.contains([tag]))

        return query.order_by(Model.created_at.desc()).offset(skip).limit(limit).all()

    def promote_to_production(self, db: Session, model_id: UUID) -> Model:
        """
        Promote a model to production status.

        This will archive any existing production model with the same name.

        Args:
            db: Database session
            model_id: Model to promote

        Returns:
            Updated model
        """
        model = self.get_model(db, model_id)
        if not model:
            raise ValueError(f"Model {model_id} not found")

        if model.status == ModelStatus.ARCHIVED:
            raise ValueError("Cannot promote archived model")

        # Archive existing production model with same name
        existing_prod = db.query(Model).filter(
            Model.name == model.name,
            Model.status == ModelStatus.PRODUCTION,
            Model.id != model_id,
        ).all()

        for old_model in existing_prod:
            old_model.status = ModelStatus.ARCHIVED
            old_model.archived_at = datetime.utcnow()

        # Promote this model
        model.status = ModelStatus.PRODUCTION
        model.promoted_at = datetime.utcnow()

        db.commit()
        db.refresh(model)
        return model

    def demote_to_staging(self, db: Session, model_id: UUID) -> Model:
        """Demote a model back to staging."""
        model = self.get_model(db, model_id)
        if not model:
            raise ValueError(f"Model {model_id} not found")

        if model.status == ModelStatus.ARCHIVED:
            raise ValueError("Cannot demote archived model")

        model.status = ModelStatus.STAGING
        model.promoted_at = None

        db.commit()
        db.refresh(model)
        return model

    def archive_model(self, db: Session, model_id: UUID) -> Model:
        """Archive a model."""
        model = self.get_model(db, model_id)
        if not model:
            raise ValueError(f"Model {model_id} not found")

        model.status = ModelStatus.ARCHIVED
        model.archived_at = datetime.utcnow()

        db.commit()
        db.refresh(model)
        return model

    def unarchive_model(self, db: Session, model_id: UUID) -> Model:
        """Restore an archived model to staging."""
        model = self.get_model(db, model_id)
        if not model:
            raise ValueError(f"Model {model_id} not found")

        if model.status != ModelStatus.ARCHIVED:
            raise ValueError("Model is not archived")

        model.status = ModelStatus.STAGING
        model.archived_at = None

        db.commit()
        db.refresh(model)
        return model

    def update_model(
        self,
        db: Session,
        model_id: UUID,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        evaluation_metrics: Optional[Dict[str, Any]] = None,
    ) -> Model:
        """Update model metadata."""
        model = self.get_model(db, model_id)
        if not model:
            raise ValueError(f"Model {model_id} not found")

        if description is not None:
            model.description = description
        if tags is not None:
            model.tags = tags
        if evaluation_metrics is not None:
            model.evaluation_metrics = evaluation_metrics

        db.commit()
        db.refresh(model)
        return model

    def delete_model(self, db: Session, model_id: UUID) -> bool:
        """
        Delete a model from the registry.

        Note: This only removes the registry entry, not the actual model.
        """
        model = self.get_model(db, model_id)
        if not model:
            return False

        if model.status == ModelStatus.PRODUCTION:
            raise ValueError("Cannot delete a production model. Archive it first.")

        db.delete(model)
        db.commit()
        return True

    def get_model_history(
        self,
        db: Session,
        name: str,
    ) -> List[Model]:
        """Get all versions of a model."""
        return db.query(Model).filter(Model.name == name).order_by(
            Model.version.desc()
        ).all()

    def compare_models(
        self,
        db: Session,
        model_ids: List[UUID],
    ) -> Dict[str, Any]:
        """
        Compare multiple models.

        Returns comparison of metrics and metadata.
        """
        models = db.query(Model).filter(Model.id.in_(model_ids)).all()

        if len(models) < 2:
            raise ValueError("At least 2 models required for comparison")

        comparison = {
            "models": [],
            "metric_comparison": {},
        }

        all_metrics = set()
        for model in models:
            model_data = {
                "id": str(model.id),
                "name": model.name,
                "version": model.version,
                "base_model": model.base_model,
                "provider": model.provider,
                "status": model.status.value,
                "training_metrics": model.training_metrics,
                "evaluation_metrics": model.evaluation_metrics,
                "created_at": model.created_at.isoformat(),
            }
            comparison["models"].append(model_data)

            # Collect all metric keys
            all_metrics.update(model.training_metrics.keys())
            all_metrics.update(model.evaluation_metrics.keys())

        # Compare common metrics
        for metric in all_metrics:
            values = []
            for model in models:
                value = model.training_metrics.get(metric) or model.evaluation_metrics.get(metric)
                if value is not None:
                    values.append({"model_id": str(model.id), "value": value})

            if values:
                comparison["metric_comparison"][metric] = {
                    "values": values,
                    "best": max(values, key=lambda x: x["value"]) if values else None,
                }

        return comparison

    def increment_usage(
        self,
        db: Session,
        model_id: UUID,
        requests: int = 1,
        tokens: int = 0,
    ) -> None:
        """Increment usage counters for a model."""
        model = self.get_model(db, model_id)
        if model:
            model.total_requests += requests
            model.total_tokens += tokens
            db.commit()

    def create_api_key(
        self,
        db: Session,
        model_id: UUID,
        name: str,
        rate_limit_rpm: Optional[int] = None,
        expires_at: Optional[datetime] = None,
    ) -> tuple:
        """
        Create an API key for a model.

        Returns tuple of (ModelAPIKey, raw_key).
        The raw key is only returned once and should be stored securely.
        """
        import secrets
        import hashlib

        model = self.get_model(db, model_id)
        if not model:
            raise ValueError(f"Model {model_id} not found")

        # Generate key
        raw_key = f"nx_{secrets.token_urlsafe(32)}"
        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
        key_prefix = raw_key[:7]

        api_key = ModelAPIKey(
            model_id=model_id,
            name=name,
            key_hash=key_hash,
            key_prefix=key_prefix,
            rate_limit_rpm=rate_limit_rpm,
            expires_at=expires_at,
        )

        db.add(api_key)
        db.commit()
        db.refresh(api_key)

        return api_key, raw_key

    def validate_api_key(
        self,
        db: Session,
        raw_key: str,
    ) -> Optional[ModelAPIKey]:
        """
        Validate an API key and return the associated key record.

        Returns None if key is invalid or expired.
        """
        import hashlib

        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

        api_key = db.query(ModelAPIKey).filter(
            ModelAPIKey.key_hash == key_hash,
            ModelAPIKey.is_active == True,
        ).first()

        if not api_key:
            return None

        # Check expiration
        if api_key.expires_at and api_key.expires_at < datetime.utcnow():
            return None

        # Update last used
        api_key.last_used_at = datetime.utcnow()
        api_key.total_requests += 1
        db.commit()

        return api_key

    def list_api_keys(
        self,
        db: Session,
        model_id: UUID,
    ) -> List[ModelAPIKey]:
        """List all API keys for a model."""
        return db.query(ModelAPIKey).filter(
            ModelAPIKey.model_id == model_id
        ).order_by(ModelAPIKey.created_at.desc()).all()

    def revoke_api_key(
        self,
        db: Session,
        key_id: UUID,
    ) -> bool:
        """Revoke an API key."""
        api_key = db.query(ModelAPIKey).filter(ModelAPIKey.id == key_id).first()
        if not api_key:
            return False

        api_key.is_active = False
        db.commit()
        return True


# Global registry instance
model_registry = ModelRegistry()
