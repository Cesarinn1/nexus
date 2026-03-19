"""
Tests for model registry module.
"""

import pytest
from unittest.mock import Mock, patch
from uuid import uuid4
from datetime import datetime, timedelta

from src.registry.model_registry import ModelRegistry
from src.database.models import Model, ModelStatus, ModelAPIKey


class TestModelRegistry:
    """Tests for ModelRegistry."""

    @pytest.fixture
    def mock_db(self):
        """Create a mock database session."""
        db = Mock()
        db.add = Mock()
        db.commit = Mock()
        db.refresh = Mock()
        db.delete = Mock()
        return db

    @pytest.fixture
    def registry(self):
        """Create a registry instance."""
        return ModelRegistry()

    @pytest.fixture
    def mock_model(self):
        """Create a mock model."""
        model = Mock(spec=Model)
        model.id = uuid4()
        model.name = "test-model"
        model.version = 1
        model.base_model = "gpt-3.5-turbo"
        model.provider = "openai"
        model.external_model_id = "ft:gpt-3.5-turbo:test"
        model.status = ModelStatus.STAGING
        model.hyperparameters = {}
        model.training_metrics = {}
        model.evaluation_metrics = {}
        model.tags = []
        model.total_requests = 0
        model.total_tokens = 0
        return model

    def test_register_model_first_version(self, registry, mock_db):
        """Test registering a new model (first version)."""
        mock_db.query.return_value.filter.return_value.order_by.return_value.first.return_value = None

        model = registry.register_model(
            db=mock_db,
            name="test-model",
            base_model="gpt-3.5-turbo",
            provider="openai",
            external_model_id="ft:gpt-3.5-turbo:test",
        )

        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()

    def test_register_model_next_version(self, registry, mock_db, mock_model):
        """Test registering a new version of existing model."""
        mock_model.version = 1
        mock_db.query.return_value.filter.return_value.order_by.return_value.first.return_value = mock_model

        # The new model should have version 2
        registry.register_model(
            db=mock_db,
            name="test-model",
            base_model="gpt-3.5-turbo",
            provider="openai",
            external_model_id="ft:gpt-3.5-turbo:test:v2",
        )

        mock_db.add.assert_called_once()
        # Check that the added model has version 2
        added_model = mock_db.add.call_args[0][0]
        assert added_model.version == 2

    def test_get_model(self, registry, mock_db, mock_model):
        """Test getting a model by ID."""
        mock_db.query.return_value.filter.return_value.first.return_value = mock_model

        result = registry.get_model(mock_db, mock_model.id)

        assert result == mock_model

    def test_get_model_not_found(self, registry, mock_db):
        """Test getting a non-existent model."""
        mock_db.query.return_value.filter.return_value.first.return_value = None

        result = registry.get_model(mock_db, uuid4())

        assert result is None

    def test_promote_to_production(self, registry, mock_db, mock_model):
        """Test promoting a model to production."""
        mock_model.status = ModelStatus.STAGING
        mock_db.query.return_value.filter.return_value.first.return_value = mock_model
        mock_db.query.return_value.filter.return_value.all.return_value = []

        result = registry.promote_to_production(mock_db, mock_model.id)

        assert result.status == ModelStatus.PRODUCTION
        assert result.promoted_at is not None

    def test_promote_archived_model_fails(self, registry, mock_db, mock_model):
        """Test that archived models cannot be promoted."""
        mock_model.status = ModelStatus.ARCHIVED
        mock_db.query.return_value.filter.return_value.first.return_value = mock_model

        with pytest.raises(ValueError, match="Cannot promote archived model"):
            registry.promote_to_production(mock_db, mock_model.id)

    def test_archive_model(self, registry, mock_db, mock_model):
        """Test archiving a model."""
        mock_model.status = ModelStatus.STAGING
        mock_db.query.return_value.filter.return_value.first.return_value = mock_model

        result = registry.archive_model(mock_db, mock_model.id)

        assert result.status == ModelStatus.ARCHIVED
        assert result.archived_at is not None

    def test_delete_production_model_fails(self, registry, mock_db, mock_model):
        """Test that production models cannot be deleted."""
        mock_model.status = ModelStatus.PRODUCTION
        mock_db.query.return_value.filter.return_value.first.return_value = mock_model

        with pytest.raises(ValueError, match="Cannot delete a production model"):
            registry.delete_model(mock_db, mock_model.id)

    def test_increment_usage(self, registry, mock_db, mock_model):
        """Test incrementing usage counters."""
        mock_model.total_requests = 0
        mock_model.total_tokens = 0
        mock_db.query.return_value.filter.return_value.first.return_value = mock_model

        registry.increment_usage(mock_db, mock_model.id, requests=10, tokens=1000)

        assert mock_model.total_requests == 10
        assert mock_model.total_tokens == 1000
        mock_db.commit.assert_called_once()

    def test_compare_models(self, registry, mock_db):
        """Test comparing multiple models."""
        model1 = Mock(spec=Model)
        model1.id = uuid4()
        model1.name = "model1"
        model1.version = 1
        model1.base_model = "gpt-3.5-turbo"
        model1.provider = "openai"
        model1.status = ModelStatus.STAGING
        model1.training_metrics = {"loss": 0.5}
        model1.evaluation_metrics = {"accuracy": 0.9}
        model1.created_at = datetime.utcnow()

        model2 = Mock(spec=Model)
        model2.id = uuid4()
        model2.name = "model2"
        model2.version = 1
        model2.base_model = "gpt-3.5-turbo"
        model2.provider = "openai"
        model2.status = ModelStatus.STAGING
        model2.training_metrics = {"loss": 0.4}
        model2.evaluation_metrics = {"accuracy": 0.95}
        model2.created_at = datetime.utcnow()

        mock_db.query.return_value.filter.return_value.all.return_value = [model1, model2]

        result = registry.compare_models(mock_db, [model1.id, model2.id])

        assert len(result["models"]) == 2
        assert "loss" in result["metric_comparison"]
        assert "accuracy" in result["metric_comparison"]


class TestModelAPIKeys:
    """Tests for API key management."""

    @pytest.fixture
    def mock_db(self):
        """Create a mock database session."""
        db = Mock()
        db.add = Mock()
        db.commit = Mock()
        db.refresh = Mock()
        return db

    @pytest.fixture
    def registry(self):
        """Create a registry instance."""
        return ModelRegistry()

    @pytest.fixture
    def mock_model(self):
        """Create a mock model."""
        model = Mock(spec=Model)
        model.id = uuid4()
        model.name = "test-model"
        return model

    def test_create_api_key(self, registry, mock_db, mock_model):
        """Test creating an API key."""
        mock_db.query.return_value.filter.return_value.first.return_value = mock_model

        api_key, raw_key = registry.create_api_key(
            db=mock_db,
            model_id=mock_model.id,
            name="test-key",
        )

        assert raw_key.startswith("nx_")
        assert len(raw_key) > 20
        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()

    def test_create_api_key_model_not_found(self, registry, mock_db):
        """Test creating API key for non-existent model."""
        mock_db.query.return_value.filter.return_value.first.return_value = None

        with pytest.raises(ValueError, match="Model .* not found"):
            registry.create_api_key(
                db=mock_db,
                model_id=uuid4(),
                name="test-key",
            )

    def test_validate_api_key_valid(self, registry, mock_db):
        """Test validating a valid API key."""
        mock_api_key = Mock(spec=ModelAPIKey)
        mock_api_key.is_active = True
        mock_api_key.expires_at = None
        mock_api_key.last_used_at = None
        mock_api_key.total_requests = 0

        mock_db.query.return_value.filter.return_value.first.return_value = mock_api_key

        result = registry.validate_api_key(mock_db, "nx_test_key")

        assert result == mock_api_key
        mock_db.commit.assert_called_once()

    def test_validate_api_key_expired(self, registry, mock_db):
        """Test validating an expired API key."""
        mock_api_key = Mock(spec=ModelAPIKey)
        mock_api_key.is_active = True
        mock_api_key.expires_at = datetime.utcnow() - timedelta(days=1)

        mock_db.query.return_value.filter.return_value.first.return_value = mock_api_key

        result = registry.validate_api_key(mock_db, "nx_test_key")

        assert result is None

    def test_validate_api_key_not_found(self, registry, mock_db):
        """Test validating a non-existent API key."""
        mock_db.query.return_value.filter.return_value.first.return_value = None

        result = registry.validate_api_key(mock_db, "nx_invalid_key")

        assert result is None

    def test_revoke_api_key(self, registry, mock_db):
        """Test revoking an API key."""
        mock_api_key = Mock(spec=ModelAPIKey)
        mock_api_key.is_active = True

        mock_db.query.return_value.filter.return_value.first.return_value = mock_api_key

        result = registry.revoke_api_key(mock_db, uuid4())

        assert result is True
        assert mock_api_key.is_active is False
        mock_db.commit.assert_called_once()
