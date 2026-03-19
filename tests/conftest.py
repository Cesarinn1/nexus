"""
Pytest configuration and fixtures.
"""

import pytest
from unittest.mock import Mock, patch
from uuid import uuid4


@pytest.fixture
def mock_settings():
    """Create mock settings."""
    with patch("src.config.settings") as settings:
        settings.openai_api_key = "test-openai-key"
        settings.anthropic_api_key = "test-anthropic-key"
        settings.huggingface_token = "test-hf-token"
        settings.database_url = "postgresql://test:test@localhost/test"
        settings.redis_url = "redis://localhost:6379/0"
        settings.storage_path = "/tmp/nexus-test"
        settings.default_epochs = 3
        settings.default_batch_size = 4
        settings.default_learning_rate = 2e-5
        settings.evaluation_samples = 10
        settings.claude_eval_model = "claude-3-opus-20240229"
        settings.debug = True
        yield settings


@pytest.fixture
def mock_db_session():
    """Create a mock database session."""
    session = Mock()
    session.add = Mock()
    session.commit = Mock()
    session.refresh = Mock()
    session.delete = Mock()
    session.rollback = Mock()
    session.close = Mock()
    return session


@pytest.fixture
def sample_dataset():
    """Create a sample dataset dict."""
    return {
        "id": uuid4(),
        "name": "test-dataset",
        "description": "A test dataset",
        "version": 1,
        "format": "jsonl",
        "file_path": "/tmp/test.jsonl",
        "file_size_bytes": 1024,
        "total_examples": 100,
        "total_tokens": 10000,
        "status": "ready",
    }


@pytest.fixture
def sample_experiment():
    """Create a sample experiment dict."""
    return {
        "id": uuid4(),
        "name": "test-experiment",
        "description": "A test experiment",
        "dataset_id": uuid4(),
        "base_model": "gpt-3.5-turbo",
        "provider": "openai",
        "hyperparameters": {
            "epochs": 3,
            "batch_size": 4,
            "learning_rate": 2e-5,
        },
        "status": "pending",
    }


@pytest.fixture
def sample_model():
    """Create a sample model dict."""
    return {
        "id": uuid4(),
        "name": "test-model",
        "version": 1,
        "description": "A test model",
        "base_model": "gpt-3.5-turbo",
        "provider": "openai",
        "external_model_id": "ft:gpt-3.5-turbo:test:abc123",
        "status": "staging",
    }


@pytest.fixture
def sample_jsonl_content():
    """Create sample JSONL content."""
    return """{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}]}
{"messages": [{"role": "user", "content": "How are you?"}, {"role": "assistant", "content": "I'm doing well, thanks!"}]}
{"messages": [{"role": "user", "content": "What's 2+2?"}, {"role": "assistant", "content": "2+2 equals 4."}]}
"""


@pytest.fixture
def sample_csv_content():
    """Create sample CSV content."""
    return """prompt,completion
Hello,Hi there!
How are you?,I'm doing well, thanks!
What's 2+2?,2+2 equals 4.
"""
