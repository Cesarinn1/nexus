"""
Nexus Database Models

SQLAlchemy ORM models for all Nexus entities.
"""

import enum
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    Index,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Base class for all models."""
    pass


class DatasetStatus(str, enum.Enum):
    """Status of a dataset."""
    UPLOADING = "uploading"
    PROCESSING = "processing"
    VALIDATING = "validating"
    READY = "ready"
    ERROR = "error"


class ExperimentStatus(str, enum.Enum):
    """Status of a training experiment."""
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ModelStatus(str, enum.Enum):
    """Status of a model in the registry."""
    TRAINING = "training"
    EVALUATING = "evaluating"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


class DeploymentStatus(str, enum.Enum):
    """Status of a model deployment."""
    DEPLOYING = "deploying"
    ACTIVE = "active"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class Dataset(Base):
    """Dataset model for storing training data metadata."""

    __tablename__ = "datasets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    name = Column(String(255), nullable=False, index=True)
    description = Column(Text, nullable=True)
    version = Column(Integer, default=1)
    format = Column(String(50), nullable=False)  # csv, jsonl, txt
    file_path = Column(String(500), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)

    # Statistics
    total_examples = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    avg_tokens_per_example = Column(Float, default=0.0)
    statistics = Column(JSON, default=dict)  # Additional stats

    # Status
    status = Column(Enum(DatasetStatus), default=DatasetStatus.UPLOADING)
    error_message = Column(Text, nullable=True)

    # Metadata
    tags = Column(JSON, default=list)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    experiments = relationship("Experiment", back_populates="dataset")

    __table_args__ = (
        Index("ix_datasets_name_version", "name", "version"),
    )


class Experiment(Base):
    """Experiment model for tracking training runs."""

    __tablename__ = "experiments"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    name = Column(String(255), nullable=False, index=True)
    description = Column(Text, nullable=True)

    # Dataset reference
    dataset_id = Column(UUID(as_uuid=True), ForeignKey("datasets.id"), nullable=False)

    # Training configuration
    base_model = Column(String(255), nullable=False)  # e.g., "gpt-3.5-turbo", "meta-llama/Llama-2-7b"
    provider = Column(String(50), nullable=False)  # openai, huggingface
    hyperparameters = Column(JSON, default=dict)  # learning_rate, epochs, batch_size, etc.

    # Training state
    status = Column(Enum(ExperimentStatus), default=ExperimentStatus.PENDING)
    external_job_id = Column(String(255), nullable=True)  # OpenAI/HF job ID
    progress_percent = Column(Float, default=0.0)
    current_step = Column(Integer, default=0)
    total_steps = Column(Integer, nullable=True)

    # Results
    training_loss = Column(Float, nullable=True)
    validation_loss = Column(Float, nullable=True)
    loss_history = Column(JSON, default=list)
    metrics = Column(JSON, default=dict)

    # Output
    trained_model_id = Column(String(255), nullable=True)  # Fine-tuned model ID
    error_message = Column(Text, nullable=True)

    # Metadata
    tags = Column(JSON, default=list)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    dataset = relationship("Dataset", back_populates="experiments")
    model = relationship("Model", back_populates="experiment", uselist=False)
    evaluations = relationship("Evaluation", back_populates="experiment")

    __table_args__ = (
        Index("ix_experiments_status", "status"),
        Index("ix_experiments_provider", "provider"),
    )


class Model(Base):
    """Model registry for tracking trained models."""

    __tablename__ = "models"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    name = Column(String(255), nullable=False, index=True)
    version = Column(Integer, default=1)
    description = Column(Text, nullable=True)

    # Source
    experiment_id = Column(UUID(as_uuid=True), ForeignKey("experiments.id"), nullable=True)
    base_model = Column(String(255), nullable=False)
    provider = Column(String(50), nullable=False)
    external_model_id = Column(String(255), nullable=False)  # OpenAI/HF model ID

    # Status
    status = Column(Enum(ModelStatus), default=ModelStatus.STAGING)

    # Metadata
    hyperparameters = Column(JSON, default=dict)
    training_metrics = Column(JSON, default=dict)
    evaluation_metrics = Column(JSON, default=dict)
    dataset_info = Column(JSON, default=dict)

    # Usage stats
    total_requests = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)

    # Timestamps
    tags = Column(JSON, default=list)
    promoted_at = Column(DateTime, nullable=True)
    archived_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    experiment = relationship("Experiment", back_populates="model")
    deployments = relationship("Deployment", back_populates="model")
    api_keys = relationship("ModelAPIKey", back_populates="model")

    __table_args__ = (
        Index("ix_models_name_version", "name", "version"),
        Index("ix_models_status", "status"),
    )


class Evaluation(Base):
    """Evaluation results for trained models."""

    __tablename__ = "evaluations"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    experiment_id = Column(UUID(as_uuid=True), ForeignKey("experiments.id"), nullable=False)

    # Evaluation config
    evaluator_model = Column(String(255), default="claude-3-opus-20240229")
    sample_size = Column(Integer, default=100)

    # Status
    status = Column(String(50), default="pending")  # pending, running, completed, failed

    # Metrics
    accuracy = Column(Float, nullable=True)
    safety_score = Column(Float, nullable=True)
    coherence_score = Column(Float, nullable=True)
    hallucination_rate = Column(Float, nullable=True)
    avg_latency_ms = Column(Float, nullable=True)

    # Comparison with base
    base_model_accuracy = Column(Float, nullable=True)
    improvement_percent = Column(Float, nullable=True)

    # Detailed results
    detailed_results = Column(JSON, default=dict)
    sample_evaluations = Column(JSON, default=list)

    # Report
    report_path = Column(String(500), nullable=True)

    # Timestamps
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    experiment = relationship("Experiment", back_populates="evaluations")


class Deployment(Base):
    """Deployment configuration for serving models."""

    __tablename__ = "deployments"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    model_id = Column(UUID(as_uuid=True), ForeignKey("models.id"), nullable=False)

    # Endpoint config
    endpoint_name = Column(String(255), nullable=False, unique=True, index=True)
    endpoint_url = Column(String(500), nullable=True)

    # Status
    status = Column(Enum(DeploymentStatus), default=DeploymentStatus.DEPLOYING)

    # Rate limiting
    rate_limit_rpm = Column(Integer, default=100)  # Requests per minute
    rate_limit_tpm = Column(Integer, default=100000)  # Tokens per minute

    # Usage stats
    total_requests = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    avg_latency_ms = Column(Float, default=0.0)
    error_count = Column(Integer, default=0)

    # Argos integration
    argos_connected = Column(Boolean, default=False)
    argos_monitor_id = Column(String(255), nullable=True)

    # Timestamps
    deployed_at = Column(DateTime, nullable=True)
    stopped_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    model = relationship("Model", back_populates="deployments")
    request_logs = relationship("RequestLog", back_populates="deployment")


class ModelAPIKey(Base):
    """API keys for accessing deployed models."""

    __tablename__ = "model_api_keys"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    model_id = Column(UUID(as_uuid=True), ForeignKey("models.id"), nullable=False)

    name = Column(String(255), nullable=False)
    key_hash = Column(String(255), nullable=False, unique=True)
    key_prefix = Column(String(10), nullable=False)  # For identification

    # Permissions
    is_active = Column(Boolean, default=True)
    rate_limit_rpm = Column(Integer, nullable=True)  # Override model rate limit

    # Usage
    total_requests = Column(Integer, default=0)
    last_used_at = Column(DateTime, nullable=True)

    # Timestamps
    expires_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    model = relationship("Model", back_populates="api_keys")


class RequestLog(Base):
    """Logs for API requests to deployed models."""

    __tablename__ = "request_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    deployment_id = Column(UUID(as_uuid=True), ForeignKey("deployments.id"), nullable=False)

    # Request info
    request_id = Column(String(255), nullable=False, index=True)
    api_key_id = Column(UUID(as_uuid=True), nullable=True)

    # Tokens
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)

    # Performance
    latency_ms = Column(Float, nullable=True)

    # Status
    status_code = Column(Integer, default=200)
    error_message = Column(Text, nullable=True)

    # Timestamp
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    # Relationships
    deployment = relationship("Deployment", back_populates="request_logs")

    __table_args__ = (
        Index("ix_request_logs_deployment_created", "deployment_id", "created_at"),
    )
