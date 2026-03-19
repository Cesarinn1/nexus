"""
Dataset Uploader

Handles file uploads, storage, and dataset management.
"""

import hashlib
import shutil
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from src.config import settings
from src.database.models import Dataset, DatasetStatus
from src.datasets.validator import DatasetValidator, ValidationResult


class DatasetUploader:
    """
    Handles dataset uploads and management.

    Provides functionality for:
    - Uploading dataset files
    - Validating and cleaning datasets
    - Versioning datasets
    - Retrieving dataset previews and statistics
    """

    def __init__(self, storage_path: Optional[str] = None):
        """
        Initialize uploader.

        Args:
            storage_path: Base path for storing datasets.
        """
        self.storage_path = Path(storage_path or settings.storage_path) / "datasets"
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.validator = DatasetValidator()

    def upload(
        self,
        db: Session,
        file: BinaryIO,
        filename: str,
        name: str,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None,
        auto_clean: bool = True,
    ) -> Dataset:
        """
        Upload a new dataset.

        Args:
            db: Database session
            file: File-like object with dataset content
            filename: Original filename
            name: Dataset name
            description: Optional description
            tags: Optional list of tags
            auto_clean: Whether to automatically clean the dataset

        Returns:
            Created Dataset model
        """
        # Generate unique ID and paths
        dataset_id = uuid4()
        file_ext = Path(filename).suffix.lower()
        stored_filename = f"{dataset_id}{file_ext}"
        file_path = self.storage_path / stored_filename

        # Save file
        content = file.read()
        file_size = len(content)

        with open(file_path, "wb") as f:
            f.write(content)

        # Create dataset record
        dataset = Dataset(
            id=dataset_id,
            name=name,
            description=description,
            version=self._get_next_version(db, name),
            format=file_ext.lstrip("."),
            file_path=str(file_path),
            file_size_bytes=file_size,
            status=DatasetStatus.PROCESSING,
            tags=tags or [],
        )

        db.add(dataset)
        db.commit()
        db.refresh(dataset)

        # Process dataset
        try:
            self._process_dataset(db, dataset, auto_clean)
        except Exception as e:
            dataset.status = DatasetStatus.ERROR
            dataset.error_message = str(e)
            db.commit()

        return dataset

    def _get_next_version(self, db: Session, name: str) -> int:
        """Get the next version number for a dataset name."""
        existing = db.query(Dataset).filter(Dataset.name == name).order_by(
            Dataset.version.desc()
        ).first()
        return (existing.version + 1) if existing else 1

    def _process_dataset(self, db: Session, dataset: Dataset, auto_clean: bool) -> None:
        """Process and validate a dataset."""
        file_path = Path(dataset.file_path)

        # Validate
        dataset.status = DatasetStatus.VALIDATING
        db.commit()

        validation_result = self.validator.validate(file_path)

        if not validation_result.is_valid:
            if auto_clean:
                # Try to clean the dataset
                cleaned_path = file_path.with_suffix(f".cleaned{file_path.suffix}")
                _, clean_stats = self.validator.clean_dataset(file_path, cleaned_path)

                # Replace original with cleaned
                shutil.move(str(cleaned_path), str(file_path))

                # Re-validate
                validation_result = self.validator.validate(file_path)

        if not validation_result.is_valid:
            dataset.status = DatasetStatus.ERROR
            dataset.error_message = "; ".join(
                f"Row {e.row}: {e.message}" for e in validation_result.errors[:5]
            )
            db.commit()
            return

        # Update statistics
        stats = validation_result.stats
        dataset.total_examples = stats.get("total_examples", 0)
        dataset.total_tokens = stats.get("total_tokens", 0)
        dataset.avg_tokens_per_example = stats.get("avg_tokens_per_example", 0)
        dataset.statistics = stats
        dataset.status = DatasetStatus.READY
        db.commit()

    def get_dataset(self, db: Session, dataset_id: UUID) -> Optional[Dataset]:
        """Get a dataset by ID."""
        return db.query(Dataset).filter(Dataset.id == dataset_id).first()

    def list_datasets(
        self,
        db: Session,
        status: Optional[DatasetStatus] = None,
        name_filter: Optional[str] = None,
        tags: Optional[List[str]] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> List[Dataset]:
        """
        List datasets with optional filtering.

        Args:
            db: Database session
            status: Filter by status
            name_filter: Filter by name (partial match)
            tags: Filter by tags (any match)
            skip: Number of records to skip
            limit: Maximum records to return

        Returns:
            List of matching datasets
        """
        query = db.query(Dataset)

        if status:
            query = query.filter(Dataset.status == status)

        if name_filter:
            query = query.filter(Dataset.name.ilike(f"%{name_filter}%"))

        if tags:
            for tag in tags:
                query = query.filter(Dataset.tags.contains([tag]))

        return query.order_by(Dataset.created_at.desc()).offset(skip).limit(limit).all()

    def get_preview(
        self,
        db: Session,
        dataset_id: UUID,
        num_rows: int = 10,
    ) -> Dict:
        """
        Get a preview of dataset contents.

        Args:
            db: Database session
            dataset_id: Dataset ID
            num_rows: Number of rows to preview

        Returns:
            Dict with preview data
        """
        dataset = self.get_dataset(db, dataset_id)
        if not dataset:
            return {"error": "Dataset not found"}

        file_path = Path(dataset.file_path)
        if not file_path.exists():
            return {"error": "Dataset file not found"}

        import json
        import pandas as pd

        preview_data = []

        if dataset.format == "csv":
            df = pd.read_csv(file_path, nrows=num_rows)
            preview_data = df.to_dict(orient="records")
        elif dataset.format in ["jsonl", "json"]:
            with open(file_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= num_rows:
                        break
                    if line.strip():
                        preview_data.append(json.loads(line))
        elif dataset.format == "txt":
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                parts = content.split("\n\n")[:num_rows]
                preview_data = [{"text": part.strip()} for part in parts if part.strip()]

        return {
            "dataset_id": str(dataset.id),
            "name": dataset.name,
            "format": dataset.format,
            "total_examples": dataset.total_examples,
            "preview_count": len(preview_data),
            "data": preview_data,
        }

    def delete_dataset(self, db: Session, dataset_id: UUID) -> bool:
        """
        Delete a dataset.

        Args:
            db: Database session
            dataset_id: Dataset ID

        Returns:
            True if deleted, False if not found
        """
        dataset = self.get_dataset(db, dataset_id)
        if not dataset:
            return False

        # Delete file
        file_path = Path(dataset.file_path)
        if file_path.exists():
            file_path.unlink()

        # Delete record
        db.delete(dataset)
        db.commit()
        return True

    def get_statistics(self, db: Session, dataset_id: UUID) -> Dict:
        """
        Get detailed statistics for a dataset.

        Args:
            db: Database session
            dataset_id: Dataset ID

        Returns:
            Dict with statistics
        """
        dataset = self.get_dataset(db, dataset_id)
        if not dataset:
            return {"error": "Dataset not found"}

        return {
            "dataset_id": str(dataset.id),
            "name": dataset.name,
            "version": dataset.version,
            "format": dataset.format,
            "file_size_bytes": dataset.file_size_bytes,
            "file_size_mb": round(dataset.file_size_bytes / (1024 * 1024), 2),
            "total_examples": dataset.total_examples,
            "total_tokens": dataset.total_tokens,
            "avg_tokens_per_example": round(dataset.avg_tokens_per_example, 2),
            "statistics": dataset.statistics,
            "status": dataset.status.value,
            "created_at": dataset.created_at.isoformat(),
        }

    def duplicate_dataset(
        self,
        db: Session,
        dataset_id: UUID,
        new_name: Optional[str] = None,
    ) -> Optional[Dataset]:
        """
        Create a copy of a dataset.

        Args:
            db: Database session
            dataset_id: Source dataset ID
            new_name: Optional new name (defaults to same name, new version)

        Returns:
            New Dataset model or None if source not found
        """
        source = self.get_dataset(db, dataset_id)
        if not source:
            return None

        # Copy file
        source_path = Path(source.file_path)
        new_id = uuid4()
        new_path = self.storage_path / f"{new_id}{source_path.suffix}"
        shutil.copy(str(source_path), str(new_path))

        # Create new dataset
        name = new_name or source.name
        new_dataset = Dataset(
            id=new_id,
            name=name,
            description=source.description,
            version=self._get_next_version(db, name),
            format=source.format,
            file_path=str(new_path),
            file_size_bytes=source.file_size_bytes,
            total_examples=source.total_examples,
            total_tokens=source.total_tokens,
            avg_tokens_per_example=source.avg_tokens_per_example,
            statistics=source.statistics,
            status=DatasetStatus.READY,
            tags=source.tags.copy() if source.tags else [],
        )

        db.add(new_dataset)
        db.commit()
        db.refresh(new_dataset)
        return new_dataset


# Global uploader instance
dataset_uploader = DatasetUploader()
