"""
Dataset API Router

REST endpoints for dataset management.
"""

from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.database.models import DatasetStatus
from src.database.postgres import get_db
from src.datasets.uploader import dataset_uploader


router = APIRouter(prefix="/datasets", tags=["datasets"])


# ============================================================================
# Pydantic Models
# ============================================================================


class DatasetBase(BaseModel):
    """Base dataset schema."""
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    tags: Optional[List[str]] = None


class DatasetCreate(DatasetBase):
    """Schema for creating a dataset via JSON (not file upload)."""
    pass


class DatasetResponse(BaseModel):
    """Dataset response schema."""
    id: UUID
    name: str
    description: Optional[str]
    version: int
    format: str
    file_size_bytes: int
    total_examples: int
    total_tokens: int
    avg_tokens_per_example: float
    status: str
    tags: List[str]
    created_at: str
    updated_at: str

    class Config:
        from_attributes = True


class DatasetListResponse(BaseModel):
    """Response for listing datasets."""
    total: int
    datasets: List[DatasetResponse]


class DatasetPreviewResponse(BaseModel):
    """Response for dataset preview."""
    dataset_id: str
    name: str
    format: str
    total_examples: int
    preview_count: int
    data: List[dict]


class DatasetStatsResponse(BaseModel):
    """Response for dataset statistics."""
    dataset_id: str
    name: str
    version: int
    format: str
    file_size_bytes: int
    file_size_mb: float
    total_examples: int
    total_tokens: int
    avg_tokens_per_example: float
    statistics: dict
    status: str
    created_at: str


class ValidationErrorItem(BaseModel):
    """Single validation error."""
    row: int
    field: str
    message: str
    severity: str


class ValidationResponse(BaseModel):
    """Response for dataset validation."""
    is_valid: bool
    errors: List[ValidationErrorItem]
    warnings: List[ValidationErrorItem]
    stats: dict


# ============================================================================
# Endpoints
# ============================================================================


@router.post("", response_model=DatasetResponse, status_code=201)
async def upload_dataset(
    file: UploadFile = File(..., description="Dataset file (CSV, JSONL, or TXT)"),
    name: str = Form(..., description="Dataset name"),
    description: Optional[str] = Form(None, description="Dataset description"),
    tags: Optional[str] = Form(None, description="Comma-separated tags"),
    auto_clean: bool = Form(True, description="Automatically clean dataset"),
    db: Session = Depends(get_db),
):
    """
    Upload a new dataset.

    Supports CSV, JSONL, and TXT formats. The dataset will be validated
    and optionally cleaned automatically.

    Returns the created dataset with statistics.
    """
    # Validate file type
    allowed_extensions = {".csv", ".jsonl", ".json", ".txt"}
    file_ext = "." + file.filename.split(".")[-1].lower() if "." in file.filename else ""

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )

    # Parse tags
    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    # Upload dataset
    try:
        dataset = dataset_uploader.upload(
            db=db,
            file=file.file,
            filename=file.filename,
            name=name,
            description=description,
            tags=tag_list,
            auto_clean=auto_clean,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

    if dataset.status == DatasetStatus.ERROR:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset validation failed: {dataset.error_message}"
        )

    return DatasetResponse(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        version=dataset.version,
        format=dataset.format,
        file_size_bytes=dataset.file_size_bytes,
        total_examples=dataset.total_examples,
        total_tokens=dataset.total_tokens,
        avg_tokens_per_example=dataset.avg_tokens_per_example,
        status=dataset.status.value,
        tags=dataset.tags or [],
        created_at=dataset.created_at.isoformat(),
        updated_at=dataset.updated_at.isoformat(),
    )


@router.get("", response_model=DatasetListResponse)
async def list_datasets(
    status: Optional[str] = Query(None, description="Filter by status"),
    name: Optional[str] = Query(None, description="Filter by name (partial match)"),
    tags: Optional[str] = Query(None, description="Filter by tags (comma-separated)"),
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum records to return"),
    db: Session = Depends(get_db),
):
    """
    List all datasets with optional filtering.

    Supports filtering by status, name, and tags.
    """
    # Parse status
    status_enum = None
    if status:
        try:
            status_enum = DatasetStatus(status)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status. Valid values: {[s.value for s in DatasetStatus]}"
            )

    # Parse tags
    tag_list = [t.strip() for t in tags.split(",")] if tags else None

    datasets = dataset_uploader.list_datasets(
        db=db,
        status=status_enum,
        name_filter=name,
        tags=tag_list,
        skip=skip,
        limit=limit,
    )

    return DatasetListResponse(
        total=len(datasets),
        datasets=[
            DatasetResponse(
                id=d.id,
                name=d.name,
                description=d.description,
                version=d.version,
                format=d.format,
                file_size_bytes=d.file_size_bytes,
                total_examples=d.total_examples,
                total_tokens=d.total_tokens,
                avg_tokens_per_example=d.avg_tokens_per_example,
                status=d.status.value,
                tags=d.tags or [],
                created_at=d.created_at.isoformat(),
                updated_at=d.updated_at.isoformat(),
            )
            for d in datasets
        ],
    )


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(
    dataset_id: UUID,
    db: Session = Depends(get_db),
):
    """Get a specific dataset by ID."""
    dataset = dataset_uploader.get_dataset(db, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    return DatasetResponse(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        version=dataset.version,
        format=dataset.format,
        file_size_bytes=dataset.file_size_bytes,
        total_examples=dataset.total_examples,
        total_tokens=dataset.total_tokens,
        avg_tokens_per_example=dataset.avg_tokens_per_example,
        status=dataset.status.value,
        tags=dataset.tags or [],
        created_at=dataset.created_at.isoformat(),
        updated_at=dataset.updated_at.isoformat(),
    )


@router.get("/{dataset_id}/preview", response_model=DatasetPreviewResponse)
async def get_dataset_preview(
    dataset_id: UUID,
    rows: int = Query(10, ge=1, le=100, description="Number of rows to preview"),
    db: Session = Depends(get_db),
):
    """
    Get a preview of dataset contents.

    Returns the first N rows of the dataset.
    """
    preview = dataset_uploader.get_preview(db, dataset_id, num_rows=rows)
    if "error" in preview:
        raise HTTPException(status_code=404, detail=preview["error"])

    return DatasetPreviewResponse(**preview)


@router.get("/{dataset_id}/stats", response_model=DatasetStatsResponse)
async def get_dataset_statistics(
    dataset_id: UUID,
    db: Session = Depends(get_db),
):
    """Get detailed statistics for a dataset."""
    stats = dataset_uploader.get_statistics(db, dataset_id)
    if "error" in stats:
        raise HTTPException(status_code=404, detail=stats["error"])

    return DatasetStatsResponse(**stats)


@router.delete("/{dataset_id}", status_code=204)
async def delete_dataset(
    dataset_id: UUID,
    db: Session = Depends(get_db),
):
    """Delete a dataset."""
    deleted = dataset_uploader.delete_dataset(db, dataset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return None


@router.post("/{dataset_id}/duplicate", response_model=DatasetResponse, status_code=201)
async def duplicate_dataset(
    dataset_id: UUID,
    new_name: Optional[str] = Query(None, description="New name for the duplicate"),
    db: Session = Depends(get_db),
):
    """
    Create a copy of a dataset.

    If no new name is provided, the duplicate will have the same name
    but a new version number.
    """
    dataset = dataset_uploader.duplicate_dataset(db, dataset_id, new_name)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    return DatasetResponse(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        version=dataset.version,
        format=dataset.format,
        file_size_bytes=dataset.file_size_bytes,
        total_examples=dataset.total_examples,
        total_tokens=dataset.total_tokens,
        avg_tokens_per_example=dataset.avg_tokens_per_example,
        status=dataset.status.value,
        tags=dataset.tags or [],
        created_at=dataset.created_at.isoformat(),
        updated_at=dataset.updated_at.isoformat(),
    )


@router.post("/validate", response_model=ValidationResponse)
async def validate_dataset(
    file: UploadFile = File(..., description="Dataset file to validate"),
):
    """
    Validate a dataset file without uploading it.

    Returns validation results including errors, warnings, and statistics.
    """
    import tempfile
    from pathlib import Path
    from src.datasets.validator import DatasetValidator

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        validator = DatasetValidator()
        result = validator.validate(tmp_path)

        return ValidationResponse(
            is_valid=result.is_valid,
            errors=[
                ValidationErrorItem(
                    row=e.row,
                    field=e.field,
                    message=e.message,
                    severity=e.severity,
                )
                for e in result.errors
            ],
            warnings=[
                ValidationErrorItem(
                    row=w.row,
                    field=w.field,
                    message=w.message,
                    severity=w.severity,
                )
                for w in result.warnings
            ],
            stats=result.stats,
        )
    finally:
        tmp_path.unlink()
