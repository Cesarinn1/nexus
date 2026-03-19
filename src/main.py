"""
Nexus - LLM Fine-tuning and Evaluation Platform

Main FastAPI application entry point.
"""

from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import structlog

from src.config import settings
from src.database.postgres import init_db


# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer() if not settings.debug else structlog.dev.ConsoleRenderer(),
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting Nexus API", version=settings.app_version)

    # Initialize database
    try:
        init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.error("Failed to initialize database", error=str(e))
        raise

    yield

    # Shutdown
    logger.info("Shutting down Nexus API")


# Create FastAPI application
app = FastAPI(
    title="Nexus",
    description="""
    ## LLM Fine-tuning and Evaluation Platform

    Nexus provides a complete platform for fine-tuning, evaluating, and deploying
    large language models. It supports both OpenAI and Hugging Face models.

    ### Key Features

    - **Dataset Management**: Upload, validate, and version datasets
    - **Fine-tuning**: Train models using OpenAI or Hugging Face
    - **Evaluation**: Automatic evaluation using Claude as a judge
    - **Model Registry**: Version and manage trained models
    - **Deployment**: Deploy models as REST API endpoints
    - **Monitoring**: Integration with Argos for production monitoring

    ### Authentication

    Most endpoints require authentication via API key in the `X-API-Key` header.
    """,
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Exception Handlers
# ============================================================================


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle ValueError exceptions."""
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions."""
    logger.error(
        "Unhandled exception",
        error=str(exc),
        path=request.url.path,
        method=request.method,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# ============================================================================
# Include Routers
# ============================================================================

from src.api.datasets import router as datasets_router
from src.api.experiments import router as experiments_router
from src.api.models import router as models_router
from src.api.deployments import router as deployments_router
from src.api.metrics import router as metrics_router

app.include_router(datasets_router, prefix="/api/v1")
app.include_router(experiments_router, prefix="/api/v1")
app.include_router(models_router, prefix="/api/v1")
app.include_router(deployments_router, prefix="/api/v1")
app.include_router(metrics_router, prefix="/api/v1")


# ============================================================================
# Health & Info Endpoints
# ============================================================================


@app.get("/", tags=["info"])
async def root() -> Dict[str, str]:
    """Root endpoint with API information."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["info"])
async def health_check() -> Dict[str, Any]:
    """Health check endpoint."""
    from src.database.postgres import engine

    # Check database
    db_healthy = True
    try:
        with engine.connect() as conn:
            conn.execute("SELECT 1")
    except Exception:
        db_healthy = False

    # Check services
    services = {
        "database": db_healthy,
        "openai": bool(settings.openai_api_key),
        "anthropic": bool(settings.anthropic_api_key),
        "huggingface": bool(settings.huggingface_token),
        "argos": bool(settings.argos_api_url),
    }

    status = "healthy" if db_healthy else "unhealthy"

    return {
        "status": status,
        "version": settings.app_version,
        "services": services,
    }


@app.get("/api/v1", tags=["info"])
async def api_info() -> Dict[str, Any]:
    """API version information."""
    return {
        "version": "v1",
        "endpoints": {
            "datasets": "/api/v1/datasets",
            "experiments": "/api/v1/experiments",
            "models": "/api/v1/models",
            "deployments": "/api/v1/deployments",
            "metrics": "/api/v1/metrics",
        },
    }


# ============================================================================
# Development Endpoints (Debug mode only)
# ============================================================================

if settings.debug:
    @app.post("/api/v1/dev/reset-db", tags=["development"])
    async def reset_database():
        """Reset the database. Only available in debug mode."""
        from src.database.postgres import drop_db, init_db

        drop_db()
        init_db()
        return {"message": "Database reset successfully"}


# ============================================================================
# Run with Uvicorn
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info",
    )
