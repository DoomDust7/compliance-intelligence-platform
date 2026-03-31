"""POST /ingest endpoint — multipart file upload → ingestion pipeline."""

import logging
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from api.models import IngestResponse
from ingestion.ingest import ingest_document

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(
    request: Request,
    file: UploadFile = File(..., description="PDF or plain text policy document"),
    policy_version: str = Form(..., description="Policy version string, e.g. v2.1"),
    effective_date: str | None = Form(default=None, description="Effective date (ISO 8601), e.g. 2024-01-01"),
) -> IngestResponse:
    """Ingest a policy document into Qdrant and ElasticSearch.

    Accepts multipart/form-data with:
      - file: binary content of PDF or .txt file
      - policy_version: string
      - effective_date: optional ISO date string
    """
    state = request.app.state
    settings = state.settings

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    # Write upload to a temp file so the ingestion pipeline can read it
    suffix = Path(file.filename).suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
        content = await file.read()
        tmp.write(content)

    try:
        chunks_ingested = await ingest_document(
            file_path=tmp_path,
            policy_version=policy_version,
            effective_date=effective_date or None,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            qdrant_host=settings.QDRANT_HOST,
            qdrant_port=settings.QDRANT_PORT,
            es_host=settings.ES_HOST,
            es_port=settings.ES_PORT,
            openai_api_key=settings.OPENAI_API_KEY,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Ingestion failed for file '%s': %s", file.filename, exc)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")
    finally:
        os.unlink(tmp_path)

    logger.info("Ingested '%s' → %d chunks (version=%s)", file.filename, chunks_ingested, policy_version)

    return IngestResponse(status="ok", chunks_ingested=chunks_ingested)
