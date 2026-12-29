"""
Borrado de información huérfana.

Las sesiones viven en memoria: si el servidor se apaga o alguien cierra la
pestaña, pueden quedar archivos en disco, en el bucket o en el corpus del RAG.
Este barrido no depende de la memoria: borra por antigüedad lo que no
pertenece a una sesión activa. Nunca toca los formularios de feedback.
"""
from __future__ import annotations

import logging
import os
import shutil
import time
from datetime import datetime, timezone
from typing import Iterable, Set

from app.config import settings

logger = logging.getLogger(__name__)


def sweep_disk(active_jobs: Set[str], max_age: int) -> int:
    if not os.path.isdir(settings.UPLOAD_DIR):
        return 0
    removed = 0
    for entry in os.scandir(settings.UPLOAD_DIR):
        if (entry.is_dir(follow_symlinks=False) and entry.name.startswith("job_")
                and entry.name not in active_jobs and time.time() - entry.stat().st_mtime > max_age):
            shutil.rmtree(entry.path, ignore_errors=True)
            removed += 1
    return removed


def sweep_bucket(max_age: int) -> int:
    """Temporales de conversión en Cloud Build (solo el prefijo conversions/)."""
    if not settings.GCS_BUCKET:
        return 0
    from google.cloud import storage

    now = datetime.now(timezone.utc)
    removed = 0
    for blob in storage.Client().list_blobs(settings.GCS_BUCKET, prefix="conversions/"):
        if (now - blob.time_created).total_seconds() > max_age:
            blob.delete()
            removed += 1
    return removed


def sweep_all(active_jobs: Iterable[str], active_files: Set[str], max_age: int) -> dict:
    """Cada almacén se limpia por separado: un fallo no detiene a los demás."""
    tasks = {"disco": lambda: sweep_disk(set(active_jobs), max_age), "bucket": lambda: sweep_bucket(max_age)}
    if settings.GCP_PROJECT_ID:
        def rag_task() -> int:
            from app.rag import RAGEngine
            return RAGEngine().sweep_files(active_files, max_age)
        tasks["rag"] = rag_task

    result = {}
    for name, task in tasks.items():
        try:
            result[name] = task()
        except Exception as e:
            logger.warning("Limpieza de %s falló: %s", name, e)
            result[name] = "error"
    logger.info("Limpieza de huérfanos: %s", result)
    return result
