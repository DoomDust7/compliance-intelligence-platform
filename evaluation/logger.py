"""MLflow logging wrapper for compliance RAG evaluation."""

import logging
import os
from typing import Any

import mlflow

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "compliance_rag_eval"


class MLflowLogger:
    def __init__(self, tracking_uri: str | None = None) -> None:
        uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(EXPERIMENT_NAME)
        logger.info("MLflow logger initialised (tracking_uri=%s, experiment=%s)", uri, EXPERIMENT_NAME)

    def log_query_run(
        self,
        query: str,
        retrieval_latency_ms: float,
        generation_latency_ms: float,
        total_latency_ms: float,
        num_chunks_retrieved: int,
        faithfulness_score: float,
        model_used: str,
        policy_version_filter: str | None = None,
    ) -> str:
        """Log a single query run to MLflow.

        Returns the MLflow run ID.
        """
        with mlflow.start_run() as run:
            # Log query and config as params (strings)
            mlflow.log_param("query", query[:250])  # MLflow param limit
            mlflow.log_param("model_used", model_used)
            mlflow.log_param("policy_version_filter", policy_version_filter or "none")

            # Log performance metrics as numeric values
            mlflow.log_metric("retrieval_latency_ms", retrieval_latency_ms)
            mlflow.log_metric("generation_latency_ms", generation_latency_ms)
            mlflow.log_metric("total_latency_ms", total_latency_ms)
            mlflow.log_metric("num_chunks_retrieved", num_chunks_retrieved)
            mlflow.log_metric("faithfulness_score", faithfulness_score)

            run_id = run.info.run_id
            logger.debug("Logged MLflow run %s (total_latency=%.1fms)", run_id, total_latency_ms)
            return run_id
