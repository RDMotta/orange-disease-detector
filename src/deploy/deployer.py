import logging
import time
from typing import Optional

import mlflow
import mlflow.pytorch

from src.config.settings import settings

logger = logging.getLogger(__name__)

# Maximum seconds to wait for an endpoint to become ready
_ENDPOINT_READY_TIMEOUT_S = 600
_POLL_INTERVAL_S = 15


class DatabricksDeployer:
    """Manages model registration and serving endpoint deployment on Databricks."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        serving_endpoint_name: Optional[str] = None,
        catalog: Optional[str] = None,
        schema: Optional[str] = None,
    ) -> None:
        self.model_name = model_name or settings.MODEL_NAME
        self.serving_endpoint_name = serving_endpoint_name or settings.SERVING_ENDPOINT_NAME
        self.catalog = catalog or "orange_disease_catalog"
        self.schema = schema or "orange_disease_schema"

        # Lazy-import to allow running without databricks-sdk installed locally
        from databricks.sdk import WorkspaceClient

        self._client = WorkspaceClient(
            host=settings.DATABRICKS_HOST,
            token=settings.DATABRICKS_TOKEN,
        )

    # ------------------------------------------------------------------
    # High-level deploy workflow
    # ------------------------------------------------------------------

    def deploy_model(
        self,
        mlflow_run_id: str,
        model_version: Optional[str] = None,
        workload_size: str = "Small",
        scale_to_zero: bool = True,
    ) -> str:
        """Register model and create/update serving endpoint. Returns endpoint URL."""
        registered_version = self.register_model(mlflow_run_id)
        version_str = model_version or str(registered_version.version)

        existing = self._get_endpoint()
        if existing is None:
            self.create_endpoint(version_str, workload_size, scale_to_zero)
        else:
            self.update_endpoint(version_str, workload_size, scale_to_zero)

        self._wait_for_endpoint_ready()

        endpoint_url = f"{settings.DATABRICKS_HOST}/serving-endpoints/{self.serving_endpoint_name}/invocations"
        logger.info("Deployment complete. Endpoint URL: %s", endpoint_url)
        return endpoint_url

    # ------------------------------------------------------------------
    # MLflow / Unity Catalog model registration
    # ------------------------------------------------------------------

    def register_model(self, mlflow_run_id: str) -> "mlflow.entities.model_registry.ModelVersion":
        """Register the model artifact from ``mlflow_run_id`` in Unity Catalog."""
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)

        full_model_name = f"{self.catalog}.{self.schema}.{self.model_name}"
        model_uri = f"runs:/{mlflow_run_id}/model"

        logger.info("Registering model '%s' from run '%s'", full_model_name, mlflow_run_id)
        registered = mlflow.register_model(model_uri=model_uri, name=full_model_name)
        logger.info(
            "Model registered: %s version %s (status: %s)",
            full_model_name,
            registered.version,
            registered.status,
        )
        return registered

    # ------------------------------------------------------------------
    # Serving endpoint management
    # ------------------------------------------------------------------

    def create_endpoint(
        self,
        model_version: str,
        workload_size: str = "Small",
        scale_to_zero: bool = True,
    ) -> None:
        """Create a new Model Serving endpoint."""
        from databricks.sdk.service.serving import (
            EndpointCoreConfigInput,
            ServedModelInput,
            ServedModelInputWorkloadSize,
        )

        full_model_name = f"{self.catalog}.{self.schema}.{self.model_name}"
        logger.info("Creating serving endpoint '%s'", self.serving_endpoint_name)

        size_enum = ServedModelInputWorkloadSize[workload_size.upper()] if hasattr(
            ServedModelInputWorkloadSize, workload_size.upper()
        ) else ServedModelInputWorkloadSize.SMALL

        self._client.serving_endpoints.create(
            name=self.serving_endpoint_name,
            config=EndpointCoreConfigInput(
                served_models=[
                    ServedModelInput(
                        model_name=full_model_name,
                        model_version=model_version,
                        workload_size=size_enum,
                        scale_to_zero_enabled=scale_to_zero,
                    )
                ]
            ),
        )
        logger.info("Endpoint creation request submitted.")

    def update_endpoint(
        self,
        model_version: str,
        workload_size: str = "Small",
        scale_to_zero: bool = True,
    ) -> None:
        """Update an existing serving endpoint with a new model version."""
        from databricks.sdk.service.serving import (
            EndpointCoreConfigInput,
            ServedModelInput,
            ServedModelInputWorkloadSize,
        )

        full_model_name = f"{self.catalog}.{self.schema}.{self.model_name}"
        logger.info(
            "Updating endpoint '%s' to model version %s",
            self.serving_endpoint_name,
            model_version,
        )

        size_enum = ServedModelInputWorkloadSize[workload_size.upper()] if hasattr(
            ServedModelInputWorkloadSize, workload_size.upper()
        ) else ServedModelInputWorkloadSize.SMALL

        self._client.serving_endpoints.update_config(
            name=self.serving_endpoint_name,
            served_models=[
                ServedModelInput(
                    model_name=full_model_name,
                    model_version=model_version,
                    workload_size=size_enum,
                    scale_to_zero_enabled=scale_to_zero,
                )
            ],
        )
        logger.info("Endpoint update request submitted.")

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------

    def _get_endpoint(self):
        try:
            return self._client.serving_endpoints.get(name=self.serving_endpoint_name)
        except Exception:
            return None

    def _wait_for_endpoint_ready(self) -> None:
        """Poll the endpoint state until it is READY or timeout is exceeded."""
        logger.info(
            "Waiting for endpoint '%s' to become ready (timeout %ds)…",
            self.serving_endpoint_name,
            _ENDPOINT_READY_TIMEOUT_S,
        )
        deadline = time.time() + _ENDPOINT_READY_TIMEOUT_S
        while time.time() < deadline:
            endpoint = self._get_endpoint()
            if endpoint is None:
                time.sleep(_POLL_INTERVAL_S)
                continue

            state = getattr(endpoint, "state", None)
            ready_state = getattr(state, "ready", None)
            config_update = getattr(state, "config_update", None)

            logger.info(
                "Endpoint state: ready=%s, config_update=%s", ready_state, config_update
            )

            if str(ready_state) == "READY":
                logger.info("Endpoint is READY.")
                return

            time.sleep(_POLL_INTERVAL_S)

        raise TimeoutError(
            f"Endpoint '{self.serving_endpoint_name}' did not become READY "
            f"within {_ENDPOINT_READY_TIMEOUT_S} seconds."
        )
