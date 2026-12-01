"""Tests for the App's HTTP metrics: one duration point per request, labelled by route template and status."""

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from docs_curator.app.http_metrics import METRIC_NAME, configure_http_metrics


def build() -> tuple[TestClient, InMemoryMetricReader]:
    """Build an app with an OK route, a failing route and a templated route, measured in memory."""
    app = FastAPI()

    @app.get("/ok")
    def ok() -> dict:
        return {"ok": True}

    @app.get("/boom")
    def boom() -> None:
        raise HTTPException(status_code=503)

    @app.get("/api/conversations/{conversation_id}")
    def conversation(conversation_id: str) -> list:
        return []

    reader = InMemoryMetricReader()
    configure_http_metrics(app, reader=reader)
    return TestClient(app), reader


def points(reader: InMemoryMetricReader) -> dict[tuple, int]:
    """Return the request count per (route, method, status)."""
    counts = {}
    for resource in reader.get_metrics_data().resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                if metric.name == METRIC_NAME:
                    for point in metric.data.data_points:
                        attributes = point.attributes
                        key = (
                            attributes["http.route"],
                            attributes["http.request.method"],
                            attributes["http.response.status_code"],
                        )
                        counts[key] = point.count
    return counts


def test_requests_are_counted_by_route_template_and_status() -> None:
    """Statuses are recorded, errors included, and ids in paths never become labels."""
    client, reader = build()
    client.get("/ok")
    client.get("/ok")
    client.get("/boom")
    client.get("/api/conversations/secret-id-123")
    counts = points(reader)
    assert counts[("/ok", "GET", 200)] == 2
    assert counts[("/boom", "GET", 503)] == 1
    assert counts[("/api/conversations/{conversation_id}", "GET", 200)] == 1
    assert not any("secret-id-123" in str(key) for key in counts)


def test_nothing_is_set_up_without_the_platform_endpoint(monkeypatch) -> None:  # noqa: ANN001
    """Locally (no OTEL_EXPORTER_OTLP_ENDPOINT) the App runs without metrics."""
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert configure_http_metrics(FastAPI()) is None
