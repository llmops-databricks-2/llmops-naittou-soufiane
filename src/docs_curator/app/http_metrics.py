"""HTTP request metrics of the App, exported with OpenTelemetry to the App's UC metrics table.

Databricks Apps set OTEL_EXPORTER_OTLP_ENDPOINT when the App has telemetry export configured
(resources/docs_agent_app.yml): the histogram app.http.request.duration, with route, method and status
code, then lands in <catalog>.<schema>.app_otel_metrics every 30 s. No request or response content is recorded.
Without the endpoint (locally, in tests) nothing is set up.
"""

import os
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from fastapi import FastAPI
from opentelemetry.sdk.metrics import Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import AggregationTemporality, MetricReader, PeriodicExportingMetricReader

METRIC_NAME = "app.http.request.duration"
Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def configure_http_metrics(app: FastAPI, reader: MetricReader | None = None) -> MeterProvider | None:
    """Add the duration histogram middleware when App telemetry export is configured; return its provider.

    The reader defaults to an OTLP export every 30 s to the platform's endpoint; tests pass an in-memory one.
    """
    if reader is None:
        if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
            return None
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter  # noqa: PLC0415

        # Delta temporality: each export holds the requests since the previous one, so SUM() over rows works
        exporter = OTLPMetricExporter(preferred_temporality={Histogram: AggregationTemporality.DELTA})
        reader = PeriodicExportingMetricReader(exporter, export_interval_millis=30_000)
    provider = MeterProvider(metric_readers=[reader])
    duration = provider.get_meter("docs_curator.app").create_histogram(
        METRIC_NAME, unit="s", description="Duration of HTTP requests to the App"
    )
    app.add_middleware(HttpMetricsMiddleware, duration=duration)
    return provider


class HttpMetricsMiddleware:
    """Record each HTTP response's duration with its route template, method and status, errors included."""

    def __init__(self, app: ASGIApp, duration: Any) -> None:  # noqa: ANN401 - an OpenTelemetry histogram
        self.app = app
        self.duration = duration

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Time the request; a request failing before its response counts as a 500."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started, status = time.perf_counter(), 500

        async def send_and_record_status(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_record_status)
        finally:
            route = scope.get("route")
            self.duration.record(
                time.perf_counter() - started,
                {
                    # The route template (/api/conversations/{conversation_id}), never the raw path or its ids
                    "http.route": getattr(route, "path", "<unmatched>"),
                    "http.request.method": scope.get("method", "UNKNOWN"),
                    "http.response.status_code": status,
                },
            )
