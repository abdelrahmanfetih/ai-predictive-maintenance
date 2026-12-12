from time import perf_counter

from fastapi import Request, Response
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

REQUESTS = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["endpoint", "status"],
)

LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration",
    ["endpoint"],
)


def setup_monitoring(app):

    @app.middleware("http")
    async def monitor(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)

        started = perf_counter()
        status = 500

        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unknown")

            REQUESTS.labels(endpoint, str(status)).inc()
            LATENCY.labels(endpoint).observe(
                perf_counter() - started
            )

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(
            content=generate_latest(),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )
