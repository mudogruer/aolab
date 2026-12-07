"""Serve the local dashboard document and its bundled assets."""

from importlib.resources import files

from fastapi import FastAPI
from starlette.responses import Response

_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "connect-src 'self'; frame-ancestors 'none'; "
        "base-uri 'none'; form-action 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


def _asset(name: str, content_type: str) -> Response:
    content = files("agent_optimizer_lab.service").joinpath("dashboard_assets", name)
    return Response(
        content.read_bytes(), media_type=content_type, headers=_SECURITY_HEADERS
    )


def mount_dashboard(app: FastAPI) -> None:
    @app.get("/dashboard", include_in_schema=False)
    def dashboard() -> Response:
        return _asset("index.html", "text/html")

    @app.get("/dashboard/assets/app.js", include_in_schema=False)
    def script() -> Response:
        return _asset("app.js", "text/javascript")

    @app.get("/dashboard/assets/styles.css", include_in_schema=False)
    def style() -> Response:
        return _asset("styles.css", "text/css")
