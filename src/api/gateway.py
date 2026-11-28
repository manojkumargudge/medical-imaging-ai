"""Authentication delegated to the HTTPS gateway in the hosted demo."""

import os
import re
from secrets import compare_digest

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import RequestResponseEndpoint

_USER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]{0,99}")


def configure_gateway(app: FastAPI) -> None:
    if os.getenv("DEMO_GATEWAY_REQUIRED", "0") != "1":
        return
    secret = os.environ["DEMO_GATEWAY_SECRET"]
    origin = os.environ["DEMO_ORIGIN"]
    reviewers = set(os.environ.get("DEMO_REVIEWERS", "").split())
    if not re.fullmatch(r"[a-f0-9]{64}", secret) or not re.fullmatch(
        r"https://[a-z0-9.-]+", origin
    ):
        raise ValueError("configure the demo gateway secret and HTTPS origin")
    if not reviewers or any(not _USER.fullmatch(user) for user in reviewers):
        raise ValueError("configure at least one valid demo reviewer account")
    secret_bytes = secret.encode("ascii")

    @app.middleware("http")
    async def authenticate(request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.scope["path"]
        if path == "/api/health" and request.method in ("GET", "HEAD"):
            response = await call_next(request)
            # Preserve readiness status for Docker without publishing dependency details.
            return JSONResponse(
                {"ok": response.status_code == 200}, status_code=response.status_code
            )

        credentials = request.headers.getlist("x-demo-gateway-secret")
        identities = request.headers.getlist("x-demo-user")
        if (
            len(credentials) != 1
            or not compare_digest(credentials[0].encode("utf-8"), secret_bytes)
            or len(identities) != 1
            or not _USER.fullmatch(identities[0])
        ):
            return JSONResponse({"detail": "gateway authentication required"}, status_code=401)
        user = identities[0]
        if request.method not in ("GET", "HEAD", "OPTIONS") and (
            request.headers.get("origin") != origin or user not in reviewers
        ):
            return JSONResponse({"detail": "request is not authorized"}, status_code=403)
        if path.rstrip("/") == "/api/audit" and user not in reviewers:
            return JSONResponse({"detail": "reviewer access required"}, status_code=403)
        request.state.demo_user = user
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response
