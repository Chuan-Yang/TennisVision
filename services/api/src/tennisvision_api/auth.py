"""Shared-secret auth for exposing the local API through a tunnel.

Accepted as `Authorization: Bearer <token>`, or as a `token` query parameter for URLs the
browser loads directly (a <video src> cannot send headers).
"""

from __future__ import annotations

import hmac

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

OPEN_PATHS = {"/api/health"}


class TokenAuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, token: str):
        super().__init__(app)
        self._token = token.encode()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        path = request.url.path
        if request.method == "OPTIONS" or not path.startswith("/api/") or path in OPEN_PATHS:
            return await call_next(request)
        header = request.headers.get("authorization", "")
        supplied = header[7:] if header.lower().startswith("bearer ") else ""
        supplied = supplied or request.query_params.get("token", "")
        if not hmac.compare_digest(supplied.encode(), self._token):
            return JSONResponse({"detail": "invalid or missing token"}, status_code=401)
        return await call_next(request)
