"""
POST /api/v1/uploads/{kind}: the one way a browser sends this server a file
===========================================================================
The Datasets round (`docs/working/datasets-pipeline/INTERFACE_SPEC.md` §2.3): the
receiver behind "This computer" in Datasets (`src.webui.components.file_intake`).
The body is the file's raw bytes (``application/octet-stream``) with its
``Content-Length``; ``?name=`` is the file's original name. An operator route
(D8, ``dependencies=OPERATOR_ONLY``): a request D8 refuses gets 403 before the
route runs. Every other check is made before the body is read, and the bytes are
then streamed into the folder of their kind (`src.api.services.uploads`).

Answers ``201 {"upload_id", "kind", "name", "size_bytes", "sha256"}``: the file
is staged, nothing is started. A refusal answers in the service's one error shape,
``{"error": words, "status_code", "path"}``, with 400
(the kind, the name, a transfer that ended short or was left), 403 (D8), 408 (no
bytes for a minute), 409 (the folder is not set or not usable), 411 (no length),
413 (over the kind's limit, or more bytes than the length said) or 507 (no
space), and ``connection: close``, since its body may not have been read.

Gradio's own upload route stays refused in front of the dashboard
(`src.api.middleware.gradio_routes`): this is the receiver, not a second one.

Module: src/api/routes/uploads.py
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from src.api.operator_access import OPERATOR_ONLY
from src.api.services import uploads

router = APIRouter()


@router.post("/uploads/{kind}", dependencies=OPERATOR_ONLY, status_code=201)
async def upload(kind: str, request: Request,
                 name: Optional[str] = Query(None, description="the file's original name")
                 ) -> JSONResponse:
    """Receive one file of `kind` (one of `uploads.UPLOAD_KINDS`) and stage it
    under a new id (module docstring)."""
    try:
        staged = await uploads.receive_upload(request, kind, name)
    except uploads.UploadRefused as exc:
        # The service's one error shape (`src.api.main.http_exception_handler`, which D8's
        # refusal of this route answers in), and the connection closed.
        return JSONResponse({"error": exc.words, "status_code": exc.status,
                             "path": request.url.path}, status_code=exc.status,
                            headers={"connection": "close"})
    return JSONResponse({"upload_id": staged.upload_id, "kind": staged.kind,
                         "name": staged.name, "size_bytes": staged.size_bytes,
                         "sha256": staged.sha256}, status_code=201)

