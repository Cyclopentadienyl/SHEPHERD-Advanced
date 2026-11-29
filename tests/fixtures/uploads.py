"""
Sending a file to the browser receiver, in process
==================================================
`send` drives the real receiver (`src.api.services.uploads.receive_upload`)
with a real Starlette request whose body arrives as the test gives it: in
chunks, short of its declared length, past it, or ended by the browser leaving
(``http.disconnect``). It is what the page's request does, without a server, so
a test of what uses a sent file (Datasets › Sources' Get, Evaluation data's
import) starts from a file the real receiver staged, under its real id.

The route itself (D8 before the body, every check before the first
``receive()``) is driven through the real application in
`tests/unit/test_uploads_route.py`.

Module: tests/fixtures/uploads.py
"""
from __future__ import annotations

import asyncio
from typing import Iterable, List, Optional, Sequence

from starlette.requests import Request

from src.api.services import uploads


def request_for(kind: str, chunks: Sequence[bytes], *, length: Optional[int] = None,
                disconnect: bool = False, received: Optional[List[int]] = None,
                more_body_at_end: bool = False) -> Request:
    """A request for ``POST /api/v1/uploads/<kind>`` whose body is `chunks`,
    declaring `length` (their total by default; None for no length when
    `length` is negative). `disconnect`: the browser leaves after the last
    chunk. `received`, when given, counts the body messages read. With
    `more_body_at_end`, the last chunk still says more follows, and then
    nothing arrives (a stalled sender)."""
    total = sum(len(c) for c in chunks)
    declared = total if length is None else length
    headers = [] if declared < 0 else [(b"content-length", str(declared).encode())]
    messages = [{"type": "http.request", "body": chunk,
                 "more_body": more_body_at_end or i < len(chunks) - 1}
                for i, chunk in enumerate(chunks)]
    if disconnect:
        for message in messages:
            message["more_body"] = True
        messages.append({"type": "http.disconnect"})

    async def receive():
        if received is not None:
            received.append(1)
        if messages:
            return messages.pop(0)
        await asyncio.sleep(3600)  # a sender that stalls
        return {"type": "http.disconnect"}

    scope = {"type": "http", "method": "POST", "path": f"/api/v1/uploads/{kind}",
             "headers": headers, "query_string": b"", "server": ("127.0.0.1", 8000),
             "client": ("127.0.0.1", 50000), "scheme": "http", "root_path": ""}
    return Request(scope, receive)


def send(kind: str, name: str, data: bytes, *, chunk_size: int = 64 * 1024) -> uploads.StagedUpload:
    """`data` sent as a file named `name` of `kind`, through the real receiver,
    in chunks of `chunk_size`: the staged upload, or `uploads.UploadRefused`."""
    chunks: Iterable[bytes] = [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]
    return asyncio.run(uploads.receive_upload(request_for(kind, list(chunks) or [b""]), kind,
                                              name))
