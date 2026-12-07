"""
The base every strict API answer shape is built on, for routes and services alike.
==================================================================================
An answer's shape is its contract: a model built on `StrictModel` refuses a key
it does not declare, and a digest field takes `SHA256_PATTERN`. Defined here,
in the service layer, so that a service that builds or reads such a shape (the
one reader of recorded results, `record_views`, and through it the results
service and its export) never imports a route (ARCHITECTURE §12). The routes
that answer with these shapes (`src/api/routes/diagnose.py`,
`src/api/routes/evaluations.py`) import them from here. Moved here from the
Diagnosis route in research comparison Stage 8; unchanged. So are the words an
answer gives for an unexpected failure (`UNEXPECTED_IN_LOG`), shared by the
routes and services whose answers reach a page.

Module: src/api/services/response_models.py
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict

#: A SHA-256 as an answer gives it: 64 lowercase hexadecimal digits.
SHA256_PATTERN = r"^[0-9a-f]{64}$"

#: **An unexpected failure as an answer says it** (the WebUI skill's §9b; the owner's
#: supplement of 2026-12-07, section 3): what is known and where the error is, never the
#: exception's text, which may name a server path, a device, the service's address or
#: markup. The exception goes to the service log with its traceback (`logger.exception`).
#: An expected refusal keeps its own words.
UNEXPECTED_IN_LOG = "an unexpected error, written to the service log"


class StrictModel(BaseModel):
    """An unknown key is refused: the shape is the contract."""

    model_config = ConfigDict(extra="forbid")


__all__ = ["SHA256_PATTERN", "StrictModel", "UNEXPECTED_IN_LOG"]
