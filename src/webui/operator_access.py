"""
D8 in the dashboard: the one helper every operator handler calls first.
=======================================================================
`operator_access` applies D8's one check (`src/utils/operator_access.py`) to the
request that triggered a Gradio event: ``request.request``, the
``fastapi.Request`` of the HTTP call that started it (the ``queue/join`` POST,
or ``call/<api>`` / ``run/<api>`` for a direct call, under the queue and with
``queue=False`` alike). A direct call through Gradio's HTTP API therefore meets
the same check as a click.

**Where the check is: in each state-changing handler, before it does anything**
(D8). A greyed-out button is not a control. The handler then calls the shared
service in process, never the API through a loopback self-call, which the API
would judge as local whoever clicked.

A handler receives the request only through a positional parameter annotated
``gr.Request``; one written as ``*args`` takes it as its first parameter.
Without a request (a call outside Gradio, or one whose request was dropped when
it was pickled), the answer is a refusal: D8 fails closed.

Module: src/webui/operator_access.py
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from src.utils.operator_access import OperatorAccess, check_operator_access

if TYPE_CHECKING:
    import gradio as gr


def operator_access(request: Optional["gr.Request"]) -> OperatorAccess:
    """D8's decision for the request that triggered this event.

    Reads ``request.request.scope``; a missing request, or one without a
    scope, is passed on as no scope, which the check refuses.
    """
    inner: Any = getattr(request, "request", None) if request is not None else None
    return check_operator_access(getattr(inner, "scope", None))


def refusal_notice(access: OperatorAccess) -> Optional[Dict[str, Any]]:
    """**D8's refusal as the shared notice draws it** (`renderers.notice_block`; the
    WebUI skill's §2 message shape, LR2b): its parts (`OperatorAccess.refusal_parts`:
    "Refused: <what is so> Nothing was done.", then what the reader can do, its codes
    under "Details ›"), the mark of a refusal (``error``: ✕, red) and the live role
    of the reader's own act refused (``alert``, WCAG 4.1.3); None when allowed. The
    one form every handler that draws a refusal in the page uses (Training,
    Fine-tune, Diagnosis), never a sentence of its own."""
    parts = access.refusal_parts
    if parts is None:
        return None
    return {**parts._asdict(), "details": tuple(parts.details), "ref": tuple(parts.ref),
            "kind": "error", "live": "alert"}


def refusal_html(access: OperatorAccess) -> str:
    """D8's refusal drawn by the shared notice (`refusal_notice`), "" when allowed."""
    from src.webui.components import renderers

    return renderers.notice_block(refusal_notice(access), go=False)


__all__ = ["operator_access", "refusal_html", "refusal_notice"]
