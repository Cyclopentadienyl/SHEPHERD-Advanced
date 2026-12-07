"""
The service with the stood-in runtime footer (LR1e)
===================================================
``python -m tests.fixtures.stood_in_service <issues> src.api.main:app --host … --port …``: the
service as ``python -m uvicorn`` starts it (`served_page.served_service`), its dashboard's runtime
footer drawn from the shared stand-in's report of `issues` issues (`conditions.footer_report`,
the PLAN's §5.1) instead of this host's probe, so the room the footer leaves is the walk's on
every host. The footer is drawn once, when the dashboard is built at the service's import
(`app.mount_dashboard`), so the probe is stood in before `src.api.main` is imported; nothing
else of the service changes.

Module: tests/fixtures/stood_in_service.py
"""
from __future__ import annotations

import sys


def main() -> None:
    issues = int(sys.argv.pop(1))
    import src.webui.app as webui_app
    from tests.fixtures.conditions import FOOTER_VERSIONS, footer_report

    webui_app.probe_runtime = lambda: footer_report(issues)
    webui_app.format_runtime_line = lambda report=None: FOOTER_VERSIONS
    import uvicorn

    uvicorn.main()


if __name__ == "__main__":
    main()
