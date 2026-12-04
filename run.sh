#!/bin/bash
# Launch the Aii local search service.
#
# Bound to loopback only. The service has no authentication and no rate limit
# of its own beyond the per-minute counter, so it must not be reachable from
# off-box — Aii reaches it over 127.0.0.1 and nothing else should.
#
# The interpreter is absolute on purpose. A bare `python3` resolves to the
# active venv in an interactive shell but to /usr/bin/python3 under supervisor,
# which has no fastapi — so the service died instantly with exit status 1 and
# supervisor logged "Exited too quickly" with an empty log. Same script, same
# box, different PATH.
cd "$(dirname "$0")"
exec /venv/main/bin/python3 -m uvicorn server:app --host 127.0.0.1 --port 9001 --log-level warning
