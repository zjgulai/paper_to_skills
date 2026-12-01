#!/usr/bin/env python3
"""Compare inherited versus fixed auth-subrequest request bindings."""

from __future__ import annotations

import json

from public_canary_matrix import json_body, make_cookie, request


def main() -> int:
    cookie = make_cookie()
    inherited = request("127.0.0.1", "/api/capabilities", cookie=cookie, https=False, port=28083)
    fixed = request("127.0.0.1", "/api/capabilities", cookie=cookie, https=False, port=28084)
    result = {
        "inherited_binding_status": inherited[0],
        "inherited_binding_role": json_body(inherited).get("current_role"),
        "fixed_binding_status": fixed[0],
        "fixed_binding_role": json_body(fixed).get("current_role"),
        "cookie_or_assertion_recorded": False,
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    assert cookie not in serialized
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
