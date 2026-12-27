"""Fail-closed SPDX license gate for MCPShield-Bench."""

ALLOWED = {"apache-2.0", "mit", "cc-by-4.0", "cc0-1.0"}
BLOCKED = {"cc-by-nc-4.0", "cc-by-nc-3.0", "cc-by-sa-4.0", "cc-by-sa-3.0",
           "agpl-3.0", "gpl-3.0", "unknown", "openmdw-1.1"}


def is_allowed(spdx: str) -> bool:
    if not spdx:
        return False
    s = spdx.lower().strip()
    if s in ALLOWED:
        return True
    return False


def gate(rows):
    out = []
    for r in rows:
        lic = r.get("license", "")
        if is_allowed(lic):
            out.append(r)
    return out
