"""Tamper-evident hash-chain log (Section 5.3). Standard library only."""
import hashlib, json
from datetime import datetime, timezone

GENESIS = "0" * 64
SECRET_KEYS = {"api_key", "password", "token", "secret"}


def _digest(body):
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode()).hexdigest()


def redact(value):
    if isinstance(value, dict):
        return {k: "[REDACTED]" if k.lower() in SECRET_KEYS else redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def append(chain, event, task_id, payload):
    body = {"index": len(chain), "prev_hash": chain[-1]["hash"] if chain else GENESIS,
            "timestamp": datetime.now(timezone.utc).isoformat(), "event": event,
            "task_id": task_id, "payload": redact(payload)}
    chain.append({**body, "hash": _digest(body)})
    return chain[-1]


def verify(chain, head=None):
    """Check links and hashes. Pass an externally stored head to detect truncation."""
    prev = GENESIS
    for i, rec in enumerate(chain):
        body = {k: v for k, v in rec.items() if k != "hash"}
        if rec["index"] != i or rec["prev_hash"] != prev or rec["hash"] != _digest(body):
            return False
        prev = rec["hash"]
    return head is None or prev == head


if __name__ == "__main__":
    log = []
    append(log, "route_advice", "t1", {"gear": "low", "api_key": "x"})
    append(log, "outcome", "t1", {"passed": True})
    assert verify(log, log[-1]["hash"])
    log[0]["payload"]["gear"] = "max"
    assert not verify(log)
    print("hash chain OK; tampering detected")
