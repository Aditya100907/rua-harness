"""Chat backoff on HTTP 429 / 5xx, invalid_llm on a lasting failure, and the lock-directory slot semaphore."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from policy.commander import open_model
from policy.commander.llm_slots import Slots
from policy.commander.open_model import Chat, LLMUnavailable, is_invalid_llm

OK = {"choices": [{"message": {"content": '{"action": "done"}'}, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 10, "completion_tokens": 3}}


def serve(codes):
    """Fake endpoint: answers the given HTTP codes in order (then 200 forever)."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            code = codes[len(seen)] if len(seen) < len(codes) else 200
            seen.append(code)
            body = json.dumps(OK if code == 200 else {"error": "busy"}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def chat(srv, tmp_path, **kw):
    return Chat(url=f"http://127.0.0.1:{srv.server_port}", model="m", max_tokens=10, timeout=10,
                log_path=tmp_path / "calls.jsonl", json_schema=None, backoff_start=0.01, backoff_cap=0.05,
                **kw)


def test_429_then_200(tmp_path, capsys):
    srv, seen = serve([429, 503])
    c = chat(srv, tmp_path, slots=None)
    assert c([{"role": "user", "content": "hi"}]) == '{"action": "done"}'
    assert seen == [429, 503, 200] and c.n_retry == 2 and c.n == 1 and c.wait_seconds > 0
    assert "retry 1" in capsys.readouterr().err
    srv.shutdown()


def test_lasting_429_is_invalid_not_failure(tmp_path):
    srv, seen = serve([429] * 100)
    c = chat(srv, tmp_path, slots=None, retry_budget_s=0.2)
    with pytest.raises(LLMUnavailable):
        c([{"role": "user", "content": "hi"}])
    assert len(seen) >= 2
    assert is_invalid_llm("invalid_llm: HTTP 429 after 4 retries") and is_invalid_llm("llm_error: HTTPError")
    assert not is_invalid_llm("done") and not is_invalid_llm("out_of_time")
    srv.shutdown()


def test_400_raises_at_once(tmp_path):
    srv, seen = serve([400])
    c = chat(srv, tmp_path, slots=None)
    with pytest.raises(Exception) as e:
        c([{"role": "user", "content": "hi"}])
    assert not isinstance(e.value, LLMUnavailable) and seen == [400]
    srv.shutdown()


def test_slots_cap_and_stale(tmp_path):
    a, b, c = (Slots(tmp_path / "s", n=2, poll_s=0.01) for _ in range(3))
    assert a.try_acquire() and b.try_acquire() and not c.try_acquire()
    a.release()
    assert c.try_acquire()
    c.release()
    b.release()
    assert not list((tmp_path / "s").iterdir())
    # a holder that died without releasing: broken after stale_s
    d = Slots(tmp_path / "t", n=1, stale_s=0.0, poll_s=0.01)
    assert d.try_acquire()
    d.held = None          # forget it, as a killed process would
    e = Slots(tmp_path / "t", n=1, stale_s=0.0, poll_s=0.01)
    assert e.acquire() < 5 and e.held is not None
    e.release()


def test_chat_uses_slots(tmp_path):
    srv, _ = serve([])
    s = Slots(tmp_path / "s", n=1, poll_s=0.01)
    c = chat(srv, tmp_path, slots=s)
    c([{"role": "user", "content": "hi"}])
    assert s.held is None and not list((tmp_path / "s").iterdir())
    srv.shutdown()


def test_robust_resume_reruns_invalid(tmp_path):
    import csv
    from policy.commander import robust_agent
    p = tmp_path / "shard.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "episode", "agent_status"])
        w.writeheader()
        w.writerow(dict(task="OpenDrawer", episode=0, agent_status="done"))
        w.writerow(dict(task="OpenDrawer", episode=1, agent_status="llm_error: HTTPError: HTTP Error 429"))
    rows = list(csv.DictReader(open(p)))
    keys = {(r["task"], int(r["episode"])) for r in rows if not is_invalid_llm(r["agent_status"])}
    assert keys == {("OpenDrawer", 0)}
    assert "llm_retries" in robust_agent.COLS and open_model.COLS[-1] == "llm_wait_seconds"
