"""Cluster-wide limit on concurrent clients of a shared LLM endpoint (Yale's ycrc-llm), by lock directories.

Every slot is a directory <root>/slot<i>, i < n. A client takes a slot by creating it with os.mkdir, which is
atomic on NFS, and writes an `owner` file (host, pid, Slurm job, time) inside it. It gives the slot back by
removing the directory. A slot whose owner file has not been touched for `stale_s` seconds (a killed job that
never released) is broken: renamed away (atomic, so only one breaker wins), then removed.

    LLM_SLOTS_DIR=$ROOT/runs/ycrc_slots LLM_SLOTS=4      # read by open_model.Chat: one slot per HTTP request

open_model.Chat holds a slot only while one request is in flight, so many simulator processes can run while at
most n requests reach the endpoint. A request is bounded by its timeout (600 s), below the 900 s stale limit.
Shell jobs that cannot wrap each request (HexaShell) hold one slot for the whole job: policy/slurm/llm_slots.sh.
See docs/vlm_commander.md, "Sharing Yale's endpoint".
"""
from __future__ import annotations

import atexit
import os
import random
import shutil
import socket
import sys
import time
import uuid
from pathlib import Path


class Slots:
    def __init__(self, root: str | Path, n: int = 4, stale_s: float = 900.0, poll_s: float = 2.0):
        self.root, self.n, self.stale_s, self.poll_s = Path(root), int(n), stale_s, poll_s
        self.root.mkdir(parents=True, exist_ok=True)
        self.held: Path | None = None
        self.token = ""
        atexit.register(self.release)

    def _owner(self, slot: Path):
        self.token = uuid.uuid4().hex
        (slot / "owner").write_text(f"{self.token} host={socket.gethostname()} pid={os.getpid()} "
                                    f"job={os.environ.get('SLURM_JOB_ID', '')} t={time.strftime('%F %T')}\n")

    def _stale(self, slot: Path) -> bool:
        try:
            p = slot / "owner"
            t = p.stat().st_mtime if p.exists() else slot.stat().st_mtime
        except FileNotFoundError:
            return False
        return time.time() - t > self.stale_s

    def _break(self, slot: Path):
        dead = slot.with_name(f"{slot.name}.stale.{uuid.uuid4().hex[:8]}")
        try:
            os.rename(slot, dead)
        except OSError:
            return
        print(f"[llm_slots] broke stale {slot.name}: {(dead / 'owner').read_text().strip() if (dead / 'owner').exists() else ''}",
              file=sys.stderr, flush=True)
        shutil.rmtree(dead, ignore_errors=True)

    def try_acquire(self) -> bool:
        for i in random.sample(range(self.n), self.n):
            slot = self.root / f"slot{i}"
            try:
                os.mkdir(slot)
            except FileExistsError:
                if self._stale(slot):
                    self._break(slot)
                continue
            self.held = slot
            self._owner(slot)
            return True
        return False

    def acquire(self) -> float:
        """Block until a slot is free; return the seconds waited."""
        assert self.held is None, "slot already held"
        t0 = time.time()
        while not self.try_acquire():
            time.sleep(self.poll_s * (0.5 + random.random()))
        return time.time() - t0

    def release(self):
        slot, self.held = self.held, None
        if slot is None:
            return
        try:   # only remove the slot if it is still ours (it may have been broken as stale)
            if (slot / "owner").read_text().split()[0] == self.token:
                shutil.rmtree(slot, ignore_errors=True)
        except (FileNotFoundError, IndexError):
            pass

    def __enter__(self):
        self.waited = self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def from_env() -> Slots | None:
    """Slots from LLM_SLOTS_DIR / LLM_SLOTS (default 4), or None when LLM_SLOTS_DIR is unset."""
    root = os.environ.get("LLM_SLOTS_DIR", "")
    if not root:
        return None
    return Slots(root, int(os.environ.get("LLM_SLOTS", "4") or 4))
