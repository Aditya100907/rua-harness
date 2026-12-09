"""B-spline actions for the LIBERO primitive policy (Adi, Dec 5 pilot): glue only.

The fitting and decoding come unchanged from Xiatao's spline repository (K=8 control tokens, clamped cubic), which is
private: it is imported by path from its own clone (SPLINE_REPO, default ~/apollo-lab/spline-action-language-alignment
on the Mac, $PROJ/spline-action-language-alignment on Bouchet) and nothing from it is copied here.

His functions take actions in RoboCasa's 12-number layout. LIBERO's 7-number action (dx, dy, dz, drx, dry, drz,
gripper) maps into that layout with the base and control-mode channels fixed, and back out after decoding.

Training target for a frame t inside a primitive segment: the spline of the remaining segment, actions t .. end-1
(at most MAX_T steps), as K x 13 tokens, standardized per column with stats saved next to the checkpoint.
At run time: predict tokens, decode the remaining segment, execute the first steps, replan (receding horizon).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

N_CTRL = 8
TOKEN_DIM = 13
MAX_T = 120
STATS_FILE = "spline_stats.json"


def _repo() -> Path:
    env = os.environ.get("SPLINE_REPO")
    if env:
        return Path(env)
    proj = Path("/nfs/roberts/project/pi_dr877/ak3288/spline-action-language-alignment")
    return proj if proj.exists() else Path.home() / "apollo-lab" / "spline-action-language-alignment"


def spline_api():
    """(SplineConfig, fit_segment_spline, decode_segment_spline) from the clone, imported by path."""
    r = str(_repo())
    if r not in sys.path:
        sys.path.insert(0, r)
    from spline_ala.data.spline import SplineConfig, decode_segment_spline, fit_segment_spline
    return SplineConfig, fit_segment_spline, decode_segment_spline


def to12(a7: np.ndarray) -> np.ndarray:
    """LIBERO (T, 7) -> RoboCasa layout (T, 12): base 0:4 = 0, control mode 4 = -1 (arm), ee pos 5:8, ee rot 8:11,
    gripper 11."""
    a7 = np.asarray(a7, np.float64)
    out = np.zeros((len(a7), 12))
    out[:, 4] = -1.0
    out[:, 5:8] = a7[:, 0:3]
    out[:, 8:11] = a7[:, 3:6]
    out[:, 11] = a7[:, 6]
    return out


def from12(a12: np.ndarray) -> np.ndarray:
    a12 = np.asarray(a12, np.float64)
    return np.concatenate([a12[:, 5:8], a12[:, 8:11], a12[:, 11:12]], 1)


def cfg():
    SplineConfig, _, _ = spline_api()
    return SplineConfig(n_ctrl=N_CTRL)


def fit(actions7: np.ndarray) -> np.ndarray:
    """Remaining-segment actions (T, 7) -> tokens (K, 13); T is capped at MAX_T."""
    _, fit_fn, _ = spline_api()
    return fit_fn(to12(np.asarray(actions7)[:MAX_T]), cfg())


def decode(tokens: np.ndarray) -> np.ndarray:
    """Tokens (K, 13) -> actions (h, 7), h = the predicted remaining length (his decoder, defaults)."""
    _, _, dec = spline_api()
    a12, _ = dec(np.asarray(tokens, np.float64), cfg())
    return from12(a12)


class TokenStats:
    """Per-column standardization of the tokens (the policy's regression target)."""

    def __init__(self, mean, std):
        self.mean = np.asarray(mean, np.float64).reshape(1, TOKEN_DIM)
        self.std = np.maximum(np.asarray(std, np.float64).reshape(1, TOKEN_DIM), 1e-3)

    @classmethod
    def from_tokens(cls, toks: np.ndarray) -> "TokenStats":
        t = np.asarray(toks, np.float64).reshape(-1, TOKEN_DIM)
        return cls(t.mean(0), t.std(0))

    def normalize(self, tok):
        return ((np.asarray(tok, np.float64) - self.mean) / self.std).astype(np.float32)

    def unnormalize(self, z):
        return np.asarray(z, np.float64) * self.std + self.mean

    def save(self, d) -> None:
        Path(d).mkdir(parents=True, exist_ok=True)
        (Path(d) / STATS_FILE).write_text(json.dumps({"mean": self.mean.ravel().tolist(),
                                                      "std": self.std.ravel().tolist(), "n_ctrl": N_CTRL,
                                                      "max_t": MAX_T}))

    @classmethod
    def load(cls, d) -> "TokenStats":
        j = json.loads((Path(d) / STATS_FILE).read_text())
        return cls(j["mean"], j["std"])
