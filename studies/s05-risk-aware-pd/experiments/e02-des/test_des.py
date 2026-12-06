"""Checks for the e02 DES: determinism, no future information, sanity of regimes."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import des  # noqa: E402

CAUSAL = [p for p in des.POLICIES if p != "oracle"]


def run(w, p):
    return des.simulate(w, p, "T1", mc_seed=7)


@pytest.mark.parametrize("policy", des.POLICIES)
def test_deterministic(policy):
    w = des.make_workload(3, 400, 0.9, "N2")
    assert run(w, policy)["paths"] == run(w, policy)["paths"]


@pytest.mark.parametrize("policy", CAUSAL)
@pytest.mark.parametrize("regime", ["N2", "N3"])
def test_future_requests_do_not_change_earlier_decisions(policy, regime):
    w = des.make_workload(5, 400, 0.9, regime)
    k = 250
    w2 = des.make_workload(5, 400, 0.9, regime)
    rng = np.random.default_rng(99)
    w2.tokens[k:] = rng.integers(256, 4096, 400 - k)
    w2.out[k:] = rng.integers(64, 257, 400 - k)
    w2.arr[k:] = w2.arr[k - 1] + np.cumsum(rng.exponential(20, 400 - k))
    for lk in w2.u:
        w2.u[lk][k:] = rng.random(400 - k)
    assert run(w, policy)["paths"][:k] == run(w2, policy)["paths"][:k]


@pytest.mark.parametrize("policy", CAUSAL)
def test_unfinished_transfer_outcome_is_not_visible(policy):
    """Changing the random draw of request j must not change any decision made before j's transfer ends."""
    w = des.make_workload(8, 400, 0.9, "N2")
    base = run(w, policy)
    j = next((i for i, p in enumerate(base["paths"]) if p != "colocated" and i > 50), None)
    if j is None:
        pytest.skip("policy never transfers")
    w2 = des.make_workload(8, 400, 0.9, "N2")
    for lk in w2.u:
        w2.u[lk][j] = 0.001 if w.u[lk][j] > 0.5 else 0.999      # flips fast/slow on the tail link
    pert = run(w2, policy)
    assert base["paths"][: j + 1] == pert["paths"][: j + 1]
    lk = base["paths"][j]
    idx = sum(1 for p in base["paths"][:j] if p == lk)            # j's position among that link's transfers
    seen_at = min(base["xfer_ends"][lk][idx], pert["xfer_ends"][lk][idx])
    upto = int(np.searchsorted(w.arr, seen_at, side="left"))      # requests arriving before the earlier end
    assert base["paths"][:upto] == pert["paths"][:upto]


def test_stable_regime_policies_agree_on_links():
    """In N0 both links are identical and stable: mean, quantile and risk policies should score alike."""
    w = des.make_workload(2, 1500, 0.6, "N0")
    a = {p: run(w, p)["attainment"] for p in ("B3", "B4", "RAPD")}
    assert max(a.values()) - min(a.values()) < 0.03


def test_same_mean_in_n2():
    u = np.random.default_rng(0).random(200_000)
    net = {"regime": "N2"}
    remote = np.mean([des.unit_time("remote", 0.0, x, net) for x in u[:50_000]])
    local = np.mean([des.unit_time("local", 0.0, x, net) for x in u[:50_000]])
    assert abs(remote - local) / local < 0.03
