"""Step 8: Two months of plant operation with four cranes on the real Nov-Dec load record.

Each crane gets one transfer request per 15 minutes (config: 96 a day) at a random moment. Compares
departing at once, holding above a base-load threshold (from step 7), and moving one crane at a time.

Usage: python -X utf8 08_simulate_fleet.py --ckpt <a_best.pt> [<b_best.pt> ...] [--out fleet.json]
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from config import CRANES_IN_PLANT, DATA_PROC_DIR, MAX_STEPS, OUTPUTS_DIR, PLANT_PEAK_CAP_KW, SIM_DT, TRANSFERS_PER_CRANE_DAY
from controllers import SafeLPathPIDController
from steel_crane_env import EnvConfig, SteelCraneIsaacEnv

load_policy = importlib.import_module("03_evaluate_and_roi").load_policy
PROFILES = DATA_PROC_DIR / "factory_profiles.npz"
SLOT_S, RUN_S, HANDLING_S = 900.0, MAX_STEPS * SIM_DT, 8.0  # every transfer is booked for the full 34 s
HOLD_KW = {"lqr": 280.0, "ai": 440.0}  # chosen on October in step 7
MASS_LO, MASS_SPAN = (6000.0, 11000.0, 16000.0), (6000.0, 7000.0, 6000.0)  # as in SteelCraneIsaacEnv.reset
CAP = PLANT_PEAK_CAP_KW + 1.0  # same 1 kW tolerance as the environment


def schedule(req: np.ndarray, crane: np.ndarray, base: np.ndarray, hold_kw: float, one_at_a_time: bool) -> np.ndarray:
    """Start time of each request (sorted by time), first come first served."""
    free, lock, start = np.zeros(CRANES_IN_PLANT), 0.0, np.empty_like(req)
    for i, (r, c) in enumerate(zip(req, crane)):
        s = max(r, free[c], lock if one_at_a_time else 0.0)
        slot = int(s // SLOT_S)
        while slot < len(base) and base[slot] >= hold_kw:
            slot += 1
            s = slot * SLOT_S
        start[i], free[c] = s, s + RUN_S + HANDLING_S
        lock = s + RUN_S
    return start


@torch.inference_mode()
def simulate(policy, start: np.ndarray, req: np.ndarray, data, dev: str) -> dict:
    n, base_np = len(start), data["test_base_power_kw"]
    keep = start + RUN_S <= len(base_np) * SLOT_S
    env = SteelCraneIsaacEnv(PROFILES, EnvConfig(num_envs=n, device=dev, split="test", seed=2026))
    env.reset()
    base, tou = env.prof_base_kw, env.prof_tou
    k0 = torch.as_tensor(np.round(start / SIM_DT), device=dev, dtype=torch.long)
    per_slot, last = round(SLOT_S / SIM_DT), len(base) - 1
    slot_at = lambda t: ((k0 + t) // per_slot).clamp(max=last)
    req_slot = torch.as_tensor(req // SLOT_S, device=dev, dtype=torch.long)
    # Keep each transfer's random draw, but take the coil class from the record at the request.
    lo, span = torch.tensor(MASS_LO, device=dev), torch.tensor(MASS_SPAN, device=dev)
    u = (env.coil_mass - lo[env.load_id]) / span[env.load_id]
    env.load_id.copy_(env.prof_load_id[req_slot])
    env.coil_mass.copy_(lo[env.load_id] + span[env.load_id] * u)

    plc, kw = SafeLPathPIDController(), torch.empty((env.max_steps, n), device=dev)
    for t in range(env.max_steps):
        env.base_kw.copy_(base[slot_at(t)])
        env.tou_krw.copy_(tou[slot_at(t)])
        obs = env.get_obs()
        act = plc.act(env)
        if policy is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                act = policy.act_deterministic(obs, act).float()
        env.step(act, auto_reset=False)
        kw[t] = env.crane_kw

    keep_t = torch.as_tensor(keep, device=dev)
    grid = k0[keep_t] + torch.arange(env.max_steps, device=dev).unsqueeze(1)  # [step, transfer]
    size = len(base) * per_slot
    cranes = torch.zeros(size, device=dev).index_add_(0, grid.flatten(), kw[:, keep_t].flatten())
    active = torch.zeros(size, device=dev).index_add_(0, grid.flatten(), torch.ones(grid.numel(), device=dev))
    total = cranes + base.repeat_interleave(per_slot)
    ok = env.ep_success[keep_t]
    good = ok & (total[grid] <= CAP).all(0)
    alone = ok & (base[slot_at(0)][keep_t] + kw[:, keep_t].amax(0) <= CAP)
    high = base[req_slot][keep_t] >= 320.0
    demand15 = base + cranes.view(-1, per_slot).mean(1)
    delay = (start - req)[keep] / 60.0
    pc = lambda m: round(m.float().mean().item() * 100.0, 2)
    return {
        "requests": n,
        "finished": int(keep.sum()),
        "share_pct": pc(good),
        "high_requests": int(high.sum()),
        "high_share_pct": pc(good[high]),
        "share_if_alone_pct": pc(alone),
        "timeouts_or_collisions": int((~ok).sum()),
        "over_cap_s": round((((total > CAP) & (active > 0)).sum() * SIM_DT).item(), 1),
        "over_cap_days": int(((total > CAP) & (active > 0)).view(-1, per_slot * 96).any(1).sum()),
        "max_total_kw": round(total[active > 0].max().item(), 1),
        "max_cranes_moving": int(active.max()),
        "delay_mean_min": round(float(delay.mean()), 2),
        "delay_p99_min": round(float(np.percentile(delay, 99)), 1),
        "delay_max_min": round(float(delay.max()), 1),
        "delayed_over_15min_pct": round(float((delay > 15).mean() * 100), 2),
        "max_15min_demand_kw": round(demand15.max().item(), 1),
        "max_15min_demand_without_cranes_kw": round(base.max().item(), 1),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "fleet.json")
    a = p.parse_args()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    # Self-check: slot 0 is held, so both requests leave at 900 s, the second one after the first has landed.
    chk = [schedule(np.array([1.0, 2.0]), np.array([0, 1]), np.array([500.0, 100.0]), 440.0, m).tolist() for m in (False, True)]
    assert chk == [[900.0, 900.0], [900.0, 900.0 + RUN_S]]

    data = np.load(PROFILES)
    base = data["test_base_power_kw"]
    assert TRANSFERS_PER_CRANE_DAY * SLOT_S == 86400 and len(base) % 96 == 0
    req = np.sort(np.random.default_rng(2026).random((CRANES_IN_PLANT, len(base))) * SLOT_S + np.arange(len(base)) * SLOT_S, axis=1)
    crane = np.repeat(np.arange(CRANES_IN_PLANT), len(base))
    order = np.argsort(req.ravel())
    req, crane = req.ravel()[order], crane[order]

    policies = {c.stem: load_policy(c, torch.device(dev))[0] for c in a.ckpt}
    out = {}
    for hold in (False, True):
        for single in (False, True):
            for who, models in (("lqr", {"lqr": None}), ("ai", policies)):
                start = schedule(req, crane, base, HOLD_KW[who] if hold else float("inf"), single)
                runs = {m: simulate(q, start, req, data, dev) for m, q in models.items()}
                mean = {k: round(float(np.mean([r[k] for r in runs.values()])), 2) for k in next(iter(runs.values()))}
                key = f"{who}{'+hold' if hold else ''}{'+one_at_a_time' if single else ''}"
                out[key] = {"mean": mean, "runs": runs}
                print(key, mean, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
