"""Step 9: Anti-collision interlock around the trained policy.

Diagnosis: the motion formula looks for obstacles at a few points on the straight line to the goal, so
when that line only grazes a corner of the furnace or the mill it stops lifting too early. If the coil
would come within `margin` metres of an obstacle within `look` seconds at its present velocity, the
interlock brakes the bridge and trolley and lifts as fast as the power left under the cap allows.
The setting is chosen on October (val) only: the fewest collisions among those that lose at most
0.1 points of on-time, within-cap transfers. Nov-Dec (test) is then reported.

Usage: python -X utf8 09_evaluate_interlock.py --ckpt <a_best.pt> [<b_best.pt> ...] [--out interlock.json]
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch

from config import AUX_POWER_KW, DATA_PROC_DIR, GRAVITY, MAX_AL, MAX_AX, MAX_AY, MAX_VL, MOTOR_EFF, OUTPUTS_DIR
from steel_crane_env import EnvConfig, SteelCraneIsaacEnv

load_policy = importlib.import_module("03_evaluate_and_roi").load_policy
departure_index = importlib.import_module("07_evaluate_wait_rule").departure_index
SETTINGS = [None, *((m, s) for s in (1.0, 2.0) for m in (0.2, 0.3, 0.5))]  # (margin m, look s); None: no interlock
MAX_LOSS_PCT = 0.1
LIFT_TO_Z = 9.0  # m; a coil above this clears the tallest obstacle (7.4 m + 1.05 m coil radius)
SPARE_KW = 20.0  # kept free below the cap while the interlock lifts
HOLD_KW = 440.0  # chosen on October in step 7


def interlock(env: SteelCraneIsaacEnv, act: torch.Tensor, margin: float, look: float) -> tuple[torch.Tensor, torch.Tensor]:
    px, py, pz = env._payload_pos(env.x, env.y, env.L, env.tx, env.ty)
    vx, vy = env.vx + env.L * env.wx, env.vy + env.L * env.wy  # coil velocity including sway
    clear = torch.stack([env._obstacle_clearance(px + vx * s, py + vy * s, pz - env.vL * s)[0] for s in [0.25 * i for i in range(round(look * 4) + 1)]]).amin(0)
    stop = clear < margin
    # Same braking law as the lifting phase of the LQR controller.
    bx = ((-1.8414 * env.vx + 5.5527 * env.tx + 1.9220 * env.wx) / MAX_AX).clamp(-1.0, 1.0)
    by = ((-1.8414 * env.vy + 5.5527 * env.ty + 1.9220 * env.wy) / MAX_AY).clamp(-1.0, 1.0)
    kw_per_mps = env.coil_mass * GRAVITY / MOTOR_EFF / 1000.0
    v_up = ((env.peak_cap_kw - env.base_kw - AUX_POWER_KW - SPARE_KW) / kw_per_mps).clamp(0.0, MAX_VL)
    up = ((-v_up - env.vL) * 2.8 / MAX_AL).clamp(-1.0, 1.0)
    lift = stop & (pz < LIFT_TO_Z)
    return torch.stack([torch.where(stop, bx, act[:, 0]), torch.where(stop, by, act[:, 1]), torch.where(lift, torch.minimum(up, act[:, 2]), act[:, 2])], 1), stop


@torch.inference_mode()
def run(policy, split: str, episodes: int, seed: int, setting: tuple[float, float] | None, hold: bool, dev: str) -> dict:
    env = SteelCraneIsaacEnv(DATA_PROC_DIR / "factory_profiles.npz", EnvConfig(num_envs=episodes, device=dev, split=split, seed=seed))
    env.rng.manual_seed(seed)
    env.reset()
    high = env.base_kw >= 320.0  # at the time of the request
    if hold:  # same episodes, but the load and tariff come from the record at the departure
        env.rng.manual_seed(seed)
        req = torch.randint(0, env.num_profiles, (episodes,), device=dev, generator=env.rng)  # reset() draws this first
        assert torch.equal(env.base_kw, env.prof_base_kw[req])
        dep = departure_index(env.prof_base_kw, HOLD_KW)[req]
        env.base_kw.copy_(env.prof_base_kw[dep])
        env.tou_krw.copy_(env.prof_tou[dep])
        env.ep_peak_total_kw.copy_(env.base_kw + AUX_POWER_KW)
    braked = torch.zeros(episodes, dtype=torch.bool, device=dev)
    obs = env.get_obs()
    for _ in range(env.max_steps):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            act = policy.act_deterministic(obs).float()
        if setting is not None:
            act, stop = interlock(env, act, *setting)
            braked |= stop & ~env.ep_success
        obs, *_ = env.step(act, auto_reset=False)
    good = env.ep_success & (env.ep_peak_breach_steps == 0)
    pc = lambda m: round(m.float().mean().item() * 100.0, 3)
    return {
        "episodes": episodes,
        "collisions": int(env.ep_collided.sum()),
        "all_share_pct": pc(good),
        "high_episodes": int(high.sum()),
        "high_share_pct": pc(good[high]),
        "mean_time_s": round((env.ep_finish_step.float().mean() * env.dt).item(), 3),
        "max_sway_deg": round(torch.rad2deg(env.ep_max_sway_rad).mean().item(), 3),
        "braked_pct": pc(braked),
    }


def pooled(rows: list[dict]) -> dict:
    return {k: sum(r[k] for r in rows) if k in ("episodes", "collisions") else round(sum(r[k] for r in rows) / len(rows), 3) for k in rows[0]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "interlock.json")
    p.add_argument("--episodes", type=int, default=65536)
    a = p.parse_args()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    policies = [load_policy(c, torch.device(dev))[0] for c in a.ckpt]
    report = {}
    ev = lambda split, seed, m, hold: pooled([run(q, split, a.episodes, seed, m, hold, dev) for q in policies])
    val = []
    for m in SETTINGS:
        val.append(ev("val", 9001, m, False))
        report[f"val {m}"] = val[-1]
        print(f"val {m}", val[-1], flush=True)
    allowed = [i for i in range(1, len(SETTINGS)) if val[i]["all_share_pct"] >= val[0]["all_share_pct"] - MAX_LOSS_PCT]
    best = SETTINGS[min(allowed, key=lambda i: val[i]["collisions"])] if allowed else None
    report["chosen"] = best
    print("chosen on October:", best)
    for hold in (False, True):
        for m in (None, best) if best else (None,):
            key = f"test {m} hold={hold}"
            report[key] = ev("test", 9003, m, hold)
            print(key, report[key], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
