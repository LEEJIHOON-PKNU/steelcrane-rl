"""Step 7: Hold the departure while the factory base load is at or above a threshold.

The factory record is one value per 15 minutes, so a held transfer starts at the first later record
below the threshold. The threshold is chosen on October (val) only; Nov-Dec (test) is then reported.

Usage: python -X utf8 07_evaluate_wait_rule.py --ckpt <a_best.pt> [<b_best.pt> ...] [--out wait_rule.json]
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch

from config import AUX_POWER_KW, DATA_PROC_DIR, OUTPUTS_DIR
from controllers import SafeLPathPIDController
from steel_crane_env import EnvConfig, SteelCraneIsaacEnv

load_policy = importlib.import_module("03_evaluate_and_roi").load_policy
PROFILES = DATA_PROC_DIR / "factory_profiles.npz"
THRESHOLDS = [float("inf"), *range(480, 220, -20)]  # inf: never hold
TARGET_PCT = 95.0  # high-load share the chosen threshold must reach on October


def departure_index(base: torch.Tensor, threshold: float) -> torch.Tensor:
    """For every record, the index of the first record from there on with base load below the threshold."""
    n = len(base)
    idx = torch.where(base < threshold, torch.arange(n, device=base.device), n)
    out = idx.flip(0).cummin(0).values.flip(0)
    assert int(out.max()) < n, "the record ends while still at or above the threshold"
    return out


@torch.inference_mode()
def run(policy, split: str, episodes: int, seed: int, dev: str) -> list[dict]:
    """Run the same episodes once per threshold; only the departure time (base load, tariff) differs."""
    k = len(THRESHOLDS)
    mk = lambda n: SteelCraneIsaacEnv(PROFILES, EnvConfig(num_envs=n, device=dev, split=split, seed=seed))
    one, env = mk(episodes), mk(episodes * k)
    peek = torch.Generator(device=dev)
    peek.set_state(one.rng.get_state())
    req = torch.randint(0, one.num_profiles, (episodes,), device=dev, generator=peek)  # reset() draws this first
    one.reset()
    assert torch.equal(one.base_kw, one.prof_base_kw[req])
    for name, v in vars(one).items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == episodes and vars(env)[name].shape[0] == episodes * k:
            vars(env)[name].copy_(v.repeat(k, *[1] * (v.dim() - 1)))
    dep = torch.cat([departure_index(one.prof_base_kw, t)[req] for t in THRESHOLDS])
    env.base_kw.copy_(one.prof_base_kw[dep])
    env.tou_krw.copy_(one.prof_tou[dep])
    env.ep_peak_total_kw.copy_(env.base_kw + AUX_POWER_KW)
    # A request arrives at a random moment of its 15-minute record.
    into = torch.rand(episodes, device=dev, generator=torch.Generator(device=dev).manual_seed(seed)) * 15.0
    held = dep.view(k, -1) - req
    wait = torch.where(held > 0, held * 15.0 - into, 0.0)

    plc, obs = SafeLPathPIDController(), env.get_obs()
    for _ in range(env.max_steps):
        act = plc.act(env)
        if policy is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
                act = policy.act_deterministic(obs, act).float()
        obs, *_ = env.step(act, auto_reset=False)

    ok, breach = env.ep_success.view(k, -1), (env.ep_peak_breach_steps > 0).view(k, -1)
    peak, hi = env.ep_peak_total_kw.view(k, -1), one.base_kw >= 320.0  # high load at the time of the request
    pc = lambda m: round(m.float().mean().item() * 100.0, 2)
    return [
        {
            "threshold_kw": None if t == float("inf") else t,
            "all_share_pct": pc(ok[i] & ~breach[i]),
            "high_episodes": int(hi.sum()),
            "high_share_pct": pc((ok[i] & ~breach[i])[hi]),
            "high_breach_pct": pc(breach[i][hi]),
            "high_p95_total_kw": round(torch.quantile(peak[i][hi], 0.95).item(), 1),
            "collisions": int(env.ep_collided.view(k, -1)[i].sum()),
            "held_pct": pc(held[i] > 0),
            "wait_mean_all_min": round(wait[i].mean().item(), 2),
            "wait_mean_held_min": round(wait[i][held[i] > 0].mean().item(), 1) if (held[i] > 0).any() else 0.0,
            "wait_max_min": round(wait[i].max().item(), 1),
        }
        for i, t in enumerate(THRESHOLDS)
    ]


def mean_rows(runs: list[list[dict]]) -> list[dict]:
    return [{key: None if r[0][key] is None else round(sum(x[key] for x in r) / len(r), 2) for key in r[0]} for r in zip(*runs)]


def choose(rows: list[dict]) -> int | None:
    """Index of the highest threshold (least waiting) that reaches the target; None if none does."""
    return next((i for i, r in enumerate(rows) if r["high_share_pct"] >= TARGET_PCT), None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "wait_rule.json")
    a = p.parse_args()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    assert departure_index(torch.tensor([1.0, 9.0, 9.0, 2.0]), 5.0).tolist() == [0, 3, 3, 3]

    policies = {c.stem: load_policy(c, torch.device(dev))[0] for c in a.ckpt}
    report = {}
    for label, split, episodes, seed in (("val", "val", 8192, 7001), ("test_2048", "test", 2048, 2026), ("test_8192", "test", 8192, 7002)):
        per_model = {n: run(q, split, episodes, seed, dev) for n, q in policies.items()}
        report[label] = {"lqr": run(None, split, episodes, seed, dev), "ppo_mean": mean_rows(list(per_model.values())), **per_model}
    report["chosen"] = {}
    for who in ("lqr", "ppo_mean"):
        i = choose(report["val"][who])
        report["chosen"][who] = None if i is None else report["val"][who][i]["threshold_kw"]
        print(f"\n{who}: threshold chosen on October = {report['chosen'][who]} kW")
        for label in ("val", "test_2048", "test_8192"):
            for j, r in enumerate(report[label][who]):
                print(label, "*" if j == i else " ", *(f"{key}={v}" for key, v in r.items()))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
