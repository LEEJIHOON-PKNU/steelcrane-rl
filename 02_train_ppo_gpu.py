"""Step 2: PPO training in our own PyTorch simulator (steel_crane_env.py), on a single CUDA GPU.

Trains one policy on the January-September 2018 factory profiles, with domain randomisation and
with the energy and peak-cap terms in the reward. October is used to validate it.

- Many environments, short rollouts and large minibatches; the rollout buffers stay on the GPU.
- The learning rate follows the clock and is low when the time budget (--budget-s) ends. A slower GPU
  therefore makes fewer steps in the same time.
- "best" is the checkpoint with the highest share of validation episodes delivered in time and never over 500 kW.
- Results go to $OUT/<name>, or outputs/train/<name> when OUT is not set. Every file is written in one piece,
  so a run that is stopped early leaves usable files.

COMMANDS.md has the commands that trained the published model.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn

from config import DATA_PROC_DIR, OUTPUTS_DIR
from controllers import CraneActorCritic
from steel_crane_env import EnvConfig, SteelCraneIsaacEnv

T0 = time.perf_counter()
DEV = "cuda:0"
PROFILES = Path(__file__).resolve().parent / "factory_profiles.npz"  # layout of a GPU server job
if not PROFILES.exists():
    PROFILES = DATA_PROC_DIR / "factory_profiles.npz"
now = lambda: time.perf_counter() - T0


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@torch.inference_mode()
def evaluate(policy: CraneActorCritic, episodes: int, seed: int) -> dict[str, float]:
    env = SteelCraneIsaacEnv(PROFILES, EnvConfig(num_envs=episodes, device=DEV, split="val", seed=seed))
    obs = env.reset()
    for _ in range(env.max_steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            act = policy.act_deterministic(obs)
        obs, *_ = env.step(act.float(), auto_reset=False)
    ok, col, br, hi = env.ep_success, env.ep_collided, env.ep_peak_breach_steps > 0, env.base_kw >= 320.0
    pc = lambda m: round(m.float().mean().item() * 100.0, 2)
    m = {
        "all_share_pct": pc(ok & ~br),                 # delivered in time and never over 500 kW, all episodes
        "high_load_share_pct": pc((ok & ~br)[hi]),     # same, base load >= 320 kW
        "success_pct": pc(ok),
        "collision_pct": pc(col),
        "timeout_pct": pc(~ok & ~col),
        "mean_time_s": round((env.ep_finish_step.float() * env.dt).mean().item(), 2),
        "max_sway_deg": round(torch.rad2deg(env.ep_max_sway_rad).mean().item(), 2),
        "breach_pct": pc(br),
        "high_load_breach_pct": pc(br[hi]),
        "high_load_delivered_pct": pc(ok[hi]),
    }
    m["composite"] = round(3.0 * m["success_pct"] - 8.0 * m["collision_pct"] - 2.8 * m["mean_time_s"]
                           - 2.0 * m["high_load_breach_pct"] - 1.2 * m["max_sway_deg"], 2)
    return m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--envs", type=int, default=65536)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--minibatch", type=int, default=65536)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--timeout-penalty", type=float, default=360.0)
    p.add_argument("--lr-cap", type=float, default=1.2e-3)
    p.add_argument("--lr-end", type=float, default=3e-5)
    p.add_argument("--budget-s", type=float, required=True, help="clean stop this many seconds after start")
    p.add_argument("--eval-every-s", type=float, default=140.0)
    p.add_argument("--eval-episodes", type=int, default=8192)
    p.add_argument("--eval-seed", type=int, default=5001)
    a = p.parse_args()

    assert torch.cuda.device_count() == 1, f"expected one visible GPU, got {torch.cuda.device_count()}"
    torch.set_float32_matmul_precision("high")
    out = Path(os.environ.get("OUT", OUTPUTS_DIR / "train")) / a.name
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_properties(0)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    env = SteelCraneIsaacEnv(PROFILES, EnvConfig(num_envs=a.envs, device=DEV, split="train", domain_rand=True,
                                                 energy_aware=True, seed=a.seed, timeout_penalty=a.timeout_penalty))
    policy = CraneActorCritic(obs_dim=env.OBS_DIM, act_dim=env.ACT_DIM, width=a.width, depth=a.depth).to(DEV)
    actor = [q for n, q in policy.named_parameters() if "actor" in n or "log_std" in n]
    critic = [q for n, q in policy.named_parameters() if "critic" in n]
    lr = 5.5e-4
    opt = torch.optim.AdamW([{"params": actor, "lr": lr}, {"params": critic, "lr": 2 * lr}], eps=1e-5, weight_decay=1e-5)

    H, N = a.horizon, a.envs
    batch = H * N
    obs_b = torch.empty((H, N, env.OBS_DIM), device=DEV)
    act_b = torch.empty((H, N, env.ACT_DIM), device=DEV)
    logp_b, rew_b, done_b, val_b, adv_b = (torch.empty((H, N), device=DEV) for _ in range(5))
    gamma, lam, clip, vf_coef, desired_kl, warmup = a.gamma, 0.95, 0.2, 0.5, 0.018, 3

    obs = env.reset()
    with torch.no_grad():  # stagger episode phases with the neutral supervisor
        blocks, zero = 6, torch.zeros((N, env.ACT_DIM), device=DEV)
        for blk in range(blocks - 1):
            for _ in range(60):
                obs, *_ = env.step(policy.vfd_policy_to_accel(obs, zero), auto_reset=True)
                policy.obs_norm.update(obs)
            obs = env.reset(torch.arange(blk * (N // blocks), (blk + 1) * (N // blocks), device=DEV))

    config = {**vars(a), "batch": batch, "updates_per_iter": a.epochs * -(-batch // a.minibatch)}
    summary = {"gpu_name": gpu.name, "gpu_vram_gb": round(gpu.total_memory / 1e9, 2), "torch_version": torch.__version__,
               "hyperparams": config, "variants": {}}
    history: list[dict] = []
    best = -1.0
    steps = it = 0
    t_train = now()
    next_eval, next_latest = t_train + a.eval_every_s / 2, t_train + 60.0
    mark_t, mark_steps = t_train, 0
    print(f"[{a.name}] {gpu.name} torch {torch.__version__} | {config} | ready after {t_train:.0f}s", flush=True)

    def checkpoint(metrics: dict | None) -> dict:
        return {"name": a.name, "iter": it, "total_steps": steps, "width": a.width, "depth": a.depth, "domain_rand": True,
                "energy_aware": True, "state_dict": policy.state_dict(), "val_metrics": metrics, "hparams": config}

    while True:
        it += 1
        prog = min(1.0, max(0.0, (now() - t_train) / (a.budget_s - t_train)))
        ent_coef = 0.004 * (1.0 - 0.9 * prog)
        lr_now = min(lr, a.lr_cap + (a.lr_end - a.lr_cap) * prog)
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = lr_now, 2 * lr_now

        with torch.no_grad():
            for t in range(H):
                obs_b[t] = obs
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    env_act, raw_u, logp, val = policy.act_stochastic(obs)
                act_b[t], logp_b[t], val_b[t] = raw_u.float(), logp.float(), val.float()
                obs, rew, done, _ = env.step(env_act.float(), auto_reset=True)
                rew_b[t] = rew * 0.01
                done_b[t] = done.float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                next_val = policy.forward_critic(obs).float()
            gae = torch.zeros(N, device=DEV)
            for t in reversed(range(H)):
                live = 1.0 - done_b[t]
                nv = next_val if t == H - 1 else val_b[t + 1]
                gae = rew_b[t] + gamma * nv * live - val_b[t] + gamma * lam * live * gae
                adv_b[t] = gae
            ret_b = adv_b + val_b
        steps += batch

        f_obs, f_act = obs_b.reshape(batch, -1), act_b.reshape(batch, -1)
        f_logp, f_ret = logp_b.reshape(batch), ret_b.reshape(batch)
        f_adv = adv_b.reshape(batch)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        kl_sum, vf_sum, n_upd = torch.zeros((), device=DEV), torch.zeros((), device=DEV), 0
        for _ in range(a.epochs):
            perm = torch.randperm(batch, device=DEV)
            for s in range(0, batch, a.minibatch):
                idx = perm[s:s + a.minibatch]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    new_logp, ent, new_val = policy.evaluate_actions(f_obs[idx], f_act[idx])
                log_ratio = (new_logp.float() - f_logp[idx]).clamp(-8.0, 8.0)
                ratio = torch.exp(log_ratio)
                vf_loss = 0.5 * (new_val.float() - f_ret[idx]).pow(2).mean()
                loss = vf_coef * vf_loss
                if it > warmup:
                    adv = f_adv[idx]
                    loss = loss + torch.maximum(-adv * ratio, -adv * ratio.clamp(1 - clip, 1 + clip)).mean() - ent_coef * ent.float().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(actor, 0.5)
                nn.utils.clip_grad_norm_(critic, 1.0)
                opt.step()
                with torch.no_grad():
                    kl_sum += ((ratio - 1.0) - log_ratio).mean()
                    vf_sum += vf_loss.detach()
                    n_upd += 1
        policy.obs_norm.update(f_obs)
        kl = (kl_sum / n_upd).item()
        if it > warmup:
            if kl > 2.0 * desired_kl:
                lr = max(1.0e-4, lr_now / 1.45)
            elif kl < 0.5 * desired_kl:
                lr = min(a.lr_cap, lr * 1.18)

        t = now()
        stop = t > a.budget_s
        if it in (2, 5, 10) or it % 20 == 0:
            sps = (steps - mark_steps) / (t - mark_t)
            mark_t, mark_steps = t, steps
            std = policy.log_std.detach().clamp(-2.5, -0.15).exp().mean().item()
            print(f"[{a.name}] it={it:4d} {steps/1e6:7.1f}M steps {sps/1e6:5.2f}M/s | rew={rew_b.mean().item():+.4f} "
                  f"vf={(vf_sum/n_upd).item():.3f} kl={kl:.4f} lr={lr_now:.1e} std={std:.2f} | {t:.0f}s", flush=True)
        if t > next_latest or stop:
            save_atomic({**checkpoint(None), "optimizer": opt.state_dict(), "lr": lr}, out / f"{a.name}_latest.pt")
            next_latest = t + 60.0
        if t > next_eval or stop:
            m = evaluate(policy, a.eval_episodes, a.eval_seed)
            ck = checkpoint(m)
            save_atomic(ck, out / f"{a.name}_it{it:04d}.pt")
            if m["all_share_pct"] > best:
                best = m["all_share_pct"]
                save_atomic(ck, out / f"{a.name}_best.pt")
            history.append({"iter": it, "steps_m": round(steps / 1e6, 1), "elapsed_s": round(t, 1), "kl": round(kl, 5),
                            "lr": round(lr_now, 7), "mean_step_rew": round(rew_b.mean().item(), 4), **m})
            best_rec = max(history, key=lambda h: h["all_share_pct"])
            summary["variants"][a.name] = {"name": a.name, "num_envs": N, "horizon": H, "iters_done": it, "total_steps": steps,
                                           "elapsed_s": round(now(), 1), "best_val": best_rec, "history": history}
            summary["max_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            write_json(summary, out / "training_summary.json")
            print(f"[{a.name}] EVAL it={it} {steps/1e6:.0f}M | share all={m['all_share_pct']:.2f}% high={m['high_load_share_pct']:.1f}% "
                  f"| succ={m['success_pct']:.2f}% coll={m['collision_pct']:.2f}% t={m['mean_time_s']:.2f}s hiBreach={m['high_load_breach_pct']:.1f}% "
                  f"composite={m['composite']:.1f} | best {best:.2f}% | {now():.0f}s", flush=True)
            next_eval = t + a.eval_every_s
            mark_t, mark_steps = now(), steps
        if stop:
            break
    print(f"[{a.name}] DONE {it} iterations, {steps/1e6:.0f}M steps, best all-episode share {best:.2f}%", flush=True)


if __name__ == "__main__":
    main()
