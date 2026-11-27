"""Treino do aluno: imitação do bot heurístico + PPO (clip) + GAE + critic.

Fluxo:
  1. Clonagem de comportamento: o agente aprende a imitar o `heuristic`
     usando só a observação (41, 15, 15) que ele terá no torneio.
  2. Aquecimento do critic: a rede de política fica congelada por alguns
     episódios, enquanto o critic aprende a estimar o valor dos estados.
  3. PPO contra o adversário escolhido, partindo da política imitada.

Exemplos:
    python train.py --episodes 300
    python train.py --episodes 400 --device cuda
    python train.py --bc-games 0 --warmup-random 100      # sem imitação
    python train.py --resume checkpoints/policy.pt --episodes 200
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent import N_ACTIONS, PolicyNet
from tankgrid import TankGridConfig, TankGridGame
from tankgrid.agents import make_bot
from tankgrid.env import TankGridEnv
from tankgrid.observations import N_SPATIAL, ObservationBuilder, encode_action

# O canal 22 representa step/max_steps (escalar replicado no plano).
STEP_CHANNEL = 22


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--opponent", choices=("heuristic", "random", "idle"),
                   default="heuristic")
    p.add_argument("--warmup-random", type=int, default=0,
                   help="episódios iniciais contra 'random'")
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--episodes-per-update", type=int, default=1)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.005)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--grad-clip", type=float, default=0.5)
    # Imitação (clonagem de comportamento)
    p.add_argument("--bc-games", type=int, default=30,
                   help="partidas do bot para gerar demonstrações; 0 desliga")
    p.add_argument("--bc-stride", type=int, default=2,
                   help="grava 1 de cada N passos do mundo")
    p.add_argument("--bc-max-samples", type=int, default=30000)
    p.add_argument("--bc-epochs", type=int, default=8)
    p.add_argument("--bc-lr", type=float, default=1e-3)
    p.add_argument("--critic-warmup", type=int, default=5,
                   help="episódios com a política congelada após a imitação")
    # Recompensa extra (só no treino; o torneio avalia vitória/placar)
    p.add_argument("--reward-xp", type=float, default=0.005)
    p.add_argument("--reward-kill", type=float, default=0.05)
    p.add_argument("--reward-death", type=float, default=-0.05)
    p.add_argument("--reward-damage", type=float, default=0.002)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda")
    p.add_argument("--out", default="checkpoints/policy.pt")
    p.add_argument("--resume", default="", help="checkpoint para continuar")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--max-minutes", type=float, default=0.0)
    return p.parse_args(argv)


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def save_checkpoint(path, net, episode, config, obs_shape, n_actions,
                    algorithm="ppo"):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": net.state_dict(),
        "obs_shape": tuple(int(v) for v in obs_shape),
        "n_actions": int(n_actions),
        "episode": int(episode),
        "algorithm": algorithm,
        "config": config.to_dict(),
    }, target)


# ---------------------------------------------------------------------- #
# Imitação do bot heurístico
# ---------------------------------------------------------------------- #
def collect_demos(config, games, stride, max_samples, seed):
    """Joga partidas entre bots e grava (observação, ação) do heuristic.

    A observação é a mesma que o agente recebe no torneio (referencial
    canônico; o vermelho é espelhado), então o rótulo é a ação do bot
    codificada nesse mesmo referencial. As partidas alternam heuristic x
    heuristic e heuristic x random, para variar as situações.
    """
    pairings = (("heuristic", "heuristic"), ("heuristic", "random"))
    spatial, scalars, labels = [], [], []
    for g in range(games):
        pair = pairings[g % 2]
        game_seed = seed + 10_000 + g
        game = TankGridGame(config, seed=game_seed)
        builder = ObservationBuilder(game, config.view_size)
        bots = [make_bot(pair[0], seed=game_seed + 1,
                         view_size=config.view_size),
                make_bot(pair[1], seed=game_seed + 2,
                         view_size=config.view_size)]
        for tank in game.tanks:
            tank.auto = True
        while not game.done:
            record = game.step_count % stride == 0
            actions = {}
            for tank in game.tanks:
                if not tank.alive:
                    continue
                move, shoot, upgrade = bots[tank.team].act(game, tank)
                actions[tank.id] = (move, shoot, upgrade)
                if record and pair[tank.team] == "heuristic":
                    obs = builder.observe(tank.id)
                    spatial.append(obs[:N_SPATIAL].astype(np.float16))
                    scalars.append(obs[N_SPATIAL:, 0, 0].astype(np.float16))
                    labels.append(encode_action(move, shoot, tank.team))
            game.step(actions)
        print(f"  demonstrações: partida {g + 1}/{games} "
              f"({len(labels)} amostras)")
        if len(labels) >= max_samples:
            break
    return {"spatial": np.stack(spatial), "scalars": np.stack(scalars),
            "labels": np.asarray(labels, dtype=np.int64)}


def behavior_clone(net, data, args, device):
    """Treina a política por entropia cruzada nas ações do bot."""
    sp = torch.from_numpy(data["spatial"])
    sc = torch.from_numpy(data["scalars"])
    y = torch.from_numpy(data["labels"])
    n = y.shape[0]
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=gen)
    n_val = max(1, n // 20)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    optimizer = torch.optim.Adam(net.parameters(), lr=args.bc_lr)

    def make_x(idx):
        s = sp[idx].to(device).float()
        v = sc[idx].to(device).float()[:, :, None, None]
        return torch.cat([s, v.expand(-1, -1, s.shape[2], s.shape[3])],
                         dim=1)

    for epoch in range(1, args.bc_epochs + 1):
        order = train_idx[torch.randperm(len(train_idx), generator=gen)]
        total, batches = 0.0, 0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            loss = F.cross_entropy(net(make_x(idx)), y[idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
            batches += 1
        with torch.no_grad():
            correct = 0
            for start in range(0, len(val_idx), 1024):
                idx = val_idx[start:start + 1024]
                pred = net(make_x(idx)).argmax(dim=-1).cpu()
                correct += int((pred == y[idx]).sum())
        print(f"  imitação época {epoch}/{args.bc_epochs} | "
              f"loss {total / max(batches, 1):.3f} | "
              f"acerto val {100.0 * correct / len(val_idx):.1f}%")


def set_policy_trainable(net, flag: bool) -> None:
    """Com flag=False, só a cabeça do critic aprende (política congelada)."""
    for name, param in net.named_parameters():
        param.requires_grad_(flag or name.startswith("value_head"))


# ---------------------------------------------------------------------- #
# PPO
# ---------------------------------------------------------------------- #
def get_world_step(obs, max_steps):
    """Passo do mundo a partir do canal STEP_CHANNEL (= step/max_steps)."""
    normalized = float(obs[STEP_CHANNEL, 0, 0])
    if not np.isfinite(normalized):
        raise ValueError("O canal de passo do mundo contém valor inválido.")
    return int(round(normalized * max_steps))


def collect_episode(env, net, device, seed, max_steps):
    """Joga um episódio amostrando da política.

    Cada grupo é um avanço real do mundo (1 a 3 decisões dos tanques).
    """
    obs, _ = env.reset(seed=seed)
    groups, current_group, current_reward = [], [], 0.0
    previous_world_step = get_world_step(obs, max_steps)
    done, info = False, {}

    while not done:
        x = torch.as_tensor(obs, dtype=torch.float32,
                            device=device).unsqueeze(0)
        with torch.no_grad():
            logits, value = net.forward_ac(x)
            dist = torch.distributions.Categorical(logits=logits.squeeze(0))
            action = dist.sample()
            logp = dist.log_prob(action)
        current_group.append({"obs": obs.copy(), "act": int(action.item()),
                              "logp": float(logp.item()),
                              "val": float(value.item())})

        next_obs, reward, terminated, truncated, info = env.step(
            int(action.item()))
        done = bool(terminated or truncated)
        current_reward += float(reward)
        current_world_step = get_world_step(next_obs, max_steps)

        if current_world_step > previous_world_step or done:
            groups.append({
                "records": current_group,
                "rew": current_reward,
                "val": float(np.mean([r["val"] for r in current_group])),
                "done": done,
                "elapsed": max(1, current_world_step - previous_world_step),
            })
            current_group, current_reward = [], 0.0
        previous_world_step = current_world_step
        obs = next_obs

    if current_group:
        groups.append({
            "records": current_group, "rew": current_reward,
            "val": float(np.mean([r["val"] for r in current_group])),
            "done": True, "elapsed": 1})
    if not groups:
        raise RuntimeError("O episódio terminou sem produzir transições.")
    return {"groups": groups}, info


def compute_gae(groups, gamma, lam):
    """GAE por avanço do mundo (desconto por passos transcorridos)."""
    n = len(groups)
    adv = np.zeros(n, dtype=np.float32)
    last = 0.0
    for t in range(n - 1, -1, -1):
        group = groups[t]
        nonterminal = 0.0 if group["done"] else 1.0
        next_val = groups[t + 1]["val"] if (t + 1 < n and nonterminal) \
            else 0.0
        elapsed = max(1, int(group["elapsed"]))
        delta = (group["rew"] + (gamma ** elapsed) * next_val * nonterminal
                 - group["val"])
        last = delta + ((gamma * lam) ** elapsed) * nonterminal * last
        adv[t] = last
    values = np.asarray([g["val"] for g in groups], dtype=np.float32)
    return adv, adv + values


def flatten_rollout(groups, advantages, returns):
    """Cada decisão do grupo recebe a mesma vantagem e o mesmo retorno."""
    data = {k: [] for k in ("obs", "act", "logp", "val", "adv", "ret")}
    for group, advantage, return_value in zip(groups, advantages, returns):
        for rec in group["records"]:
            data["obs"].append(rec["obs"])
            data["act"].append(rec["act"])
            data["logp"].append(rec["logp"])
            data["val"].append(rec["val"])
            data["adv"].append(float(advantage))
            data["ret"].append(float(return_value))
    for key in ("adv", "ret"):
        data[key] = np.asarray(data[key], dtype=np.float32)
    return data


def ppo_update(net, optimizer, data, args, device):
    obs = torch.as_tensor(np.stack(data["obs"]), dtype=torch.float32,
                          device=device)
    act = torch.as_tensor(data["act"], dtype=torch.long, device=device)
    old_logp = torch.as_tensor(data["logp"], dtype=torch.float32,
                               device=device)
    adv = torch.as_tensor(data["adv"], dtype=torch.float32, device=device)
    ret = torch.as_tensor(data["ret"], dtype=torch.float32, device=device)
    old_val = torch.as_tensor(data["val"], dtype=torch.float32,
                              device=device)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    n = obs.shape[0]
    stats = {"pi": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0}
    count, stop = 0, False
    for _ in range(args.epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, args.batch_size):
            idx = perm[start:start + args.batch_size]
            logits, value = net.forward_ac(obs[idx])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(act[idx])
            entropy = dist.entropy().mean()
            ratio = torch.exp(logp - old_logp[idx])
            a = adv[idx]
            pi_loss = -torch.min(
                ratio * a,
                torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a).mean()
            v_clipped = old_val[idx] + torch.clamp(
                value - old_val[idx], -args.clip * 10, args.clip * 10)
            v_loss = 0.5 * torch.max((value - ret[idx]) ** 2,
                                     (v_clipped - ret[idx]) ** 2).mean()
            loss = (pi_loss + args.value_coef * v_loss
                    - args.entropy_coef * entropy)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            optimizer.step()
            with torch.no_grad():
                kl = (old_logp[idx] - logp).mean().item()
            stats["pi"] += pi_loss.item()
            stats["v"] += v_loss.item()
            stats["ent"] += entropy.item()
            stats["kl"] += kl
            count += 1
            if args.target_kl and kl > 1.5 * args.target_kl:
                stop = True
                break
        if stop:
            break
    return {k: v / max(count, 1) for k, v in stats.items()}


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.episodes < 1:
        raise SystemExit("--episodes precisa ser maior que zero")
    if args.episodes_per_update < 1:
        raise SystemExit("--episodes-per-update precisa ser maior que zero")
    if args.max_steps < 1:
        raise SystemExit("--max-steps precisa ser maior que zero")

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA foi solicitado, mas não está disponível.")

    first_opp = "random" if args.warmup_random > 0 else args.opponent
    config = TankGridConfig(
        seed=args.seed, opponent=first_opp, max_steps=args.max_steps,
        control="team", auto_upgrade=True, view_size=15,
        reward_xp=args.reward_xp, reward_kill=args.reward_kill,
        reward_death=args.reward_death, reward_damage=args.reward_damage,
    )
    env = TankGridEnv(config=config)
    obs_shape = env.observation_space.shape
    n_actions = int(env.action_space.n)
    if tuple(obs_shape) != (41, 15, 15) or n_actions != N_ACTIONS:
        env.close()
        raise SystemExit(f"espaço inesperado: obs={obs_shape}, "
                         f"ações={n_actions}")

    net = PolicyNet(n_actions).to(device)
    did_bc = False
    if args.resume:
        state = torch.load(args.resume, map_location=device,
                           weights_only=True)
        net.load_state_dict(state["model"] if "model" in state else state)
        print(f"continuando de {args.resume}")
    elif args.bc_games > 0:
        print(f"imitação: coletando até {args.bc_games} partidas do bot...")
        t0 = time.time()
        demos = collect_demos(config, args.bc_games, args.bc_stride,
                              args.bc_max_samples, args.seed)
        print(f"  {len(demos['labels'])} amostras em "
              f"{time.time() - t0:.0f}s; treinando a política...")
        behavior_clone(net, demos, args, device)
        del demos
        save_checkpoint(args.out, net, 0, config, obs_shape, n_actions,
                        algorithm="bc")
        did_bc = True

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"device={device} parâmetros={n_params:,} "
          f"adversário={first_opp} (depois: {args.opponent})")
    print(f"torch={torch.__version__} numpy={np.__version__} "
          f"episódios={args.episodes}")
    print(f"PPO | gamma={args.gamma} lambda={args.gae_lambda} "
          f"lr={args.lr} | imitação={'sim' if did_bc else 'não'}")

    warmup = args.critic_warmup if did_bc else 0
    frozen = warmup > 0
    if frozen:
        set_policy_trainable(net, False)
        print(f"critic: política congelada nos primeiros {warmup} episódios")

    started = time.time()
    wins: list[int] = []
    episode = 0
    current_opp = first_opp
    try:
        while episode < args.episodes:
            if frozen and episode >= warmup:
                set_policy_trainable(net, True)
                frozen = False
                print("--> política liberada para o PPO")
            batch = {k: [] for k in
                     ("obs", "act", "logp", "val", "adv", "ret")}
            infos = []
            for _ in range(args.episodes_per_update):
                episode += 1
                want = ("random" if episode <= args.warmup_random
                        else args.opponent)
                if want != current_opp:
                    env.opponent = make_bot(want, seed=args.seed + 1,
                                            view_size=15)
                    current_opp = want
                    print(f"--> adversário agora: {want}")
                buf, info = collect_episode(env, net, device,
                                            args.seed + episode,
                                            args.max_steps)
                advantages, returns = compute_gae(
                    buf["groups"], args.gamma, args.gae_lambda)
                episode_data = flatten_rollout(buf["groups"], advantages,
                                               returns)
                for key in batch:
                    batch[key].extend(episode_data[key])
                total_reward = sum(g["rew"] for g in buf["groups"])
                infos.append((info, float(total_reward), want))
                if episode >= args.episodes:
                    break
            batch["adv"] = np.asarray(batch["adv"], dtype=np.float32)
            batch["ret"] = np.asarray(batch["ret"], dtype=np.float32)
            stats = ppo_update(net, optimizer, batch, args, device)

            for info, total, opp in infos:
                won = int(info.get("winner") == 0)
                if opp == args.opponent:
                    wins.append(won)
                score = info.get("score", (0, 0))
                if args.log_every and episode % args.log_every == 0:
                    w = wins[-20:]
                    rate = 100.0 * sum(w) / len(w) if w else 0.0
                    print(f"ep {episode:5d} | vs {opp:9s} | "
                          f"retorno {total:8.2f} | vitória {won} | "
                          f"placar {score[0]}-{score[1]} | "
                          f"passos {info.get('step', 0):3d} | "
                          f"pi {stats['pi']:7.4f} v {stats['v']:7.4f} "
                          f"ent {stats['ent']:5.2f} kl {stats['kl']:7.4f} | "
                          f"win20 {rate:5.1f}%")

            if args.save_every and episode % args.save_every == 0:
                save_checkpoint(args.out, net, episode, config, obs_shape,
                                n_actions)
            if args.max_minutes and \
                    (time.time() - started) / 60.0 >= args.max_minutes:
                print(f"limite de {args.max_minutes:g} min atingido")
                break
    finally:
        env.close()
        save_checkpoint(args.out, net, episode, config, obs_shape,
                        n_actions)

    print(f"checkpoint salvo em {args.out}")
    print(f"tempo: {(time.time() - started) / 60.0:.1f} min | "
          f"episódios: {episode}")
    print(f"para assistir: python play.py --weights {args.out}")


if __name__ == "__main__":
    main()