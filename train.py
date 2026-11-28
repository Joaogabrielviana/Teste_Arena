"""Treino do aluno: imitação + DAgger do bot heurístico, depois PPO.

Fluxo:
  1. Clonagem de comportamento: o agente aprende a imitar o `heuristic`
     usando só a observação (41, 15, 15) que ele terá no torneio.
  2. DAgger: o agente joga, o bot corrige a ação nos estados que o próprio
     agente visita, e a rede é retreinada com tudo isso acumulado.
  3. Aquecimento do critic: a política fica congelada por poucos episódios.
  4. PPO conservador, ancorado por uma perda de imitação que decai até um
     piso (>0), para a política não se desfazer.
  O `policy.pt` só é sobrescrito quando a avaliação (partidas separadas, na
  temperatura do torneio) melhora; o PPO não consegue piorar o arquivo.
  Também são gravados `policy_bc.pt` (pós-imitação) e `policy_last.pt`.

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

from agent import N_ACTIONS, TEMPERATURE, PolicyNet
from tankgrid import TankGridConfig, TankGridGame
from tankgrid.agents import HeuristicBot, make_bot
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
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--episodes-per-update", type=int, default=4)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.001)
    p.add_argument("--target-kl", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=0.5)
    # Imitação (clonagem de comportamento)
    p.add_argument("--bc-games", type=int, default=30,
                   help="partidas do bot para gerar demonstrações; 0 desliga")
    p.add_argument("--bc-stride", type=int, default=2,
                   help="grava 1 de cada N passos do mundo")
    p.add_argument("--bc-max-samples", type=int, default=40000)
    p.add_argument("--bc-epochs", type=int, default=25)
    p.add_argument("--bc-lr", type=float, default=1e-3)
    p.add_argument("--bc-batch-size", type=int, default=512)
    p.add_argument("--dagger-rounds", type=int, default=8)
    p.add_argument("--dagger-episodes", type=int, default=4,
                   help="partidas do agente por rodada de DAgger")
    p.add_argument("--dagger-epochs", type=int, default=6)
    p.add_argument("--bc-coef", type=float, default=0.3,
                   help="peso inicial da perda de imitação durante o PPO")
    p.add_argument("--bc-decay", type=int, default=150,
                   help="episódios até a perda de imitação chegar ao piso")
    p.add_argument("--bc-floor", type=float, default=0.1,
                   help="peso mínimo da perda de imitação (não vai a zero)")
    p.add_argument("--eval-episodes", type=int, default=20,
                   help="partidas por avaliação; 0 desliga a guarda do melhor")
    p.add_argument("--eval-every", type=int, default=50)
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
        teacher = HeuristicBot(seed=game_seed + 3, noise=0.0)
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
                    t_move, t_shoot, _ = teacher.act(game, tank)
                    labels.append(encode_action(t_move, t_shoot,
                                                tank.team))
            game.step(actions)
        print(f"  demonstrações: partida {g + 1}/{games} "
              f"({len(labels)} amostras)")
        if len(labels) >= max_samples:
            break
    return {"spatial": np.stack(spatial), "scalars": np.stack(scalars),
            "labels": np.asarray(labels, dtype=np.int64)}


def make_demo_tensors(data, device=None):
    """Arrays numpy (float16) -> tensores; na GPU, o dataset fica lá."""
    tensors = [torch.from_numpy(data[k])
               for k in ("spatial", "scalars", "labels")]
    if device is not None and device.type == "cuda":
        tensors = [t.to(device) for t in tensors]
    return tuple(tensors)


def demo_batch(demo, idx, device):
    """Reconstrói obs (B, 41, 15, 15) a partir dos arrays compactos."""
    sp, sc, y = demo
    idx = idx.to(sp.device)
    s = sp[idx].to(device).float()
    v = sc[idx].to(device).float()[:, :, None, None]
    x = torch.cat([s, v.expand(-1, -1, s.shape[2], s.shape[3])], dim=1)
    return x, y[idx].to(device)


def merge_demos(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def behavior_clone(net, data, args, device, epochs):
    """Treina a política por entropia cruzada nas ações do bot."""
    demo = make_demo_tensors(data, device)
    n = demo[2].shape[0]
    bs = args.bc_batch_size
    t_start = time.time()
    gen = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(n, generator=gen)
    n_val = max(1, n // 20)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    optimizer = torch.optim.Adam(net.parameters(), lr=args.bc_lr)

    for epoch in range(1, epochs + 1):
        order = train_idx[torch.randperm(len(train_idx), generator=gen)]
        total, batches = 0.0, 0
        for start in range(0, len(order), bs):
            x, y = demo_batch(demo, order[start:start + bs], device)
            loss = F.cross_entropy(net(x), y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
            batches += 1
        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            with torch.no_grad():
                correct = 0
                for start in range(0, len(val_idx), 1024):
                    x, y = demo_batch(demo, val_idx[start:start + 1024],
                                      device)
                    correct += int((net(x).argmax(dim=-1) == y).sum())
            print(f"  imitação época {epoch}/{epochs} | "
                  f"loss {total / max(batches, 1):.3f} | "
                  f"acerto val {100.0 * correct / len(val_idx):.1f}% | "
                  f"{(time.time() - t_start) / 60.0:.1f} min")


def dagger_round(env, act_fn, teacher, seeds, beta, rng):
    """O agente joga; o bot (sem ruído) rotula cada estado visitado.

    Com probabilidade `beta` a ação executada é a do bot (mantém a partida
    em situações razoáveis); caso contrário, a do agente.
    """
    spatial, scalars, labels, results = [], [], [], []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            tank = env.game.tanks[info["acting_tank"]]
            move, shoot, _ = teacher.act(env.game, tank)
            label = encode_action(move, shoot, tank.team)
            spatial.append(obs[:N_SPATIAL].astype(np.float16))
            scalars.append(obs[N_SPATIAL:, 0, 0].astype(np.float16))
            labels.append(label)
            action = label if rng.random() < beta else act_fn(obs)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = bool(terminated or truncated)
        results.append((int(info.get("winner") == 0),
                        tuple(info.get("score", (0, 0)))))
    data = {"spatial": np.stack(spatial), "scalars": np.stack(scalars),
            "labels": np.asarray(labels, dtype=np.int64)}
    return data, results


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


def ppo_update(net, optimizer, data, args, device, demo=None,
               bc_coef=0.0):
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
            if demo is not None and bc_coef > 0:
                didx = torch.randint(0, demo[2].shape[0],
                                     (args.batch_size,))
                dx, dy = demo_batch(demo, didx, device)
                loss = loss + bc_coef * F.cross_entropy(net(dx), dy)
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


def evaluate(env, net, device, args, episodes, seed0):
    """Joga `episodes` partidas contra `args.opponent`, como no torneio
    (amostragem com TEMPERATURE). Devolve (taxa de vitória, (V, E, D))."""
    saved = env.opponent
    env.opponent = make_bot(args.opponent, seed=seed0, view_size=15)
    wins = draws = losses = 0
    try:
        for i in range(episodes):
            obs, info = env.reset(seed=seed0 + i)
            done = False
            while not done:
                with torch.no_grad():
                    x = torch.as_tensor(obs, dtype=torch.float32,
                                        device=device).unsqueeze(0)
                    logits = net(x).squeeze(0) / TEMPERATURE
                    action = torch.distributions.Categorical(
                        logits=logits).sample()
                obs, _, term, trunc, info = env.step(int(action.item()))
                done = bool(term or trunc)
            winner = info.get("winner")
            wins += int(winner == 0)
            losses += int(winner == 1)
            draws += int(winner == -1)
    finally:
        env.opponent = saved
    return wins / max(1, episodes), (wins, draws, losses)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.episodes < 0:
        raise SystemExit("--episodes não pode ser negativo "
                         "(0 = só imitação/DAgger)")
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
    out_path = Path(args.out)
    bc_path = str(out_path.with_name(out_path.stem + "_bc.pt"))
    last_path = str(out_path.with_name(out_path.stem + "_last.pt"))
    best = {"rate": -1.0}

    def eval_and_keep(ep_no):
        """Avalia e só sobrescreve `args.out` se for o melhor até agora."""
        if not args.eval_episodes:
            return
        rate, (w, d, l) = evaluate(env, net, device, args,
                                   args.eval_episodes, 50_000)
        mark = ""
        if rate > best["rate"]:
            best["rate"] = rate
            save_checkpoint(args.out, net, ep_no, config, obs_shape,
                            n_actions)
            mark = "  <- melhor até agora (salvo em " + args.out + ")"
        print(f"  AVALIAÇÃO ep {ep_no}: {w}V {d}E {l}D "
              f"({100 * rate:.0f}% de vitórias){mark}")

    did_bc = False
    demos = None
    if args.resume:
        state = torch.load(args.resume, map_location=device,
                           weights_only=True)
        net.load_state_dict(state["model"] if "model" in state else state)
        print(f"continuando de {args.resume}")
        if args.bc_games > 0 and args.bc_coef > 0:
            demos = collect_demos(config, args.bc_games, args.bc_stride,
                                  args.bc_max_samples, args.seed)
            print(f"regularização: {len(demos['labels'])} amostras do bot "
                  f"(use --bc-coef 0 para desligar)")
    elif args.bc_games > 0:
        print(f"imitação: coletando até {args.bc_games} partidas do bot...")
        t0 = time.time()
        demos = collect_demos(config, args.bc_games, args.bc_stride,
                              args.bc_max_samples, args.seed)
        print(f"  {len(demos['labels'])} amostras em "
              f"{time.time() - t0:.0f}s; treinando a política...")
        behavior_clone(net, demos, args, device, args.bc_epochs)

        teacher = HeuristicBot(seed=args.seed + 5, noise=0.0)
        dag_rng = np.random.default_rng(args.seed)

        def student_act(obs):
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32,
                                    device=device).unsqueeze(0)
                dist = torch.distributions.Categorical(
                    logits=net(x).squeeze(0) / TEMPERATURE)
                return int(dist.sample().item())

        for r in range(args.dagger_rounds):
            beta = 0.5 * (1.0 - r / max(1, args.dagger_rounds))
            seeds = [args.seed + 20_000 + 100 * r + e
                     for e in range(args.dagger_episodes)]
            new_data, results = dagger_round(env, student_act, teacher,
                                             seeds, beta, dag_rng)
            demos = merge_demos(demos, new_data)
            res = " ".join(f"{s[0]}-{s[1]}" for _, s in results)
            wins_r = sum(w for w, _ in results)
            print(f"DAgger {r + 1}/{args.dagger_rounds} (beta {beta:.2f}) | "
                  f"vitórias {wins_r}/{len(results)} | placares {res} | "
                  f"{len(demos['labels'])} amostras")
            behavior_clone(net, demos, args, device, args.dagger_epochs)
        save_checkpoint(bc_path, net, 0, config, obs_shape, n_actions,
                        algorithm="bc")
        print(f"imitação + DAgger concluídos em "
              f"{(time.time() - t0) / 60.0:.1f} min | salvo em {bc_path}")
        did_bc = True

    eval_and_keep(0)   # linha de base: o PPO só vale se superar isto

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"device={device} parâmetros={n_params:,} "
          f"adversário={first_opp} (depois: {args.opponent})")
    print(f"torch={torch.__version__} numpy={np.__version__} "
          f"episódios={args.episodes}")
    print(f"PPO | gamma={args.gamma} lambda={args.gae_lambda} "
          f"lr={args.lr} | imitação={'sim' if did_bc else 'não'}")

    demo_t = (make_demo_tensors(demos, device)
              if demos is not None else None)
    warmup = args.critic_warmup if did_bc else 0
    frozen = warmup > 0
    if frozen:
        set_policy_trainable(net, False)
        print(f"critic: política congelada nos primeiros {warmup} episódios")

    started = time.time()
    next_eval = args.eval_every
    next_save = args.save_every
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
                infos.append((episode, info, float(total_reward), want))
                if episode >= args.episodes:
                    break
            batch["adv"] = np.asarray(batch["adv"], dtype=np.float32)
            batch["ret"] = np.asarray(batch["ret"], dtype=np.float32)
            bc_coef = 0.0
            if demo_t is not None and not frozen:
                frac = max(0.0, 1.0 - episode / max(1, args.bc_decay))
                bc_coef = args.bc_floor + (args.bc_coef
                                           - args.bc_floor) * frac
            stats = ppo_update(net, optimizer, batch, args, device,
                               demo=demo_t, bc_coef=bc_coef)

            for ep_no, info, total, opp in infos:
                won = int(info.get("winner") == 0)
                if opp == args.opponent:
                    wins.append(won)
                score = info.get("score", (0, 0))
                if args.log_every and ep_no % args.log_every == 0:
                    w = wins[-20:]
                    rate = 100.0 * sum(w) / len(w) if w else 0.0
                    print(f"ep {ep_no:5d} | vs {opp:9s} | "
                          f"retorno {total:8.2f} | vitória {won} | "
                          f"placar {score[0]}-{score[1]} | "
                          f"passos {info.get('step', 0):3d} | "
                          f"pi {stats['pi']:7.4f} v {stats['v']:7.4f} "
                          f"ent {stats['ent']:5.2f} kl {stats['kl']:7.4f} | "
                          f"bc {bc_coef:.2f} | win20 {rate:5.1f}%")

            if args.save_every and episode >= next_save:
                next_save += args.save_every
                save_checkpoint(last_path, net, episode, config, obs_shape,
                                n_actions)
                if not args.eval_episodes:
                    save_checkpoint(args.out, net, episode, config,
                                    obs_shape, n_actions)
            if args.eval_episodes and args.eval_every and \
                    episode >= next_eval:
                next_eval += args.eval_every
                eval_and_keep(episode)
            if args.max_minutes and \
                    (time.time() - started) / 60.0 >= args.max_minutes:
                print(f"limite de {args.max_minutes:g} min atingido")
                break
        if episode > 0:
            eval_and_keep(episode)
    finally:
        env.close()
        save_checkpoint(last_path, net, episode, config, obs_shape,
                        n_actions)
        if not args.eval_episodes:
            save_checkpoint(args.out, net, episode, config, obs_shape,
                            n_actions)

    if args.eval_episodes:
        print(f"melhor avaliação: {100 * best['rate']:.0f}% de vitórias "
              f"-> {args.out} (último estado em {last_path})")
    else:
        print(f"checkpoint salvo em {args.out}")
    print(f"tempo: {(time.time() - started) / 60.0:.1f} min | "
          f"episódios: {episode}")
    print(f"para assistir: python play.py --weights {args.out}")


if __name__ == "__main__":
    main()