
"""Treino do aluno: PPO (clip) + GAE + critic, com currículo de adversários.

Exemplos:
    python train.py --episodes 300
    python train.py --episodes 400 --warmup-random 100 --device cuda
    python train.py --max-minutes 60 --out checkpoints/policy.pt
    python train.py --resume checkpoints/policy.pt --episodes 200

O agente comanda os 3 tanques azuis (`control="team"`) com parâmetros
compartilhados. Cada `env.step` é uma decisão de um tanque; um episódio tem
cerca de 800 x 3 decisões. Cada iteração coleta 1 (ou mais) episódio(s)
completo(s) e faz várias épocas de PPO.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from agent import N_ACTIONS, PolicyNet
from tankgrid import TankGridConfig
from tankgrid.agents import make_bot
from tankgrid.env import TankGridEnv


# O canal 22 representa step/max_steps na observação.
# Como esse escalar é replicado em todos os pixels, podemos lê-lo em (0, 0).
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
                   help="nº de episódios iniciais contra 'random' "
                        "(currículo); depois usa --opponent")
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--episodes-per-update", type=int, default=1)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--grad-clip", type=float, default=0.5)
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


def save_checkpoint(path, net, episode, config, obs_shape, n_actions):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": net.state_dict(),
        "obs_shape": tuple(int(v) for v in obs_shape),
        "n_actions": int(n_actions),
        "episode": int(episode),
        "algorithm": "ppo",
        "config": config.to_dict(),
    }, target)


def get_world_step(obs, max_steps):
    """
    Recupera o passo atual do mundo a partir da observação.

    O canal STEP_CHANNEL contém step/max_steps. Isso permite identificar
    quando o ambiente realmente avançou, sem confundir as decisões
    individuais dos três tanques com passos temporais distintos.
    """
    normalized_step = float(obs[STEP_CHANNEL, 0, 0])

    if not np.isfinite(normalized_step):
        raise ValueError("O canal de passo do mundo contém valor inválido.")

    return int(round(normalized_step * max_steps))


def collect_episode(env, net, device, seed, max_steps):
    """Joga um episódio amostrando da política; devolve o rollout."""
    obs, _ = env.reset(seed=seed)

    # Cada grupo representa um avanço real do mundo.
    # Dentro dele podem existir uma, duas ou três decisões do agente.
    groups = []

    # Decisões coletadas desde o último avanço do mundo.
    current_group = []

    # Recompensas recebidas durante as chamadas de env.step desse grupo.
    current_reward = 0.0

    previous_world_step = get_world_step(obs, max_steps)

    done, info = False, {}

    while not done:
        x = torch.as_tensor(
            obs,
            dtype=torch.float32,
            device=device
        ).unsqueeze(0)

        with torch.no_grad():
            logits, value = net.forward_ac(x)

            dist = torch.distributions.Categorical(
                logits=logits.squeeze(0)
            )

            action = dist.sample()
            logp = dist.log_prob(action)

        # Guardamos a decisão antes de avançar o ambiente.
        current_group.append({
            "obs": obs.copy(),
            "act": int(action.item()),
            "logp": float(logp.item()),
            "val": float(value.item()),
        })

        next_obs, reward, terminated, truncated, info = env.step(
            int(action.item())
        )

        done = bool(terminated or truncated)

        # Algumas chamadas de env.step não avançam o mundo.
        # Mesmo assim, acumulamos qualquer recompensa recebida.
        current_reward += float(reward)

        current_world_step = get_world_step(next_obs, max_steps)

        # Um grupo termina quando:
        # 1. O contador do mundo avança; ou
        # 2. O episódio termina.
        world_advanced = current_world_step > previous_world_step

        if world_advanced or done:
            elapsed_steps = max(
                1,
                current_world_step - previous_world_step
            )

            # O Critic representa o valor médio das observações
            # dos tanques que participaram deste avanço do mundo.
            group_value = float(np.mean([
                item["val"] for item in current_group
            ]))

            groups.append({
                "records": current_group,
                "rew": current_reward,
                "val": group_value,
                "done": done,
                "elapsed": elapsed_steps,
            })

            current_group = []
            current_reward = 0.0

        previous_world_step = current_world_step
        obs = next_obs

    if current_group:
        # Proteção para o caso de o episódio terminar sem que o contador
        # tenha mudado no último env.step.
        group_value = float(np.mean([
            item["val"] for item in current_group
        ]))

        groups.append({
            "records": current_group,
            "rew": current_reward,
            "val": group_value,
            "done": True,
            "elapsed": 1,
        })

    if not groups:
        raise RuntimeError("O episódio terminou sem produzir transições.")

    return {"groups": groups}, info


def compute_gae(groups, gamma, lam):
    """
    Calcula GAE por avanço do mundo, e não por decisão individual.

    Se o ambiente avançar vários passos sem solicitar uma nova ação
    (por exemplo, quando todos os tanques controlados estão mortos),
    o desconto temporal considera a quantidade de passos transcorridos.
    """
    n = len(groups)

    adv = np.zeros(n, dtype=np.float32)

    last = 0.0

    for t in range(n - 1, -1, -1):
        group = groups[t]

        nonterminal = 0.0 if group["done"] else 1.0

        if t + 1 < n and nonterminal:
            next_val = groups[t + 1]["val"]
        else:
            next_val = 0.0

        elapsed = max(1, int(group["elapsed"]))

        # Desconto correspondente ao número de passos do mundo.
        discount = gamma ** elapsed

        # Decaimento da estimativa GAE na mesma escala temporal.
        gae_discount = (gamma * lam) ** elapsed

        delta = (
            group["rew"]
            + discount * next_val * nonterminal
            - group["val"]
        )

        last = (
            delta
            + gae_discount * nonterminal * last
        )

        adv[t] = last

    values = np.asarray(
        [group["val"] for group in groups],
        dtype=np.float32
    )

    ret = adv + values

    return adv, ret


def flatten_rollout(groups, advantages, returns):
    """
    Transforma os grupos temporais em amostras individuais para o PPO.

    Todas as decisões que participaram do mesmo avanço do mundo recebem
    a mesma vantagem e o mesmo retorno-alvo.
    """
    data = {
        "obs": [],
        "act": [],
        "logp": [],
        "val": [],
        "adv": [],
        "ret": [],
    }

    for group, advantage, return_value in zip(
        groups, advantages, returns
    ):
        for record in group["records"]:
            data["obs"].append(record["obs"])
            data["act"].append(record["act"])
            data["logp"].append(record["logp"])
            data["val"].append(record["val"])
            data["adv"].append(float(advantage))
            data["ret"].append(float(return_value))

    for key in ("adv", "ret"):
        data[key] = np.asarray(data[key], dtype=np.float32)

    return data


def ppo_update(net, optimizer, data, args, device):
    obs = torch.as_tensor(
        np.stack(data["obs"]),
        dtype=torch.float32,
        device=device
    )

    act = torch.as_tensor(
        data["act"],
        dtype=torch.long,
        device=device
    )

    old_logp = torch.as_tensor(
        data["logp"],
        dtype=torch.float32,
        device=device
    )

    adv = torch.as_tensor(
        data["adv"],
        dtype=torch.float32,
        device=device
    )

    ret = torch.as_tensor(
        data["ret"],
        dtype=torch.float32,
        device=device
    )

    old_val = torch.as_tensor(
        data["val"],
        dtype=torch.float32,
        device=device
    )

    # Normalização das vantagens.
    # unbiased=False evita NaN quando existe apenas uma amostra.
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    n = obs.shape[0]

    stats = {
        "pi": 0.0,
        "v": 0.0,
        "ent": 0.0,
        "kl": 0.0,
    }

    count = 0
    stop = False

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

            # PPO clipped objective.
            pi_loss = -torch.min(
                ratio * a,
                torch.clamp(
                    ratio,
                    1 - args.clip,
                    1 + args.clip
                ) * a
            ).mean()

            # Value clipping.
            v_clipped = old_val[idx] + torch.clamp(
                value - old_val[idx],
                -args.clip * 10,
                args.clip * 10
            )

            v_loss = 0.5 * torch.max(
                (value - ret[idx]) ** 2,
                (v_clipped - ret[idx]) ** 2
            ).mean()

            # A entropia incentiva exploração.
            loss = (
                pi_loss
                + args.value_coef * v_loss
                - args.entropy_coef * entropy
            )

            optimizer.zero_grad()

            loss.backward()

            nn.utils.clip_grad_norm_(
                net.parameters(),
                args.grad_clip
            )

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

    return {
        key: value / max(count, 1)
        for key, value in stats.items()
    }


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

    first_opp = (
        "random"
        if args.warmup_random > 0
        else args.opponent
    )

    config = TankGridConfig(
        seed=args.seed,
        opponent=first_opp,
        max_steps=args.max_steps,
        control="team",
        auto_upgrade=True,
        view_size=15,
        reward_xp=args.reward_xp,
        reward_kill=args.reward_kill,
        reward_death=args.reward_death,
        reward_damage=args.reward_damage,
    )

    env = TankGridEnv(config=config)

    obs_shape = env.observation_space.shape
    n_actions = int(env.action_space.n)

    if tuple(obs_shape) != (41, 15, 15) or n_actions != N_ACTIONS:
        env.close()

        raise SystemExit(
            f"espaço inesperado: obs={obs_shape}, "
            f"ações={n_actions}"
        )

    net = PolicyNet(n_actions).to(device)

    if args.resume:
        state = torch.load(
            args.resume,
            map_location=device,
            weights_only=True
        )

        net.load_state_dict(
            state["model"] if "model" in state else state
        )

        print(f"continuando de {args.resume}")

    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=args.lr
    )

    n_params = sum(
        p.numel() for p in net.parameters()
    )

    print(
        f"device={device} parâmetros={n_params:,} "
        f"adversário={first_opp} (depois: {args.opponent})"
    )

    print(
        f"torch={torch.__version__} numpy={np.__version__} "
        f"episódios={args.episodes}"
    )

    print(
        "PPO: decisões agrupadas por avanço do mundo "
        f"| gamma={args.gamma} | lambda={args.gae_lambda}"
    )

    started = time.time()

    wins: list[int] = []

    episode = 0

    current_opp = first_opp

    try:
        while episode < args.episodes:
            batch = {
                "obs": [],
                "act": [],
                "logp": [],
                "val": [],
                "adv": [],
                "ret": [],
            }

            infos = []

            for _ in range(args.episodes_per_update):
                episode += 1

                want = (
                    "random"
                    if episode <= args.warmup_random
                    else args.opponent
                )

                if want != current_opp:
                    env.opponent = make_bot(
                        want,
                        seed=args.seed + 1,
                        view_size=15
                    )

                    current_opp = want

                    print(f"--> adversário agora: {want}")

                buf, info = collect_episode(
                    env,
                    net,
                    device,
                    args.seed + episode,
                    args.max_steps
                )

                advantages, returns = compute_gae(
                    buf["groups"],
                    args.gamma,
                    args.gae_lambda
                )

                episode_data = flatten_rollout(
                    buf["groups"],
                    advantages,
                    returns
                )

                for key in batch:
                    batch[key].extend(episode_data[key])

                total_reward = sum(
                    group["rew"] for group in buf["groups"]
                )

                infos.append((
                    info,
                    float(total_reward),
                    want
                ))

                if episode >= args.episodes:
                    break

            batch["adv"] = np.asarray(
                batch["adv"],
                dtype=np.float32
            )

            batch["ret"] = np.asarray(
                batch["ret"],
                dtype=np.float32
            )

            stats = ppo_update(
                net,
                optimizer,
                batch,
                args,
                device
            )

            for info, total, opp in infos:
                won = int(info.get("winner") == 0)

                if opp == args.opponent:
                    wins.append(won)

                score = info.get("score", (0, 0))

                if args.log_every and episode % args.log_every == 0:
                    w = wins[-20:]

                    rate = (
                        100.0 * sum(w) / len(w)
                        if w else 0.0
                    )

                    print(
                        f"ep {episode:5d} | vs {opp:9s} | "
                        f"retorno {total:8.2f} | vitória {won} | "
                        f"placar {score[0]}-{score[1]} | "
                        f"passos {info.get('step', 0):3d} | "
                        f"pi {stats['pi']:7.4f} "
                        f"v {stats['v']:7.4f} "
                        f"ent {stats['ent']:5.2f} "
                        f"kl {stats['kl']:7.4f} | "
                        f"win20 {rate:5.1f}%"
                    )

            if args.save_every and episode % args.save_every == 0:
                save_checkpoint(
                    args.out,
                    net,
                    episode,
                    config,
                    obs_shape,
                    n_actions
                )

            if args.max_minutes and \
                    (time.time() - started) / 60.0 >= args.max_minutes:
                print(f"limite de {args.max_minutes:g} min atingido")
                break

    finally:
        env.close()

        save_checkpoint(
            args.out,
            net,
            episode,
            config,
            obs_shape,
            n_actions
        )

    print(f"checkpoint salvo em {args.out}")

    print(
        f"tempo: {(time.time() - started) / 60.0:.1f} min | "
        f"episódios: {episode}"
    )

    print(f"para assistir: python play.py --weights {args.out}")


if __name__ == "__main__":
    main()
