"""Agente do aluno: CNN actor-critic (usada com PPO em train.py).

Contrato do torneio:

    class Agent:
        def __init__(self, weights_path: str, device: str = "cpu"): ...
        def reset(self, seed: int | None = None) -> None: ...
        def act(self, obs: numpy.ndarray) -> int: ...

- `obs`: float32 (41, 15, 15), valores em [-1, 1].
- `act` devolve int em 0..80 (move = a // 9, shoot = a % 9).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

N_CHANNELS = 41
VIEW_SIZE = 15
N_ACTIONS = 81

# Temperatura da amostragem no jogo (< 1 aproxima do argmax). Uma política
# imitada/treinada costuma ser pouco confiante; sortear dela "como está"
# equivale a jogar com muito ruído. Ajuste entre 0.3 e 1.0 com o play.py.
TEMPERATURE = 0.5


class PolicyNet(nn.Module):
    """CNN + MLP com duas cabeças (política e valor).

    - 3 convoluções 3x3 sobre a janela 15x15 (a última com stride 2 -> 8x8),
      então a rede enxerga a posição de formas, inimigos, muros e torres.
    - A média espacial dos 41 canais é concatenada ao vetor achatado; assim
      os canais escalares (vida, nível, placar...) chegam inalterados,
      independentemente da ordem dos canais.
    - A política é fatorada: logit(a) = logit_move[a // 9] + logit_shoot[a % 9].
      Continua uma distribuição categórica sobre as 81 ações.
    """

    def __init__(self, n_actions: int = N_ACTIONS):
        super().__init__()
        if n_actions != N_ACTIONS:
            raise ValueError("o torneio usa 81 ações")
        self.conv = nn.Sequential(
            nn.Conv2d(N_CHANNELS, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 8 * 8 + N_CHANNELS, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.move_head = nn.Linear(256, 9)
        self.shoot_head = nn.Linear(256, 9)
        self.value_head = nn.Linear(256, 1)
        nn.init.orthogonal_(self.move_head.weight, 0.01)
        nn.init.orthogonal_(self.shoot_head.weight, 0.01)
        nn.init.orthogonal_(self.value_head.weight, 1.0)
        for head in (self.move_head, self.shoot_head, self.value_head):
            nn.init.zeros_(head.bias)

    def forward_ac(self, obs: torch.Tensor):
        h = self.conv(obs).flatten(1)
        g = obs.mean(dim=(2, 3))
        h = self.fc(torch.cat([h, g], dim=1))
        move = self.move_head(h)
        shoot = self.shoot_head(h)
        logits = (move.unsqueeze(2) + shoot.unsqueeze(1)).reshape(-1, 81)
        value = self.value_head(h).squeeze(-1)
        return logits, value

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward_ac(obs)[0]


class Agent:
    """Carrega `policy.pt` e joga uma partida."""

    on_policy = True  # o adaptador do torneio amostra em vez de argmax

    def __init__(self, weights_path: str = "checkpoints/policy.pt",
                 device: str = "cpu"):
        torch.set_num_threads(1)
        self.device = torch.device(device)
        self.weights_path = str(weights_path)
        self.net = PolicyNet().to(self.device)
        state = torch.load(self.weights_path, map_location=self.device,
                           weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self.net.load_state_dict(state)
        self.net.eval()
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(0)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._generator.manual_seed(int(seed))

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32,
                            device=self.device).unsqueeze(0)
        logits = self.net(x).squeeze(0)
        if greedy:
            return int(logits.argmax(dim=-1).item())
        probs = torch.softmax(logits / TEMPERATURE, dim=-1)
        action = torch.multinomial(probs, num_samples=1,
                                   generator=self._generator)
        return int(action.item())