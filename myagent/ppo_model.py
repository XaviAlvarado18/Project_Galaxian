# ppo_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class PPOActorCritic(nn.Module):
    """
    Red con arquitectura compartida para Actor y Critic.
    """
    def __init__(self, num_actions: int):
        super().__init__()

        # Backbone convolucional (stack de 4 frames)
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        # Dimensiones finales del conv (84×84 → 7×7 → 3136)
        self.fc_input_dim = 7 * 7 * 64

        # Actor (policy)
        self.actor = nn.Sequential(
            nn.Linear(self.fc_input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )

        # Critic (value)
        self.critic = nn.Sequential(
            nn.Linear(self.fc_input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor):
        x = x / 255.0
        features = self.conv(x)
        features = features.view(features.size(0), -1)

        action_logits = self.actor(features)
        value = self.critic(features)

        return action_logits, value

    def get_action_and_value(self, x: torch.Tensor, action=None):
        """
        Devuelve acción, log_prob, entropía y valor del estado.
        """
        logits, value = self.forward(x)
        probs = Categorical(logits=logits)

        if action is None:
            action = probs.sample()

        return (
            action,
            probs.log_prob(action),
            probs.entropy(),
            value.squeeze(-1)
        )

    def get_value(self, x: torch.Tensor):
        """Solo obtiene el valor del estado."""
        x = x / 255.0
        features = self.conv(x)
        features = features.view(features.size(0), -1)
        return self.critic(features).squeeze(-1)
