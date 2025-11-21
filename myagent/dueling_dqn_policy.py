import torch
import numpy as np
from myagent.dueling_dqn import DuelingDQN
from myagent.preprocessing import preprocess_frame, stack_frames
from myagent.device import DEVICE
import gymnasium as gym


class DuelingDQNPolicy:
    def __init__(self, model_path: str):
        self.algorith_name = "DuelingDQN"
        # Crear env solo para obtener acciones
        env = gym.make("ALE/Galaxian-v5")
        num_actions = env.action_space.n
        env.close()

        # Crear red y cargar pesos
        self.model = DuelingDQN(num_actions).to(DEVICE)
        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.eval()

        self.state = None

    def reset(self):
        self.state = None

    def __call__(self, obs, info=None):
        # Preprocesar y stackear frames
        frame = preprocess_frame(obs)
        self.state = stack_frames(frame, self.state)

        # Convertir a tensor
        state_t = torch.tensor(
            self.state, device=DEVICE, dtype=torch.float32
        ).unsqueeze(0)

        # Inferencia
        with torch.no_grad():
            q_values = self.model(state_t)
            action = q_values.argmax(dim=1).item()

        return action
