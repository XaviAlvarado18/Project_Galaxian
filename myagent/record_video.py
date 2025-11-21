import torch
import gymnasium as gym
import numpy as np
from dueling_dqn import DuelingDQN
from preprocessing import preprocess_frame, stack_frames

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ============================
# 1. Cargar modelo
# ============================

env = gym.make("ALE/Galaxian-v5")
num_actions = env.action_space.n
env.close()

model = DuelingDQN(num_actions).to(DEVICE)
model.load_state_dict(torch.load("./models/galaxian_dqn_final.pth", map_location=DEVICE))
model.eval()
print("Modelo cargado correctamente.")

# ============================
# 2. Crear env para grabar video
# ============================

env = gym.make(
    "ALE/Galaxian-v5",
    render_mode="rgb_array"     # necesario para video
)

from gymnasium.wrappers import RecordVideo
env = RecordVideo(env, video_folder="./videos", name_prefix="galaxian_agent")

# ============================
# 3. Ejecutar episodio
# ============================

obs, info = env.reset()
frame = preprocess_frame(obs)
state = stack_frames(frame, None)

done = False
total_reward = 0

while not done:
    # Convertir estado a tensor
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        q_values = model(state_t)
        action = int(q_values.argmax(dim=1).item())

    next_obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    total_reward += reward

    next_frame = preprocess_frame(next_obs)
    state = stack_frames(next_frame, state)

env.close()

print("Video generado en la carpeta ./videos/")
print("Recompensa total del episodio:", total_reward)
