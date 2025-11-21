import torch
from myagent.dueling_dqn import DuelingDQN   # tu archivo donde definiste la red

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DuelingDQN(num_actions).to(DEVICE)
model.load_state_dict(torch.load("galaxian_dqn_final.pth", map_location=DEVICE))
model.eval()

print("Modelo cargado correctamente.")
