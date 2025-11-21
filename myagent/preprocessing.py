import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional

def preprocess_frame(obs: np.ndarray) -> np.ndarray:
    """
    Preprocesamiento EXACTAMENTE igual al del entrenamiento.
    Convierte RGB -> gris 84x84 usando PyTorch.
    """
    frame = torch.from_numpy(obs).float()          # (H, W, 3)
    frame = frame.mean(dim=2)                      # gris (H, W)
    frame = frame.unsqueeze(0).unsqueeze(0)        # (1, 1, H, W)

    frame = F.interpolate(
        frame,
        size=(84, 84),
        mode="bilinear",
        align_corners=False
    )

    frame = frame.squeeze(0).squeeze(0)            # (84, 84)
    frame = frame.clamp(0, 255).byte().numpy()

    return frame


def stack_frames(frame: np.ndarray, stacked_frames: Optional[np.ndarray]) -> np.ndarray:
    """
    Crea el stack de 4 frames.
    """
    if stacked_frames is None:
        stacked = np.stack([frame] * 4, axis=0)
    else:
        stacked = np.concatenate([stacked_frames[1:], frame[None, ...]], axis=0)
    return stacked
