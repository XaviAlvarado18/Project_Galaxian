# play.py
"""
CC3104 – Reinforcement Learning
Laboratorio #10 – Interfaz del Proyecto Final
Función principal: record_episode(policy)
Nombre: Kristopher Javier Alvarado López
Carné: 21188
"""

from __future__ import annotations

import os
import glob
import shutil
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Any

try:
    # Python 3.9+
    from zoneinfo import ZoneInfo
    LOCAL_TZ = ZoneInfo("America/Guatemala")
except Exception:
    LOCAL_TZ = None  # fallback a hora local del sistema si no está disponible

import numpy as np
import gymnasium as gym
from gymnasium.wrappers import RecordVideo


# ===============================================================
# EDITA TU CORREO AQUÍ (se usa solo para nombrar el archivo)
# ===============================================================
STUDENT_EMAIL = "alv21188@uvg.edu.gt"


@dataclass
class EpisodeResult:
    score: int
    steps: int
    video_path: str
    action_meanings: list[str]


def _call_policy(policy: Callable, obs: np.ndarray, info: dict[str, Any]) -> int:
    """
    Llama a la política con la firma más flexible posible.
    - Primero intenta policy(obs, info)
    - Si falla, intenta policy(obs)
    """
    try:
        return int(policy(obs, info))
    except TypeError:
        return int(policy(obs))


def record_episode(policy: Callable, seed: int | None = None, max_steps: int | None = None) -> str:
    """
    Ejecuta un episodio en ALE/Galaxian-v5, lo graba a MP4 y renombra el archivo
    con el formato <correo>_<YYYYMMDDHHMM>_<score>.mp4

    Parámetros
    ----------
    policy : Callable
        Función de política que recibe observation (np.ndarray) y opcionalmente info, y retorna una acción (int).
    seed : int | None
        Semilla opcional para reproducibilidad.
    max_steps : int | None
        Límite duro de pasos para cortar episodios muy largos (opcional).

    Returns
    -------
    str : ruta del archivo MP4 generado (nombre final con el formato requerido).
    """
    # Validación de correo -> usamos la parte antes del '@' para el nombre, como en el ejemplo.
    local_part = STUDENT_EMAIL.split("@")[0] if "@" in STUDENT_EMAIL else STUDENT_EMAIL

    # --- Preparar entorno y wrapper de video ---
    video_tmp_dir = "./_galaxian_videos_tmp"
    os.makedirs(video_tmp_dir, exist_ok=True)

    # render_mode="rgb_array" es necesario para RecordVideo
    env = gym.make("ALE/Galaxian-v5", render_mode="rgb_array")
    # name_prefix sólo afecta el nombre intermedio; lo renombraremos después.
    env = RecordVideo(
        env,
        video_folder=video_tmp_dir,
        name_prefix="galaxian",
        episode_trigger=lambda ep: True,  # grabar todos los episodios
    )

    # Reset episodio
    obs, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0

    # (Opcional) algunas políticas tienen estado interno
    if hasattr(policy, "reset") and callable(policy.reset):
        try:
            policy.reset()
        except Exception:
            pass

    # Registrar acciones disponibles (para depuración/documentación)
    try:
        action_meanings = list(env.unwrapped.get_action_meanings())
    except Exception:
        action_meanings = []

    terminated = False
    truncated = False

    while not (terminated or truncated):
        # Elegir acción
        action = _call_policy(policy, obs, info)

        # Asegurar que la acción esté en el espacio de acciones
        if hasattr(env, "action_space") and not env.action_space.contains(action):
            # fallback seguro: NOOP si acción inválida
            action = 0

        # Paso del entorno
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1

        if max_steps is not None and steps >= max_steps:
            truncated = True

    env.close()

    # --- Encontrar el MP4 generado por RecordVideo y renombrarlo ---
    mp4_candidates = sorted(glob.glob(os.path.join(video_tmp_dir, "*.mp4")), key=os.path.getmtime)
    if not mp4_candidates:
        raise RuntimeError("No se encontró ningún MP4 grabado. Verifica dependencias de video (imageio-ffmpeg).")

    last_mp4 = mp4_candidates[-1]

    # Timestamp en zona horaria de Guatemala, como en el ejemplo: YYYYMMDDHHMM
    now = datetime.now(LOCAL_TZ) if LOCAL_TZ is not None else datetime.now()
    timestamp_str = now.strftime("%Y%m%d%H%M")

    # Score entero (Atari retorna recompensas enteras)
    score_int = int(total_reward)

    policy = getattr(policy, "algorithm_name", "DuelingDQN")

    video_output_dir = os.path.join("videos", policy)
    os.makedirs(video_output_dir, exist_ok=True)


    final_name = f"{local_part}_{timestamp_str}_{policy}.mp4"
    final_path = os.path.join(video_output_dir, final_name)


    # Mover/renombrar
    shutil.move(last_mp4, final_path)

    # Limpieza opcional del directorio temporal (dejamos metadatos por si se necesita)
    # Puedes descomentar para borrar todo:
    # import shutil as _shutil
    # _shutil.rmtree(video_tmp_dir, ignore_errors=True)

    # Información útil (no obligatorio devolverla)
    _ = EpisodeResult(
        score=score_int,
        steps=steps,
        video_path=final_path,
        action_meanings=action_meanings,
    )

    return final_path


# ---------------------------------------------------------------
# Ejemplo de uso directo: política aleatoria
#   python play.py
# Generará un archivo como: tu_usuario_202510191230_910.mp4
# ---------------------------------------------------------------
if __name__ == "__main__":
    class RandomPolicy:
        def __init__(self, action_space):
            self.action_space = action_space
        def __call__(self, obs, info=None):
            return self.action_space.sample()
        def reset(self):  # opcional
            pass

    env_probe = gym.make("ALE/Galaxian-v5", render_mode="rgb_array")
    rand_pi = RandomPolicy(env_probe.action_space)
    env_probe.close()

    # IMPORTANTE: actualiza STUDENT_EMAIL arriba antes de correr.
    out = record_episode(rand_pi)
    print(f"Video guardado en: {out}")
