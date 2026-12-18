import torch
import numpy as np
import csv

from simulador_2d import Turtlebot2D
from testar_ppo import PoliticaPPO

arquivo = "../modelos_ppo/navbench_models/Turtlebot2_GoThroughPositions_skrl/checkpoints/best_agent.pt"

checkpoint = torch.load(
    arquivo, map_location="cpu", weights_only=True
)

politica = PoliticaPPO()
politica.load_state_dict(checkpoint["policy"])
politica.eval()

normalizador = checkpoint["state_preprocessor"]
media = normalizador["running_mean"].float()
variancia = normalizador["running_variance"].float()

goals = [(2, 1), (0, 2), (2, 3)]
robot = Turtlebot2D()
robot.reset(goals, initial_pose=(0.0, 0.5, 0.0))

registros = []

print("PPO VARIANTE - Próximo waypoint zerado")

while not robot.done:
    obs_array = robot.observation().copy()
    obs_array[6:9] = [0.0, 1.0, 0.0]

    obs = torch.tensor(obs_array).unsqueeze(0)
    obs_norm = torch.clamp(
        (obs - media) / (torch.sqrt(variancia) + 1e-8),
        -5.0, 5.0
    )

    with torch.no_grad():
        acao = politica(obs_norm).squeeze(0).numpy()

    goal = robot.goals[robot.goal_index]
    distancia = np.hypot(
        goal[0] - robot.x,
        goal[1] - robot.y
    )

    registros.append({
        "passo": robot.steps,
        "x": robot.x,
        "y": robot.y,
        "theta": robot.theta,
        "waypoint": robot.goal_index,
        "distancia_waypoint": distancia,
        "acao_v": float(acao[0]),
        "acao_omega": float(acao[1]),
    })

    robot.step(acao)

    if robot.steps % 25 == 0 or robot.done:
        print(
            f"Passo {robot.steps} | "
            f"Posição=({robot.x:.2f}, {robot.y:.2f}) | "
            f"Waypoint={robot.goal_index}/3"
        )

with open("resultado_ppo_variante_c3.csv", "w", newline="", encoding="utf-8") as f:
    escritor = csv.DictWriter(f, fieldnames=registros[0].keys())
    escritor.writeheader()
    escritor.writerows(registros)

print("\nResultado:")
print("Waypoints alcançados:", robot.goal_index)
print("Passos executados:", robot.steps)
print("Sucesso:", robot.goal_index == len(robot.goals))
print("CSV salvo: resultado_ppo_variante_c3.csv")
