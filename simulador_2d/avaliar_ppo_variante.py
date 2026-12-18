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

cenarios = [
    ("C1", (0, 0, 0)),
    ("C2", (0.5, 0, 0)),
    ("C3", (0, 0.5, 0)),
    ("C4", (1, 1, 0)),
    ("C5", (1, 1, 0.5)),
]

resultados = []

for nome, pose in cenarios:
    robot = Turtlebot2D()
    robot.reset(goals, initial_pose=pose)

    distancia_percorrida = 0.0
    x_anterior, y_anterior = robot.x, robot.y

    while not robot.done:
        obs_array = robot.observation().copy()

        # Variante: bloco do próximo waypoint zerado
        obs_array[6:9] = [0.0, 1.0, 0.0]

        obs = torch.tensor(obs_array).unsqueeze(0)
        obs_norm = torch.clamp(
            (obs - media) / (torch.sqrt(variancia) + 1e-8),
            -5.0, 5.0
        )

        with torch.no_grad():
            acao = politica(obs_norm).squeeze(0).numpy()

        robot.step(acao)

        distancia_percorrida += np.hypot(
            robot.x - x_anterior,
            robot.y - y_anterior
        )

        x_anterior, y_anterior = robot.x, robot.y

    sucesso = robot.goal_index == len(goals)

    resultados.append({
        "cenario": nome,
        "sucesso": int(sucesso),
        "waypoints": robot.goal_index,
        "passos": robot.steps,
        "distancia_m": distancia_percorrida,
        "x_final": robot.x,
        "y_final": robot.y,
    })

    print(
        f"{nome}: sucesso={sucesso} | "
        f"waypoints={robot.goal_index}/3 | "
        f"passos={robot.steps} | "
        f"distância={distancia_percorrida:.3f} m"
    )

with open(
    "resultados_ppo_variante.csv",
    "w", newline="", encoding="utf-8"
) as f:
    escritor = csv.DictWriter(
        f, fieldnames=resultados[0].keys()
    )
    escritor.writeheader()
    escritor.writerows(resultados)

print("\nTaxa de sucesso:",
      sum(r["sucesso"] for r in resultados), "/ 5")
print("CSV salvo: resultados_ppo_variante.csv")
