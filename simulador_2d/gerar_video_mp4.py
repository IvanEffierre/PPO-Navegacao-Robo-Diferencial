import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from simulador_2d import Turtlebot2D
from testar_ppo import PoliticaPPO

ARQUIVO = "../modelos_ppo/navbench_models/Turtlebot2_GoThroughPositions_skrl/checkpoints/best_agent.pt"

GOALS = [(2, 1), (0, 2), (2, 3)]
POSE = (0.0, 0.5, 0.0)

checkpoint = torch.load(
    ARQUIVO, map_location="cpu", weights_only=True
)

politica = PoliticaPPO()
politica.load_state_dict(checkpoint["policy"])
politica.eval()

normalizador = checkpoint["state_preprocessor"]
media = normalizador["running_mean"].float()
variancia = normalizador["running_variance"].float()


def acao_ppo(robot, variante=False):
    obs_array = robot.observation().copy()

    if variante:
        obs_array[6:9] = [0.0, 1.0, 0.0]

    obs = torch.tensor(obs_array).unsqueeze(0)
    obs_norm = torch.clamp(
        (obs - media) / (torch.sqrt(variancia) + 1e-8),
        -5.0, 5.0
    )

    with torch.no_grad():
        return politica(obs_norm).squeeze(0).numpy()


def acao_classica(robot):
    goal = robot.goals[robot.goal_index]

    dx = goal[0] - robot.x
    dy = goal[1] - robot.y

    distancia = np.hypot(dx, dy)
    angulo = np.arctan2(dy, dx) - robot.theta
    angulo = np.arctan2(np.sin(angulo), np.cos(angulo))

    omega = 1.5 * angulo
    v = 0.5 * min(1.0, distancia)
    v *= max(0.0, np.cos(angulo))

    return np.clip(
        np.array([v / 0.65, omega / 0.9]),
        -1, 1
    )


def simular(tipo):
    robot = Turtlebot2D()
    robot.reset(GOALS, initial_pose=POSE)

    pontos = [[robot.x, robot.y, robot.theta]]
    distancia = 0.0

    while not robot.done:
        x_ant, y_ant = robot.x, robot.y

        if tipo == "original":
            acao = acao_ppo(robot, variante=False)
        elif tipo == "variante":
            acao = acao_ppo(robot, variante=True)
        else:
            acao = acao_classica(robot)

        robot.step(acao)

        distancia += np.hypot(
            robot.x - x_ant,
            robot.y - y_ant
        )

        pontos.append([robot.x, robot.y, robot.theta])

    return {
        "pontos": np.array(pontos),
        "sucesso": robot.goal_index == len(GOALS),
        "passos": robot.steps,
        "distancia": distancia,
    }


resultados = {
    "PPO original": simular("original"),
    "PPO variante": simular("variante"),
    "Clássico": simular("classico"),
}

for nome, r in resultados.items():
    print(
        f"{nome}: sucesso={r['sucesso']} | "
        f"passos={r['passos']} | "
        f"distância={r['distancia']:.2f} m"
    )

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle(
    "Navegação Turtlebot2 — Comparação de controladores",
    fontsize=15
)

titulos = list(resultados.keys())
linhas = []
robos = []
textos = []

for ax, nome in zip(axes, titulos):
    r = resultados[nome]
    pontos = r["pontos"]

    ax.set_xlim(-0.7, 3.2)
    ax.set_ylim(-0.7, 3.8)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        f"{nome}\n"
        f"Sucesso: {'Sim' if r['sucesso'] else 'Não'} | "
        f"{r['passos']} passos"
    )
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")

    for i, (gx, gy) in enumerate(GOALS):
        ax.scatter(gx, gy, marker="*", s=180)
        ax.text(gx + 0.08, gy + 0.08, f"G{i+1}")

    linha, = ax.plot([], [], linewidth=2)
    linhas.append(linha)

    x, y, theta = pontos[0]
    robo = Polygon(
        [
            [x + 0.16, y],
            [x - 0.10, y + 0.09],
            [x - 0.10, y - 0.09],
        ],
        closed=True,
        fill=False,
        linewidth=2
    )
    ax.add_patch(robo)
    robos.append(robo)

    texto = ax.text(
        0.03, 0.97, "",
        transform=ax.transAxes,
        va="top"
    )
    textos.append(texto)


def atualizar(frame):
    for i, nome in enumerate(titulos):
        r = resultados[nome]
        pontos = r["pontos"]

        indice = min(frame, len(pontos) - 1)
        trecho = pontos[:indice + 1]

        linhas[i].set_data(trecho[:, 0], trecho[:, 1])

        x, y, theta = pontos[indice]

        forma = np.array([
            [0.16, 0.0],
            [-0.10, 0.09],
            [-0.10, -0.09],
        ])

        rotacao = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ])

        vertices = forma @ rotacao.T + [x, y]
        robos[i].set_xy(vertices)

        textos[i].set_text(
            f"Passo: {indice}\n"
            f"Posição: ({x:.2f}, {y:.2f})"
        )

    return linhas + robos + textos


total_frames = max(
    len(r["pontos"]) for r in resultados.values()
)

animacao = FuncAnimation(
    fig,
    atualizar,
    frames=total_frames,
    interval=50,
    blit=False
)

plt.tight_layout()
from matplotlib.animation import FFMpegWriter

animacao.save(
    "comparacao_turtlebot.mp4",
    writer=FFMpegWriter(
        fps=20,
        codec="libx264",
        bitrate=1800,
        extra_args=["-pix_fmt", "yuv420p"]
    ),
    dpi=120
)

print("\nVídeo salvo: comparacao_turtlebot.mp4")
