import numpy as np
from simulador_2d import Turtlebot2D


def controlador_classico(robot):
    goal = robot.goals[robot.goal_index]

    dx = goal[0] - robot.x
    dy = goal[1] - robot.y

    distancia = np.hypot(dx, dy)
    angulo = np.arctan2(dy, dx) - robot.theta

    angulo = np.arctan2(np.sin(angulo), np.cos(angulo))

    # Controle proporcional de orientação
    omega = 1.5 * angulo

    # Reduz velocidade durante grandes rotações
    v = 0.5 * min(1.0, distancia)
    v *= max(0.0, np.cos(angulo))

    # Converte velocidades para ações normalizadas
    acao = np.array([
        v / 0.65,
        omega / 0.9
    ])

    return np.clip(acao, -1.0, 1.0)


robot = Turtlebot2D()

print("Iniciando controlador clássico...")

while not robot.done:
    acao = controlador_classico(robot)
    _, done = robot.step(acao)

    if robot.steps % 50 == 0 or done:
        print(
            f"Passo {robot.steps:3d} | "
            f"Posição=({robot.x:.2f}, {robot.y:.2f}) | "
            f"Waypoint={robot.goal_index}/{len(robot.goals)}"
        )

print("\nResultado:")
print("Waypoints alcançados:", robot.goal_index)
print("Total de waypoints:", len(robot.goals))
print("Passos executados:", robot.steps)
print("Episódio concluído:", robot.done)
