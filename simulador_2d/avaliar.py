import csv
import time
import torch
import numpy as np

from simulador_2d import Turtlebot2D
from testar_ppo import PoliticaPPO


ARQUIVO_MODELO = (
    "../modelos_ppo/navbench_models/"
    "Turtlebot2_GoThroughPositions_skrl/"
    "checkpoints/best_agent.pt"
)

TRAJETORIAS = {
    "L": [
        (2.0, 0.0),
        (2.0, 2.0),
        (3.0, 2.0),
    ],
    "U": [
        (0.0, 2.0),
        (2.0, 2.0),
        (2.0, 0.0),
    ],
    "ZigueZague": [
        (2.0, 1.0),
        (0.0, 2.0),
        (2.0, 3.0),
    ],
}

CENARIOS = [
    ("C1", (0.0, 0.0, 0.0)),
    ("C2", (0.5, 0.0, 0.0)),
    ("C3", (0.0, 0.5, 0.0)),
    ("C4", (1.0, 1.0, 0.0)),
    ("C5", (1.0, 1.0, 0.5)),
]


def controlador_classico(robot):
    goal = robot.goals[robot.goal_index]

    dx = goal[0] - robot.x
    dy = goal[1] - robot.y

    distancia = np.hypot(dx, dy)

    angulo = np.arctan2(dy, dx) - robot.theta
    angulo = np.arctan2(
        np.sin(angulo),
        np.cos(angulo)
    )

    omega = 1.5 * angulo

    v = 0.5 * min(1.0, distancia)
    v *= max(0.0, np.cos(angulo))

    return np.clip(
        [v / 0.65, omega / 0.9],
        -1.0,
        1.0
    )


# Carregamento do modelo PPO
checkpoint = torch.load(
    ARQUIVO_MODELO,
    map_location="cpu",
    weights_only=True
)

politica = PoliticaPPO()
politica.load_state_dict(checkpoint["policy"])
politica.eval()

normalizador = checkpoint["state_preprocessor"]

media = normalizador["running_mean"].float()
variancia = normalizador["running_variance"].float()


def controlador_ppo(robot):
    obs = torch.tensor(
        robot.observation()
    ).unsqueeze(0)

    obs_norm = torch.clamp(
        (obs - media) / (torch.sqrt(variancia) + 1e-8),
        -5.0,
        5.0
    )

    with torch.no_grad():
        acao = politica(obs_norm).squeeze(0).numpy()

    return acao


def executar(nome, controlador, trajetoria, cenario, pose, goals):
    robot = Turtlebot2D()

    robot.reset(
        goals,
        initial_pose=pose
    )

    distancia_percorrida = 0.0

    x_anterior = robot.x
    y_anterior = robot.y

    inicio = time.perf_counter()

    while not robot.done:
        acao = controlador(robot)
        robot.step(acao)

        distancia_percorrida += np.hypot(
            robot.x - x_anterior,
            robot.y - y_anterior
        )

        x_anterior = robot.x
        y_anterior = robot.y

    tempo_execucao = time.perf_counter() - inicio

    sucesso = robot.goal_index >= len(goals)

    ultimo_goal = robot.goals[-1]

    erro_final = np.hypot(
        robot.x - ultimo_goal[0],
        robot.y - ultimo_goal[1]
    )

    return {
        "trajetoria": trajetoria,
        "cenario": cenario,
        "pose_inicial": str(pose),
        "controlador": nome,
        "sucesso": int(sucesso),
        "waypoints": robot.goal_index,
        "total_waypoints": len(goals),
        "passos": robot.steps,
        "tempo_simulado_s": robot.steps * robot.dt,
        "distancia_m": distancia_percorrida,
        "erro_final_m": erro_final,
        "tempo_execucao_s": tempo_execucao,
    }


# Execução dos experimentos
resultados = []

total = (
    len(TRAJETORIAS)
    * len(CENARIOS)
    * 2
)

contador = 0

for nome_trajetoria, goals in TRAJETORIAS.items():

    for cenario, pose in CENARIOS:

        print("\n" + "=" * 55)
        print(
            f"Trajetória: {nome_trajetoria} | "
            f"Cenário: {cenario} | Pose: {pose}"
        )
        print("=" * 55)

        for nome, controlador in [
            ("PPO", controlador_ppo),
            ("Classico", controlador_classico),
        ]:

            resultado = executar(
                nome,
                controlador,
                nome_trajetoria,
                cenario,
                pose,
                goals
            )

            resultados.append(resultado)
            contador += 1

            print(
                f"[{contador}/{total}] {nome}: "
                f"sucesso={resultado['sucesso']} | "
                f"waypoints={resultado['waypoints']}/3 | "
                f"passos={resultado['passos']} | "
                f"distância={resultado['distancia_m']:.3f} m | "
                f"erro={resultado['erro_final_m']:.3f} m"
            )


# Salvar resultados individuais
arquivo_dados = "resultados_fatorial.csv"

with open(arquivo_dados, "w", newline="") as arquivo:
    campos = resultados[0].keys()

    escritor = csv.DictWriter(
        arquivo,
        fieldnames=campos
    )

    escritor.writeheader()
    escritor.writerows(resultados)


# Calcular estatísticas por trajetória e controlador
arquivo_resumo = "resumo_fatorial.csv"

campos_metricas = [
    "sucesso",
    "passos",
    "tempo_simulado_s",
    "distancia_m",
    "erro_final_m",
]

grupos = {}

for resultado in resultados:
    chave = (
        resultado["trajetoria"],
        resultado["controlador"]
    )

    grupos.setdefault(chave, []).append(resultado)


resumos = []

for (trajetoria, controlador), grupo in grupos.items():

    resumo = {
        "trajetoria": trajetoria,
        "controlador": controlador,
        "repeticoes": len(grupo),
    }

    for metrica in campos_metricas:
        valores = np.array(
            [r[metrica] for r in grupo],
            dtype=float
        )

        resumo[f"{metrica}_media"] = np.mean(valores)

        # Desvio-padrão amostral
        resumo[f"{metrica}_dp"] = (
            np.std(valores, ddof=1)
            if len(valores) > 1
            else 0.0
        )

    resumos.append(resumo)


with open(arquivo_resumo, "w", newline="") as arquivo:
    campos = resumos[0].keys()

    escritor = csv.DictWriter(
        arquivo,
        fieldnames=campos
    )

    escritor.writeheader()
    escritor.writerows(resumos)


# Apresentar resumo
print("\n" + "=" * 65)
print("RESUMO DOS EXPERIMENTOS")
print("=" * 65)

for resumo in resumos:
    print(
        f"\n{resumo['trajetoria']} | "
        f"{resumo['controlador']}"
    )

    print(
        f"Sucesso: "
        f"{resumo['sucesso_media'] * 100:.1f}%"
    )

    print(
        f"Passos: "
        f"{resumo['passos_media']:.2f} "
        f"+/- {resumo['passos_dp']:.2f}"
    )

    print(
        f"Distância: "
        f"{resumo['distancia_m_media']:.3f} "
        f"+/- {resumo['distancia_m_dp']:.3f} m"
    )

    print(
        f"Erro final: "
        f"{resumo['erro_final_m_media']:.3f} "
        f"+/- {resumo['erro_final_m_dp']:.3f} m"
    )


print("\n" + "=" * 65)
print("AVALIAÇÃO CONCLUÍDA")
print("Execuções:", len(resultados))
print("Dados individuais:", arquivo_dados)
print("Resumo estatístico:", arquivo_resumo)
print("Resultados anteriores preservados.")
print("=" * 65)
