import csv
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

with open("resumo_fatorial.csv", newline="", encoding="utf-8") as f:
    dados = list(csv.DictReader(f))

pasta = Path("graficos")
pasta.mkdir(exist_ok=True)

trajetorias = ["L", "U", "ZigueZague"]
controladores = ["PPO", "Classico"]
cores = {"PPO": "royalblue", "Classico": "darkorange"}

def valor(t, c, coluna):
    for linha in dados:
        if linha["trajetoria"] == t and linha["controlador"] == c:
            return float(linha[coluna])
    raise ValueError(f"Dado não encontrado: {t}, {c}, {coluna}")

def grafico(metrica, titulo, eixo, arquivo):
    x = np.arange(len(trajetorias))
    largura = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))

    for i, c in enumerate(controladores):
        medias = [valor(t, c, metrica + "_media") for t in trajetorias]
        desvios = [valor(t, c, metrica + "_dp") for t in trajetorias]

        ax.bar(
            x + (i - 0.5) * largura,
            medias,
            largura,
            yerr=desvios,
            capsize=5,
            label=c,
            color=cores[c],
            edgecolor="black"
        )

    ax.set_title(titulo)
    ax.set_xlabel("Trajetória")
    ax.set_ylabel(eixo)
    ax.set_xticks(x)
    ax.set_xticklabels(["L", "U", "Zigue-zague"])
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(pasta / arquivo, dpi=300)
    plt.close(fig)

# Taxa de sucesso
x = np.arange(len(trajetorias))
largura = 0.35
fig, ax = plt.subplots(figsize=(9, 5))

for i, c in enumerate(controladores):
    valores = [valor(t, c, "sucesso_media") * 100 for t in trajetorias]
    ax.bar(
        x + (i - 0.5) * largura,
        valores,
        largura,
        label=c,
        color=cores[c],
        edgecolor="black"
    )

ax.set_title("Taxa de sucesso por trajetória")
ax.set_xlabel("Trajetória")
ax.set_ylabel("Sucesso (%)")
ax.set_ylim(0, 110)
ax.set_xticks(x)
ax.set_xticklabels(["L", "U", "Zigue-zague"])
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()
fig.savefig(pasta / "taxa_sucesso.png", dpi=300)
plt.close(fig)

grafico("distancia_m", "Distância percorrida por trajetória",
        "Distância (m)", "distancia.png")

grafico("passos", "Número de passos por trajetória",
        "Passos", "passos.png")

print("Gráficos gerados:")
for arquivo in sorted(pasta.glob("*.png")):
    print(arquivo)
