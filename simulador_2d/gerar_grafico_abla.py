import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

pasta = Path("graficos")
pasta.mkdir(exist_ok=True)

# PPO original: extrair somente a trajetória ZigueZague
original = {}

with open("resultados_fatorial.csv", newline="", encoding="utf-8") as f:
    for linha in csv.DictReader(f):
        if (
            linha["trajetoria"] == "ZigueZague"
            and linha["controlador"] == "PPO"
        ):
            original[linha["cenario"]] = {
                "sucesso": int(linha["sucesso"]),
                "distancia": float(linha["distancia_m"]),
            }

# PPO variante
variante = {}

with open("resultados_ppo_variante.csv", newline="", encoding="utf-8") as f:
    for linha in csv.DictReader(f):
        variante[linha["cenario"]] = {
            "sucesso": int(linha["sucesso"]),
            "distancia": float(linha["distancia_m"]),
        }

cenarios = ["C1", "C2", "C3", "C4", "C5"]

dist_original = [original[c]["distancia"] for c in cenarios]
dist_variante = [variante[c]["distancia"] for c in cenarios]

sucesso_original = 100 * np.mean(
    [original[c]["sucesso"] for c in cenarios]
)
sucesso_variante = 100 * np.mean(
    [variante[c]["sucesso"] for c in cenarios]
)

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12, 5)
)

# Distância por cenário
x = np.arange(len(cenarios))
largura = 0.36

ax1.bar(
    x - largura / 2,
    dist_original,
    largura,
    label="PPO original",
    color="royalblue",
    edgecolor="black"
)

ax1.bar(
    x + largura / 2,
    dist_variante,
    largura,
    label="PPO variante",
    color="darkorange",
    edgecolor="black"
)

ax1.set_title("Distância percorrida por cenário")
ax1.set_xlabel("Condição inicial")
ax1.set_ylabel("Distância (m)")
ax1.set_xticks(x)
ax1.set_xticklabels(cenarios)
ax1.legend()
ax1.grid(axis="y", linestyle="--", alpha=0.4)

# Identificar a falha do PPO original em C3
ax1.annotate(
    "Falha",
    xy=(2 - largura / 2, dist_original[2]),
    xytext=(2 - largura / 2, dist_original[2] + 2),
    ha="center",
    arrowprops={"arrowstyle": "->"}
)

# Taxa de sucesso
nomes = ["PPO original", "PPO variante"]
taxas = [sucesso_original, sucesso_variante]

barras = ax2.bar(
    nomes,
    taxas,
    color=["royalblue", "darkorange"],
    edgecolor="black",
    width=0.55
)

ax2.set_title("Taxa de sucesso")
ax2.set_ylabel("Sucesso (%)")
ax2.set_ylim(0, 110)
ax2.grid(axis="y", linestyle="--", alpha=0.4)

for barra, taxa in zip(barras, taxas):
    ax2.text(
        barra.get_x() + barra.get_width() / 2,
        taxa + 2,
        f"{taxa:.0f}%",
        ha="center"
    )

fig.suptitle(
    "Ablação da observação PPO — trajetória ZigueZague"
)

fig.tight_layout()
fig.savefig(
    pasta / "ablation_ppo.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Figura gerada:", pasta / "ablation_ppo.png")
print(f"Sucesso PPO original: {sucesso_original:.1f}%")
print(f"Sucesso PPO variante: {sucesso_variante:.1f}%")
