import torch
import torch.nn as nn

class PoliticaPPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_container = nn.Sequential(
            nn.Linear(11, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
            nn.Linear(64, 32), nn.ELU(),
            nn.Linear(32, 2),
        )
        self.log_std_parameter = nn.Parameter(torch.zeros(2))

    def forward(self, obs):
        return torch.tanh(self.net_container(obs))


arquivo = "../modelos_ppo/navbench_models/Turtlebot2_GoThroughPositions_skrl/checkpoints/best_agent.pt"

checkpoint = torch.load(arquivo, map_location="cpu", weights_only=True)

politica = PoliticaPPO()
politica.load_state_dict(checkpoint["policy"])
politica.eval()

normalizador = checkpoint["state_preprocessor"]
media = normalizador["running_mean"].float()
variancia = normalizador["running_variance"].float()

obs = torch.tensor([[
    0., 0., 0., 2., 1., 0.,
    2.828427, 0.707107, 0.707107,
    0., 0.
]])

obs_normalizada = torch.clamp(
    (obs - media) / (torch.sqrt(variancia) + 1e-8),
    -5.0, 5.0
)

with torch.no_grad():
    acao_media = politica(obs_normalizada)

print("Observação normalizada:", obs_normalizada)
print("Média das ações:", acao_media)
print("Desvio padrão:", politica.log_std_parameter.exp())
print("Dimensão:", tuple(acao_media.shape))
