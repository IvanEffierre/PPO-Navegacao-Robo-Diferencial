import torch
import torch.nn as nn


class PoliticaPPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_container = nn.Sequential(
            nn.Linear(11, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Linear(32, 2),
        )
        self.log_std_parameter = nn.Parameter(torch.zeros(2))

    def forward(self, obs):
        return torch.tanh(self.net_container(obs))


class InferenciaPPO:
    def __init__(self, arquivo):
        self.device = torch.device("cpu")

        checkpoint = torch.load(
            arquivo, map_location=self.device, weights_only=True
        )

        self.politica = PoliticaPPO().to(self.device)
        self.politica.load_state_dict(checkpoint["policy"])
        self.politica.eval()

        scaler = checkpoint["state_preprocessor"]
        self.media = scaler["running_mean"].float()
        self.variancia = scaler["running_variance"].float()

    def normalizar(self, obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        return torch.clamp(
            (obs - self.media) / (torch.sqrt(self.variancia) + 1e-8),
            -5.0, 5.0
        )

    @torch.no_grad()
    def agir(self, obs, deterministica=False):
        obs = self.normalizar(obs)

        media = self.politica(obs)
        log_std = torch.clamp(
            self.politica.log_std_parameter, -20.0, 2.0
        )
        desvio = log_std.exp()

        if deterministica:
            acao = media
        else:
            distribuicao = torch.distributions.Normal(media, desvio)
            acao = distribuicao.rsample()

        return torch.clamp(acao, -1.0, 1.0)


if __name__ == "__main__":
    arquivo = (
        "../modelos_ppo/navbench_models/"
        "Turtlebot2_GoThroughPositions_skrl/"
        "checkpoints/best_agent.pt"
    )

    agente = InferenciaPPO(arquivo)

    observacao = [
        0, 0, 0,
        2, 1, 0,
        2.828427, 0.707107, 0.707107,
        0, 0
    ]

    print("Observação normalizada:")
    print(agente.normalizar(observacao))

    print("\nAção determinística:")
    print(agente.agir(observacao, deterministica=True))

    torch.manual_seed(3)
    print("\nAção estocástica:")
    print(agente.agir(observacao))
