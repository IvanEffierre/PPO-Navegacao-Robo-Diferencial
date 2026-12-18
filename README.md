# Avaliação Experimental de Navegação com PPO para Robô Diferencial: Comparação por Simulador 2D

## 1. 🎯 Apresentação e Objetivo  

Este projeto apresenta uma extensão ``experimental`` do trabalho RoboRAN, baseada na avaliação de um checkpoint PPO (Proximal Policy Optimization) pré-treinado associado à tarefa Turtlebot2 GoThroughPositions.

O estudo investiga o comportamento da política em um simulador cinemático bidimensional independente, programado por **Valdivan Ramos,** comparando o seu desempenho com um controlador clássico e realiza uma análise de **ablação do bloco de observação** associado ao próximo waypoint, sendo parte do trabalho final para a disciplina ``ESP004 — SISTEMAS AUTÔNOMOS ROBÓTICOS, do Mestrado Profissional em Engenharia de Sistemas e Produtos - PPGESP.``

A avaliação contempla três trajetórias, cinco poses iniciais e métricas quantitativas de navegação. Também inclui uma variante experimental da política, obtida por alteração na representação da observação, mantendo os pesos pré-treinados.

Esta entrega **não constitui uma reprodução integral** do ambiente Isaac Lab, do framework RoboRAN, nem uma validação em robô físico. Os resultados devem ser interpretados considerando as condições e limitações do simulador implementado.

## 2. 📖 Organização do projeto

A entrega está organizada da seguinte forma:

```text
entrega_final/
├── artigo/
│   ├── artigo_pt.pdf
│   ├── artigo_en.pdf
│   └── arquivos LaTeX
├── dados/
│   └── resultados experimentais em CSV
├── figuras/
│   └── gráficos utilizados no artigo
├── modelos_ppo/
│   └── checkpoint e configurações do modelo
├── simulador_2d/
│   ├── avaliar.py
│   ├── avaliar_ppo_variante.py
│   ├── gerar_graficos.py
│   ├── gerar_grafico_abla.py
│   ├── gerar_video_mp4.py
│   └── demais arquivos do simulador e da inferência
├── slides/
│   └── Avaliação de uma Política PPO Pré-treinada(apresentação).pdf
├── video/
│   └── comparacao_turtlebot.mp4 + vídeo de bônus compilado
|   └── Vídeos Simulação.mp4
└── README.md
```

## 3. 🧪 Requisitos de execução

### 3.1. Tecnologias utilizadas


<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=matplotlib&logoColor=white" />
  <img src="https://img.shields.io/badge/ROS_2-22314E?style=for-the-badge&logo=ros&logoColor=white" />
  <img src="https://img.shields.io/badge/Gazebo-5A5A5A?style=for-the-badge&logo=gazebo&logoColor=white" />
  <img src="https://img.shields.io/badge/Pillow-13.0.0-3776AB?style=for-the-badge" />
<img src="https://img.shields.io/badge/FFmpeg-MP4_Video-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" />
<img src="https://img.shields.io/badge/Ubuntu-24.04_LTS-E95420?style=for-the-badge&logo=ubuntu&logoColor=white" />
</p>


### 3.2. Ambiente utilizado

O ambiente utilizado nos experimentos foi:

- Sistema operacional: Ubuntu 24.04 LTS
- Python: 3.12.3
- PyTorch: 2.15.0+cu132
- NumPy: 2.5.5
- Matplotlib: 3.11.2
- Pillow: 13.0.0
- FFmpeg: necessário para geração do vídeo MP4

### 3.3. Dependências e instalação

A execução dos experimentos requer Python, PyTorch e as bibliotecas utilizadas pelo simulador. A geração do vídeo também depende do FFmpeg.

A instalação do PyTorch pode variar conforme o sistema operacional, a versão do Python e o hardware. Recomenda-se consultar a página oficial para selecionar uma versão compatível:

[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

## 4. ▶️ Passo a passo para reprodução

### 4.1. Obtenção dos arquivos

Obtenha o pacote de entrega do projeto RoboRAN e extraia seu conteúdo em um diretório local. Tal artefato encontra-se no repositório oficial do projeto. Consulte-o!

Verifique se estão presentes os seguintes componentes:

- Scripts de avaliação e inferência.
- Simulador cinemático bidimensional.
- Checkpoint PPO pré-treinado.
- Arquivos de configuração do modelo.
- Diretórios de dados e resultados.

### 4.2. Criação do ambiente Python

Abra um terminal e entre no diretório raiz da entrega.

Crie um ambiente virtual:

```bash
python3 -m venv roboran-venv
```

Ative o ambiente:

```bash
source roboran-venv/bin/activate
```

Atualize o gerenciador de pacotes:

```bash
python -m pip install --upgrade pip
```

Instale as dependências básicas:

```bash
python -m pip install numpy matplotlib pillow torch
```

Caso a instalação do PyTorch apresente incompatibilidade com o sistema ou hardware, consulte a página oficial e instale uma versão adequada:

[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

Para gerar o vídeo MP4, instale o FFmpeg e verifique se ele está disponível no PATH:

```bash
ffmpeg -version
```

### 4.3. Execução da avaliação fatorial

Entre no diretório dos scripts:

```bash
cd simulador_2d
```

Execute a avaliação:

```bash
python avaliar.py
```

Este procedimento avalia a política PPO original e o controlador clássico nas três trajetórias e nas cinco poses iniciais definidas no experimento.

A avaliação considera:

- Trajetória L.
- Trajetória U.
- Trajetória ZigueZague.
- Cinco condições de pose inicial.
- Política PPO original.
- Controlador clássico de referência.

O conjunto da comparação contempla 15 combinações de trajetória e pose inicial por controlador, totalizando 30 execuções.

As métricas utilizadas incluem taxa de sucesso, número de passos, distância percorrida, erro final e tempo de simulação, conforme os registros produzidos pelos scripts.

### 4.4. Execução da variante experimental PPO

Ainda no diretório `simulador_2d`, execute:

```bash
python avaliar_ppo_variante.py
```

Este script avalia uma variante experimental da política PPO, modificando o bloco de observação associado ao próximo waypoint.

A variante utiliza os pesos pré-treinados, sem realizar novo treinamento PPO.

O objetivo desta avaliação é investigar a sensibilidade do comportamento da política à representação da observação.

### 4.5. Geração dos gráficos

Para gerar os gráficos da avaliação fatorial, execute:

```bash
python gerar_graficos.py
```

Para gerar os gráficos da análise de ablação, execute:

```bash
python gerar_grafico_abla.py
```

Os gráficos produzidos são utilizados na análise dos resultados e na apresentação das comparações entre os controladores.

Verifique o diretório de saída configurado nos scripts para localizar os arquivos gerados.

### 4.6. Geração do vídeo demonstrativo

Execute:

```bash
python gerar_video_mp4.py
```

A geração depende das bibliotecas de visualização utilizadas pelo projeto e da instalação do FFmpeg.

O vídeo demonstrativo disponibilizado na entrega é:

```text
video/comparacao_turtlebot.mp4
```

O vídeo apresenta a comparação entre a política PPO original, a variante experimental e o controlador clássico no simulador cinemático bidimensional.

### 4.7. Verificação dos resultados

Após executar os scripts, confira os arquivos de saída e compare os resultados com os registros experimentais disponibilizados no diretório `dados/`.

Os resultados de referência da avaliação fatorial são:

| Controlador          | Sucessos | Taxa de sucesso |
| -------------------- | -------: | --------------: |
| PPO original         |    14/15 |           93,3% |
| Controlador clássico |    15/15 |            100% |

Na trajetória ZigueZague, a política PPO original apresentou uma falha. A variante experimental obteve sucesso nas cinco poses iniciais avaliadas nessa trajetória.

A análise sugere sensibilidade da política à informação fornecida pelo bloco de observação modificado. Entretanto, os resultados não estabelecem, isoladamente, uma relação causal nem demonstram superioridade universal da variante.

A reprodução dos resultados deve considerar as mesmas condições experimentais, trajetórias, poses iniciais, configurações e critérios de sucesso definidos nos scripts.

## 5. 🖥️ Modelo PPO utilizado

O arquivo `best_agent.pt` contém o checkpoint pré-treinado utilizado na inferência da política.

Os arquivos `agent.yaml` e `env.yaml` acompanham o modelo e registram configurações associadas ao experimento original.

A política utilizada possui uma observação de 11 dimensões e uma saída de duas dimensões, correspondente às ações de controle.

Esta entrega utiliza os pesos pré-treinados. Não foi realizado um novo treinamento PPO.

O checkpoint foi testado por meio do carregamento dos pesos, da normalização da observação e da inferência de uma ação no ambiente Python utilizado no projeto.

## 6. 💾 Simulador e escopo experimental

O simulador implementa um modelo cinemático planar para representar a pose do robô por posição e orientação.

As ações da política são convertidas em velocidades linear e angular, permitindo avaliar o comportamento de navegação em trajetórias definidas.

O ambiente implementado é uma simulação independente e simplificada. Não contempla simulação física completa, dinâmica detalhada das rodas, obstáculos, colisões ou interação com Isaac Sim/Isaac Lab.

Os resultados são válidos dentro das condições experimentais implementadas e não demonstram, por si só, generalização para outros ambientes ou superioridade universal de um controlador.

## 7. 📜 Resultados experimentais

A avaliação fatorial considerou três trajetórias — L, U e ZigueZague — e cinco poses iniciais, totalizando 15 combinações por controlador.

Foram realizadas 30 execuções no conjunto da comparação: 15 com a política PPO original e 15 com o controlador clássico. Essas execuções não correspondem a treinamentos independentes.

A política PPO original apresentou 14 sucessos em 15 execuções, enquanto o controlador clássico concluiu os 15 cenários avaliados.

Na trajetória ZigueZague, a política PPO original apresentou uma falha. A variante experimental, que altera o bloco de observação associado ao próximo waypoint, obteve sucesso nas cinco poses iniciais avaliadas.

A ablação sugere sensibilidade da política à informação fornecida nesse bloco de observação. Entretanto, os resultados não estabelecem, isoladamente, uma relação causal nem permitem afirmar superioridade universal da variante.

## 8. 🗂️ Proveniência, atribuição e licenças

O trabalho toma como referência os seguintes repositórios públicos:

RoboRAN-Code: https://github.com/snt-spacer/RoboRAN-Code

RoboRAN-deploy-to-robot: https://github.com/snt-spacer/RoboRAN-deploy-to-robot

Isaac Lab: https://github.com/isaac-sim/IsaacLab

O repositório RoboRAN-Code contém uma licença BSD 3-Clause e um arquivo LICENSE-mimic com referência à licença Apache 2.0. O repositório Isaac Lab disponibiliza código sob a licença BSD 3-Clause. Essas informações referem-se aos respectivos projetos e não devem ser interpretadas automaticamente como licença de todos os artefatos, modelos ou pesos distribuídos separadamente.

O repositório RoboRAN-deploy-to-robot não apresentou arquivo LICENSE na raiz durante a inspeção realizada.

O checkpoint utilizado nesta avaliação foi identificado como diferente, por hash SHA-256, dos arquivos best_agent.pt encontrados no repositório de deploy. Sua licença e sua cadeia completa de distribuição não foram determinadas de forma conclusiva nesta entrega.

Assim, a presença do checkpoint no pacote documenta o artefato utilizado experimentalmente, mas não constitui declaração de licença ou autorização de redistribuição pública. A publicação externa dos pesos deve respeitar as condições de distribuição e aguardar a confirmação das permissões correspondentes.

Os scripts, adaptações, simulador cinemático 2D, experimentos comparativos e análise de ablação desenvolvidos nesta avaliação constituem a contribuição experimental própria do trabalho e devem ser distinguidos dos componentes e materiais de terceiros utilizados como referência.

Os componentes originais permanecem sujeitos às suas respectivas licenças, avisos de copyright e condições de atribuição.

## 9. 🔖 Artefatos da entrega

A entrega inclui:

- `artigo/artigo_pt.pdf`: artigo científico em português.
- `artigo/artigo_en.pdf`: artigo científico em inglês.
- Arquivos LaTeX dos artigos.
- `dados/`: resultados experimentais em CSV.
- `figuras/`: gráficos utilizados na análise.
- `modelos_ppo/`: checkpoint pré-treinado e configurações do modelo.
- `simulador_2d/`: implementação do simulador e scripts de avaliação.
- `slides/apresentacao_RoboRAN.pptx`: apresentação do projeto.
- `video/comparacao_turtlebot.mp4`: vídeo demonstrativo da comparação.

## 10. 📄 Considerações finais

Esta entrega documenta uma avaliação experimental de uma política PPO pré-treinada em um simulador cinemático bidimensional independente programado em Linguagem Python, por Valdivan Ramos, em comparação com um controlador clássico e análise de uma variante da observação.

O procedimento de reprodução contempla a preparação do ambiente Python, a execução dos experimentos, a avaliação da variante, a geração dos gráficos e a produção do vídeo demonstrativo.

Os resultados são válidos dentro do escopo e das condições implementadas. A reprodução no ambiente Isaac Lab, a validação em robô físico e a investigação de generalização permanecem como possibilidades de trabalhos futuros.


## 🧩 Perfil e Propósito Profissional

### 🎓 Autor  
**Valdivan F. Ramos** – 📌Analista de Sistemas Multidisciplinar | Mestrando em Eng. de Sistemas e Produtos | Docência/Pesquisa/Gestão | Eng. de Requisitos/CC | Ciência de Dados/Big Data | Dir. Digital/Compliance/LGPD | Redes/IoT/IIoT. Atuação com foco em análise de dados aplicada à educação, desenvolvimento técnico-científico e construção de ferramentas interativas que orientam a tomada de decisão.


### 📚 Educação com Propósito  
> “Ensinar linguagens de programação é mais do que ensinar algoritmos e códigos.  
> É educar mentes capazes de resolver problemas complexos da realidade, unindo teoria e prática, sem desprezar os valores humanos.  
> Mas educação e valores só fazem sentido quando estão a serviço da sociedade.”  
> — Valdivan F. Ramos

---

### 📄 Referência para Currículo Lattes  
**Título:** PPO - Navegação Robô Diferencial.  
**Tipo de produção técnica:** Desenvolvimento de Software / Robótica Terrestre / Simulação
**Ano:** 2026  
**Descrição:** Esta atividade faz parte das atividades acadêmicas desenvolvidas no âmbito do curso de Mestrado Profissional em Engenharia de Sistemas e Produtos - PPGESP/IFBA, tendo sido proposta e solicitada pelo professor responsável pela disciplina como parte do processo de aprendizagem e avaliação. O trabalho tem como objetivo aplicar, na prática, os conhecimentos teóricos e técnicos abordados ao longo da disciplina "Sistemas Autonomos Robóticos", proporcionando a oportunidade de desenvolver, implementar e avaliar uma solução utilizando os conceitos e ferramentas estudados.
**Disponível em:** [https://github.com/IvanEffierre/PPO-Navegacao-Robo-Diferencial](https://github.com/IvanEffierre/PPO-Navegacao-Robo-Diferencial)
