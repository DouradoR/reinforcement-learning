# Scripts — SARSA Semi-Gradiente com *Tile Coding*

Três scripts implementados em Python, usando apenas `numpy` e `gymnasium` (`matplotlib` só é carregado na geração de figuras e na demonstração visual).

| Script | Para quê | Referência |
|---|---|---|
| [`sarsa_tile_coding.py`](./sarsa_tile_coding.py) | Implementação do método B2 (`TileCoder` + *Episodic Semi-gradient SARSA* + linha de base aleatória) | S&B §§ 9.5.4, 10.1, Ex. 10.1 |
| [`sarsa_tile_coding_experimentos.py`](./sarsa_tile_coding_experimentos.py) | Importa `sarsa_tile_coding.py` e gera as três figuras em `../media/` (ablação, superfície de custo-para-ir e varredura) | S&B Figs. 9.10, 10.1, 10.2, 10.4 e Eq. 9.19 |
| [`sarsa_tile_coding_demo_visual.py`](./sarsa_tile_coding_demo_visual.py) | Visualização ao vivo sincronizada: carro na montanha + superfície 3D de custo-para-ir se escavando em tempo real | S&B § 10.1, Fig. 10.1 |

## Ambiente limpo e instalação

**Requisito:** Python `>= 3.12`.

A partir da pasta `B2-sarsa-tile-coding/`:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **Windows (PowerShell):** se `Activate.ps1` for bloqueado pela política de execução, rode `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` ou chame `.\.venv\Scripts\python.exe` diretamente. **Linux (janela interativa):** o modo visual ao vivo usa o backend padrão do Matplotlib (ex.: `TkAgg`, que exige o pacote de sistema `python3-tk` em distros Debian/Ubuntu); sem interface gráfica, o script entra automaticamente em modo `--sem-janela`.

## 1. Treino unitário de demonstração (`sarsa_tile_coding.py`)

Roda um único agente em `MountainCar-v0` e imprime o tamanho do vetor de pesos $\mathbf{w}$, a memória estimada em `float32` e a evolução dos passos por episódio:

```bash
python scripts/sarsa_tile_coding.py
python scripts/sarsa_tile_coding.py --episodios 500 --tilings 8 --alfa-total 0.5 --semente 42
python scripts/sarsa_tile_coding.py --tilings 1 --alfa-total 0.5 --semente 42
```

O que esperar com os valores padrão (`--episodios 500 --tilings 8 --alfa-total 0.5 --semente 42`):
- Vetor de pesos $|\mathbf{w}| = 1944$ ($7{,}6\text{ KiB}$ em `float32`), com custo de $8$ somas por passo.
- Passos médios caem de ~270 nos primeiros 50 episódios para ~115–130 nos últimos 50 episódios, em cerca de 1 segundo em CPU.
- Com `--tilings 1` (grade única $8 \times 8$), a convergência é muito mais lenta e instável, podendo ultrapassar 400–700 passos médios.

## 2. Reprodução completa das figuras (`sarsa_tile_coding_experimentos.py`)

Para gerar todas as figuras de `../media/` exatamente como aparecem no `README.md` principal (~3,5–6 minutos em CPU, dependendo do hardware):

```bash
python scripts/sarsa_tile_coding_experimentos.py
```

Para uma verificação rápida (~1–2 minutos em CPU, com 3 sementes e menos episódios):

```bash
python scripts/sarsa_tile_coding_experimentos.py --rapido
python scripts/sarsa_tile_coding_experimentos.py --rapido --sem-figura
```

Também é possível rodar cada experimento isoladamente:

```bash
python scripts/sarsa_tile_coding_experimentos.py --experimento ablacao
python scripts/sarsa_tile_coding_experimentos.py --experimento superficie
python scripts/sarsa_tile_coding_experimentos.py --experimento varredura
```

### O que esperar de cada experimento (valores padrão, `--semente 202601`)

#### Experimento 1 — Ablação (`media/curva_aprendizado_ablacao.png`)
10 sementes independentes, 500 episódios, teto de 1000 passos, $\alpha \cdot m = 0{,}5$, $\gamma = 1$, $\varepsilon = 0$:

| Configuração | Passos médios (500 eps) | Passos médios (últimos 50 eps) |
|---|---:|---:|
| Política aleatória (baseline) | `999,9 ± 0,2` | `999,6 ± 1,3` |
| Grade única ($m = 1$, $8 \times 8$) | `599,8 ± 325,5` | `451,1 ± 366,6` |
| *Tile Coding* ($m = 8$, $8 \times 8$) | `142,4 ± 0,6` | `117,2 ± 2,8` |

O que procurar na figura: a curva azul ($m = 8$) despenca abaixo de 200 passos antes do episódio 50 com faixa de variabilidade estreita, enquanto a grade única ($m = 1$) oscila intensamente entre sementes e a política aleatória fica presa no teto de 1000 passos.

#### Experimento 2 — Superfície de custo-para-ir (`media/superficie_custo_para_ir.png`)
Uma semente (`202601`), $m = 8$, $\alpha \cdot m = 0{,}5$, registrando $-\max_a \hat{q}(s, a, \mathbf{w})$ nos episódios 12, 100 e 500:
- Episódio 12: `334` passos (pico central ainda raso, `Z_max ≈ 41`).
- Episódio 100: `115` passos (pico central em `Z_max ≈ 92`, demarcando o vale de baixa energia mecânica).
- Episódio 500: `148` passos (superfície bem escavada, `Z_max ≈ 114` no centro e caindo para zero junto ao objetivo $x = 0{,}5$; a diferença entre `115` no ep. 100 e `148` no ep. 500 é oscilação normal de episódios individuais devido à posição inicial aleatória $x_0 \in [-0{,}6,\; -0{,}4)$ e ao *chattering* com $\alpha$ constante — a média dos últimos 50 episódios fica em `119,0 ± 24,3`).

#### Experimento 3 — Varredura de $\alpha \cdot m$ e $m$ (`media/varredura_alfa_tilings.png`)
5 sementes por ponto, 250 episódios por treino, varrendo $\alpha \cdot m \in \{0{,}1,\; 0{,}2,\; 0{,}4,\; 0{,}6,\; 0{,}9,\; 1{,}3,\; 1{,}7\}$:

| $m$ (*tilings*) | Memória de $\mathbf{w}$ (`float32`) | Melhor $\alpha \cdot m$ | Melhor média de passos/ep |
|---:|---:|---:|---:|
| 1 | `0,8 KiB` | `0,9` | `662,0 ± 189,3` |
| 4 | `3,8 KiB` | `0,9` | `171,6 ± 2,4` |
| 8 | `7,6 KiB` | `1,3` | `154,2 ± 1,0` |
| 16 | `15,2 KiB` | `1,3` | `143,7 ± 1,3` |

O que procurar na figura: com o eixo horizontal normalizado por $\alpha \cdot m$, as curvas de $m = 4, 8, 16$ alinham-se na mesma faixa ótima ($\alpha \cdot m \in [0{,}6,\; 1{,}3]$) e exibem a curva em U característica, confirmando que $\alpha$ deve escalar proporcionalmente a $1/m$.

## 3. Demonstração visual ao vivo (`sarsa_tile_coding_demo_visual.py`)

Abre uma janela com dois painéis sincronizados (sem exigir `pygame`): à esquerda, o carro subindo a montanha $y = \sin(3x)$ com seta da ação $A_t$ e telemetria; à direita, a superfície 3D de custo-para-ir $-\max_a \hat{q}(s, a, \mathbf{w})$ (Fig. 10.1) com o marcador e o rastro da trajetória atual do carro no espaço de fases $(x_t, \dot{x}_t)$.

```bash
python scripts/sarsa_tile_coding_demo_visual.py
python scripts/sarsa_tile_coding_demo_visual.py --episodios-animados 1 12 100 300
python scripts/sarsa_tile_coding_demo_visual.py --todos-episodios --episodios 30
# Comando exato que gera o GIF embutido no README.md (~25s em CPU, 105 quadros):
python scripts/sarsa_tile_coding_demo_visual.py --episodios 300 --episodios-animados 12 50 300 --pular-passos 6 --atualizar-superficie 24 --pausa 0.04 --sem-janela --salvar-gif media/demo_ao_vivo.gif
```

O que esperar (com a semente padrão `202601`):
- No **episódio 1** (`1000` passos, truncado), a superfície começa plana em zero e vai se elevando à medida que o carro oscila em trajetórias circulares no vale (análogo ao *Step 428* da Fig. 10.1 do livro).
- Nos **episódios 12 a 50** (`334` → `123` passos), surge o pico central de custo-para-ir (`Z_max ≈ 41` no ep. 12) e o carro passa a embalar na encosta esquerda antes de subir.
- Nos **episódios 150 a 300** (`135` e `146` passos na semente padrão), o rastro vermelho desce pela encosta da superfície 3D (`Z_max ≈ 112`) até zerar na bandeira ($x = 0{,}5$). Episódios isolados oscilam naturalmente entre ~`85` e `175` passos (média `126,5 ± 23,9` entre os episódios 251 e 300) por causa da posição inicial aleatória em $[-0{,}6,\; -0{,}4)$ e do *chattering* sob $\alpha$ constante.

## Sugestões de extensão

- Testar `max_passos = 200` (padrão do `MountainCar-v0` no Gymnasium) e observar o efeito do truncamento precoce nos primeiros episódios.
- Comparar `--eps 0.0` (exploração puramente otimista com $\mathbf{w} = \mathbf{0}$) contra `--eps 0.1`, medindo o "pedágio" permanente da exploração $\varepsilon$-gulosa.
- Substituir a atualização de 1 passo por **SARSA($\lambda$)** com traços de elegibilidade (S&B § 12.7) usando o mesmo `TileCoder`.
