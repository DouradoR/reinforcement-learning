# Scripts — SARSA Semi-Gradiente com *Tile Coding*

Três scripts independentes implementados do zero em Python, usando apenas `numpy` e `gymnasium` (`matplotlib` só é carregado quando o script salva figuras, dispensável com `--sem-figura`).

| Script | Para quê | Referência |
|---|---|---|
| [`tile_coding.py`](./tile_coding.py) | Implementação do zero do codificador por $m$ grades deslocadas (`TileCoder`) | S&B § 9.5.4 |
| [`sarsa_semigradiente.py`](./sarsa_semigradiente.py) | Algoritmo *Episodic Semi-gradient SARSA* + avaliação de linha de base aleatória | S&B § 10.1, Ex. 10.1 |
| [`experimentos.py`](./experimentos.py) | Gera as três figuras em `../media/` (ablação, superfície de custo-para-ir e varredura) | S&B Figs. 9.10, 10.1, 10.2, 10.4 e Eq. 9.19 |

## Ambiente limpo e instalação

A partir da pasta `avaliacao/B2-sarsa-tile-coding/`:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## 1. Treino unitário de demonstração (`sarsa_semigradiente.py`)

Roda um único agente em `MountainCar-v0` e imprime o tamanho do vetor de pesos $\mathbf{w}$, a memória estimada em `float32` e a evolução dos passos por episódio:

```bash
python scripts/sarsa_semigradiente.py
python scripts/sarsa_semigradiente.py --episodios 500 --tilings 8 --alfa-total 0.5 --semente 42
python scripts/sarsa_semigradiente.py --tilings 1 --alfa-total 0.5 --semente 42
```

O que esperar com os valores padrão (`--episodios 500 --tilings 8 --alfa-total 0.5 --semente 42`):
- Vetor de pesos $|\mathbf{w}| = 1944$ ($7{,}6\text{ KiB}$ em `float32`), com custo de $8$ somas por passo.
- Passos médios caem de ~270 nos primeiros 50 episódios para ~115–130 nos últimos 50 episódios, em cerca de 1 segundo em CPU.
- Com `--tilings 1` (grade única $8 \times 8$), a convergência é muito mais lenta e instável, podendo ultrapassar 400–700 passos médios.

## 2. Reprodução completa das figuras (`experimentos.py`)

Para gerar todas as figuras de `../media/` exatamente como aparecem no `README.md` principal (~3,5 minutos em CPU):

```bash
python scripts/experimentos.py
```

Para uma verificação rápida (~35–60 segundos em CPU, com 3 sementes e menos episódios):

```bash
python scripts/experimentos.py --rapido
python scripts/experimentos.py --rapido --sem-figura
```

Também é possível rodar cada experimento isoladamente:

```bash
python scripts/experimentos.py --experimento ablacao
python scripts/experimentos.py --experimento superficie
python scripts/experimentos.py --experimento varredura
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
- Episódio 12: ~334 passos (pico central ainda raso, em torno de 35–40).
- Episódio 100: ~115 passos (pico central já próximo de 85, indicando o vale de baixa energia mecânica).
- Episódio 500: ~148 passos (superfície bem escavada, chegando a ~100–110 no centro e caindo para próximo de zero junto ao objetivo $x = 0{,}5$).

#### Experimento 3 — Varredura de $\alpha \cdot m$ e $m$ (`media/varredura_alfa_tilings.png`)
5 sementes por ponto, 250 episódios por treino, varrendo $\alpha \cdot m \in \{0{,}1,\; 0{,}2,\; 0{,}4,\; 0{,}6,\; 0{,}9,\; 1{,}3,\; 1{,}7\}$:

| $m$ (*tilings*) | Memória de $\mathbf{w}$ (`float32`) | Melhor $\alpha \cdot m$ | Melhor média de passos/ep |
|---:|---:|---:|---:|
| 1 | `0,8 KiB` | `0,9` | `662,0 ± 189,3` |
| 4 | `3,8 KiB` | `0,9` | `171,6 ± 2,4` |
| 8 | `7,6 KiB` | `1,3` | `154,2 ± 1,0` |
| 16 | `15,2 KiB` | `1,3` | `143,7 ± 1,3` |

O que procurar na figura: com o eixo horizontal normalizado por $\alpha \cdot m$, as curvas de $m = 4, 8, 16$ alinham-se na mesma faixa ótima ($\alpha \cdot m \in [0{,}6,\; 1{,}3]$) e exibem a curva em U característica, confirmando que $\alpha$ deve escalar proporcionalmente a $1/m$.

## Sugestões de extensão

- Testar `max_passos = 200` (padrão do `MountainCar-v0` no Gymnasium) e observar o efeito do truncamento precoce nos primeiros episódios.
- Comparar `--eps 0.0` (exploração puramente otimista com $\mathbf{w} = \mathbf{0}$) contra `--eps 0.1`, medindo o "pedágio" permanente da exploração $\varepsilon$-gulosa.
- Substituir a atualização de 1 passo por **SARSA($\lambda$)** com traços de elegibilidade (S&B § 12.7) usando o mesmo `TileCoder`.
