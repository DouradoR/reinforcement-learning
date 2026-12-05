# SARSA Semi-Gradiente com *Tile Coding*

Autoria: Roberto Dourado · 2026.2 · PPGI071 Aprendizado por Reforço (UFAL)  
Referência: Sutton & Barto (2018), §§ 10.1–10.2 (pp. 243–248), com base de *tile coding* em §§ 9.5.4–9.6 (pp. 217–223)

---

## Motivação

Nas aulas 01 a 03, a teoria de decisão sequencial assumiu espaços de estados finitos e pequenos, nos quais cada estado $s \in \mathcal{S}$ cabe em uma linha de tabela. Em sistemas físicos reais, porém, o estado é contínuo — posição, velocidade, corrente elétrica ou fluxo magnético assumem infinitos valores reais, tornando inviável manter uma tabela $Q(s, a)$ porque o agente raramente visita o mesmo estado duas vezes (Sutton & Barto, 2018, § 9.1).

Discretizar o espaço em uma única grade fixa esbarra no dilema entre **resolução** e **generalização**: grades grossas confundem estados distintos e causam oscilação; grades finas explodem o número de células e impedem que o aprendizado em uma célula beneficie vizinhas. No clássico `MountainCar-v0`, onde o motor subatuado precisa embalar no vale para vencer a gravidade, uma grade única aprende lentamente por não generalizar o impulso entre estados vizinhos (Sutton & Barto, 2018, Exemplo 10.1).

Daí nasce a **ideia central** deste material: em espaços de estados contínuos, aproximar o valor de ação $q_\pi(s, a)$ como combinação linear de características binárias esparsas (*tile coding*) substitui tabelas impraticáveis por $m$ somas indexadas por passo — unindo generalização local, aprendizado *online* e custo $O(m)$ compatível com sistemas embarcados. Esse princípio liga o controle de sistemas dinâmicos contínuos (como acionamento de máquinas elétricas sob limite de torque) às restrições de memória e latência de *Edge AI* em microcontroladores e DSPs.

---

## Onde isto se encaixa

### 1. Classificação

- **Aproximação de funções (linear):** estima $q_\pi(s, a)$ por um vetor de pesos $\mathbf{w} \in \mathbb{R}^d$ em todo $\mathcal{S}$ contínuo, em vez de tabela por estado (Sutton & Barto, 2018, § 9.4).
- ***Model-free*:** não conhece nem estima a dinâmica $p(s', r \mid s, a)$; aprende apenas das transições observadas.
- ***On-policy*:** atualiza $\mathbf{w}$ usando a ação $A_{t+1}$ efetivamente escolhida pela própria política de comportamento $\pi$.
- **Controle:** melhora iterativamente a política $\pi(a \mid s)$ para maximizar o retorno $G_t$.
- **Tarefa episódica:** assume estado terminal absorvente ($x \ge 0{,}5$ no `MountainCar-v0`), permitindo $\gamma = 1$; tarefas contínuas sem término requerem $\gamma < 1$ ou recompensa média diferencial (§ 10.3).

### 2. Genealogia

Na aula 03, vimos que $v_\pi$ e $q_\pi$ satisfazem equações recursivas de Bellman. Sem acesso ao modelo $p(s', r \mid s, a)$, o **SARSA tabular** (Sutton & Barto, 2018, § 6.4) aproxima essa recursão por amostras usando *bootstrapping* em uma única entrada da tabela:

$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \Big[ R_{t+1} + \gamma\, Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t) \Big]$$

O **SARSA semi-gradiente** (Sutton & Barto, 2018, § 10.1) descende diretamente dessa regra, trocando a tabela $Q(s, a)$ pela função parametrizada $\hat{q}(s, a, \mathbf{w})$ e atualizando o vetor de pesos $\mathbf{w}$ na direção do gradiente:

$$\mathbf{w} \leftarrow \mathbf{w} + \alpha \Big[ R_{t+1} + \gamma\, \hat{q}(S_{t+1}, A_{t+1}, \mathbf{w}) - \hat{q}(S_t, A_t, \mathbf{w}) \Big] \nabla \hat{q}(S_t, A_t, \mathbf{w})$$

O alvo TD e a coleta *on-policy* permanecem idênticos; muda apenas a **representação do valor**, fazendo cada atualização generalizar para estados vizinhos que compartilham pesos em $\mathbf{w}$.

A estrutura da Aula 02 ($\text{NewEstimate} \leftarrow \text{OldEstimate} + \text{StepSize}\,[\text{Target} - \text{OldEstimate}]$) continua viva aqui: o erro entre colchetes é o mesmo, agora projetado sobre $\mathbf{w}$ pelo gradiente $\nabla \hat{q}(S_t, A_t, \mathbf{w})$.

### 3. Tabela de símbolos

A tabela traduz as convenções de Sutton & Barto (2018), Lapan (2024) e teoria de controle para o glossário da disciplina e o código em `scripts/`:

| Conceito | S&B (2018) | Lapan (2024) | Controle | Disciplina | Código |
|---|---|---|---|---|---|
| Estado e ação em $t$ | $S_t, A_t$ | $s_t, a_t$ | $x(t), u(t)$ | $S_t, A_t$ | `S`, `A` |
| Recompensa de $A_t$ | $R_{t+1}$ | $r_t$ | $-c(x_t, u_t)$ | $R_{t+1}$ | `R_prox` |
| Próximo estado e ação | $S_{t+1}, A_{t+1}$ | $s_{t+1}, a_{t+1}$ | $x(t+1), u(t+1)$ | $S_{t+1}, A_{t+1}$ | `S_prox`, `A_prox` |
| Valor de ação aproximado | $\hat{q}(s, a, \mathbf{w})$ | $Q_\theta(s, a)$ | $\hat{Q}(x, u)$ | $\hat{q}(s, a, \mathbf{w})$ | `q_atual`, `q_prox` |
| Pesos e características | $\mathbf{w}, \mathbf{x}(s, a)$ | $\theta, \phi(s, a)$ | $\theta, \phi(x, u)$ | $\mathbf{w}, \mathbf{x}(s, a)$ | `w`, `ativos_S` |
| *Tilings*, desconto e passo | $n$, $\gamma$, $\alpha$ | —, $\gamma$, $\text{lr}$ | —, $\gamma$, $\eta$ | $m$, $\gamma$, $\alpha$ | `n_tilings`, `gamma`, `alpha` |

### 4. Hipóteses

1. **Markov em $S_t = (x_t, \dot{x}_t)$:** posição e velocidade resumem a mecânica do carro; omitir $\dot{x}_t$ quebra a propriedade de Markov (observabilidade parcial).
2. **Estacionariedade:** a física e $R_{t+1} = -1$ são fixas; se a planta derivar (como variação térmica ou de carga em um motor), é preciso manter $\alpha$ constante e exploração ativa.
3. **Aproximação linear *on-policy* e perda do *policy improvement*:** para uma política fixa (predição), o SARSA semi-gradiente linear converge ao ponto fixo TD com erro limitado pela Eq. (9.14) (Sutton & Barto, 2018, § 9.4, p. 207). No **controle**, porém, a aproximação de funções faz cair o teorema da melhoria de política (§ 10.4, p. 254): com seleção $\varepsilon$-gulosa, o algoritmo não converge no sentido clássico, mas entra em uma região limitada próxima à solução ótima onde a política pode oscilar (*chatter*) entre boas políticas (Gordon, 1996a, 2001, *apud* S&B, p. 256). Já migrar para coleta *off-policy* sem correção ativa a **tríade mortal** (aproximação + *bootstrapping* + *off-policy*), podendo fazer $\mathbf{w}$ divergir (§ 11.3).

---

## A ideia

Em vez de particionar o plano $(x, \dot{x})$ com uma única grade quadriculada, o ***tile coding*** sobrepõe $m$ grades (*tilings*) de mesma largura, levemente **deslocadas** entre si (Sutton & Barto, 2018, § 9.5.4). Cada estado contínuo ativa exatamente um ladrilho (*tile*) por grade, e o valor $\hat{q}(s, a, \mathbf{w})$ é a **soma dos $m$ pesos ativos**.

```mermaid
flowchart LR
    S["Estado continuo s = (x, v)"]
    T1["Grade 1 (desloc. 0)"]
    T2["Grade 2 (desloc. 1/m)"]
    TM["Grade m (desloc. (m-1)/m)"]
    IDX["m indices ativos F(s, a)"]
    SUM["q_hat(s, a, w) = soma w[i] em O(m)"]
    S --> T1 --> IDX
    S --> T2 --> IDX
    S --> TM --> IDX
    IDX --> SUM
```

Estados próximos compartilham quase os mesmos $m$ ladrilhos, de modo que uma atualização melhora toda a vizinhança (**generalização local**). Ao mesmo tempo, um pequeno deslocamento já altera pelo menos um ladrilho ativo, entregando resolução efetiva $m$ vezes mais fina (**discriminação**). Retomando nossa ideia central: aproximar $q_\pi(s, a)$ como soma de $m$ características binárias esparsas elimina tabelas gigantescas e mantém custo $O(m)$ por passo.

---

## Formalização

Buscamos $\mathbf{w} \in \mathbb{R}^d$ que minimize o erro quadrático médio de valor ponderado pela distribuição *on-policy* $\mu$ (Sutton & Barto, 2018, § 9.2, Eq. 9.1, p. 199), estendido aqui de $v_\pi$ para pares estado–ação $(s, a)$:

$$\overline{\text{VE}}(\mathbf{w}) = \sum_{s \in \mathcal{S},\, a \in \mathcal{A}} \mu(s, a)\, \Big[ q_\pi(s, a) - \hat{q}(s, a, \mathbf{w}) \Big]^2$$

Se conhecêssemos o alvo exato $U_t = q_\pi(S_t, A_t)$, a descida de gradiente estocástico (SGD) daria um passo proporcional a $-\frac{1}{2}\alpha\nabla\big[U_t - \hat{q}(S_t, A_t, \mathbf{w}_t)\big]^2$ (§ 9.3, Eqs. 9.4–9.5, p. 201). Pela regra da cadeia, o expoente $2$ cancela o fator $\frac{1}{2}$ e o sinal de $-\hat{q}$ inverte o sinal inicial, chegando à Eq. (10.1) (§ 10.1, p. 244):

$$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \Big[ U_t - \hat{q}(S_t, A_t, \mathbf{w}_t) \Big] \nabla \hat{q}(S_t, A_t, \mathbf{w}_t)$$

No aprendizado *online*, substituímos $U_t$ pelo alvo TD de um passo com *bootstrapping*, $U_t = R_{t+1} + \gamma\, \hat{q}(S_{t+1}, A_{t+1}, \mathbf{w}_t)$, obtendo o **SARSA semi-gradiente** (Sutton & Barto, 2018, § 10.1, Eq. 10.2, p. 244):

$$\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \Big[ R_{t+1} + \gamma\, \hat{q}(S_{t+1}, A_{t+1}, \mathbf{w}_t) - \hat{q}(S_t, A_t, \mathbf{w}_t) \Big] \nabla \hat{q}(S_t, A_t, \mathbf{w}_t)$$

O termo **semi-gradiente** indica que $U_t$ depende de $\mathbf{w}_t$, mas é tratado como constante na diferenciação: o gradiente passa apenas por $\hat{q}(S_t, A_t, \mathbf{w}_t)$ (Sutton & Barto, 2018, § 9.3).

No *tile coding*, $\mathbf{x}(s, a) \in \{0, 1\}^d$ tem exatamente $m$ entradas iguais a $1$, indexadas por $\mathcal{F}(s, a)$. Assim, a estimativa linear (Eq. 10.3, p. 246) resume-se a uma soma de $m$ termos:

$$\hat{q}(s, a, \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s, a) = \sum_{i \in \mathcal{F}(s, a)} w_i$$

Pela linearidade em $\mathbf{w}$, o gradiente coincide com o próprio vetor de características, dispensando retropropagação:

$$\nabla \hat{q}(s, a, \mathbf{w}) = \mathbf{x}(s, a)$$

Logo, apenas os $m$ pesos ativos recebem o erro TD $\delta_t = R_{t+1} + \gamma \hat{q}(S_{t+1}, A_{t+1}, \mathbf{w}) - \hat{q}(S_t, A_t, \mathbf{w})$ (ou $\delta_t = R_{t+1} - \hat{q}(S_t, A_t, \mathbf{w})$ se $S_{t+1}$ for terminal verdadeiro):

$$w_i \leftarrow w_i + \alpha\, \delta_t, \qquad \forall\, i \in \mathcal{F}(S_t, A_t)$$

Como $\mathbf{x}^\top \mathbf{x} = m$, atualizar os $m$ pesos desloca $\hat{q}(S_t, A_t, \mathbf{w})$ em $m\alpha\delta_t$: escolher $\alpha = 1/m$ produz aprendizado exato em uma tentativa (*one-trial learning*, pp. 217–218). Pela regra geral linear $\alpha = (\tau\, \mathbb{E}[\mathbf{x}^\top \mathbf{x}])^{-1}$ (Sutton & Barto, 2018, § 9.6, Eq. 9.19, pp. 222–223), definimos o passo por *tiling* dividindo a taxa efetiva $\tilde{\alpha} = 1/\tau$ por $m$:

$$\alpha = \frac{\tilde{\alpha}}{m}$$

---

## Pseudocódigo

Versão do *Episodic Semi-gradient Sarsa* (Sutton & Barto, 2018, § 10.1) especializada para *tile coding*, na notação da disciplina:

```text
Algoritmo: SARSA semi-gradiente episódico com Tile Coding
Entrada:   TileCoder F(s, a) com m índices ativos; taxa efetiva alpha_tilde > 0
           (alpha = alpha_tilde / m); desconto gamma in [0, 1]; epsilon >= 0
Inicializar: pesos w in R^d arbitrariamente (ex.: w = 0)

Para cada episódio:
    Obter estado inicial S_0 do ambiente
    Escolher A_0 epsilon-gulosa usando q_hat(S_0, a, w) = soma_{i in F(S_0, a)} w_i
    Para t = 0, 1, 2, ... (enquanto o episódio não terminar):
        Executar A_t; observar R_{t+1} e S_{t+1}
        q_atual <- soma_{i in F(S_t, A_t)} w_i
        Se S_{t+1} for terminal verdadeiro:
            delta_t <- R_{t+1} - q_atual
            Para todo i in F(S_t, A_t): w_i <- w_i + alpha * delta_t
            Encerrar episódio
        Escolher A_{t+1} epsilon-gulosa usando q_hat(S_{t+1}, a, w)
        q_prox <- soma_{i in F(S_{t+1}, A_{t+1})} w_i
        delta_t <- R_{t+1} + gamma * q_prox - q_atual
        Para todo i in F(S_t, A_t): w_i <- w_i + alpha * delta_t
        S_t <- S_{t+1};  A_t <- A_{t+1}
```

---

## Implementação

O script [`sarsa_tile_coding.py`](./scripts/sarsa_tile_coding.py) explicita cinco decisões ocultas no pseudocódigo:

1. **Deslocamentos assimétricos:** deslocar igualmente $x$ e $\dot{x}$ gera viés diagonal (Sutton & Barto, 2018, Fig. 9.11, pp. 219–220). Seguindo a regra de Miller e Glanz (1996) citada no livro — vetor dos primeiros inteiros ímpares $(1, 3, \dots, 2k-1)$ e $m$ potência de 2 com $m \ge 4k$ —, para $k = 2$ adotamos $m = 8$, deslocamento $(1, 3) \bmod m$ e $n_d + 1$ células por dimensão quando $m > 1$ para evitar compressão nas bordas.
2. **`terminated` vs. `truncated` no Gymnasium:** no `MountainCar-v0`, só zeramos o *bootstrapping* quando `terminated=True` ($x \ge 0{,}5$). Quando `truncated=True` (estouro de tempo), mantemos o termo $\gamma \hat{q}(S_{t+1}, A_{t+1}, \mathbf{w})$ antes de encerrar o episódio, evitando criar um "alvo falso" no limite de passos. Usamos `max_episode_steps=1000` (em vez do padrão `200`) para reproduzir o Exemplo 10.1 do livro.
3. **Otimismo natural com $\mathbf{w} = \mathbf{0}$:** como $R_{t+1} = -1$ em todo passo, qualquer retorno real é negativo ($G_0 \le -100$). Assim, $\mathbf{w} = \mathbf{0}$ funciona como inicialização otimista (aula 02), induzindo exploração sistemática mesmo com $\varepsilon = 0$ (Sutton & Barto, 2018, Exemplo 10.1).
4. **Desempate aleatório no $\arg\max$:** evita que o agente fique preso na ação `0` enquanto todas as estimativas valem $0$.
5. **Eficiência para *Edge AI*:** com grade $8 \times 8$, $m = 8$ e $3$ ações, $|\mathbf{w}| = 1944$ pesos (**$7{,}6\text{ KiB}$ em `float32`**), exigindo $24$ adições na inferência e $8$ atualizações no treino — sem multiplicação matricial densa nem *replay buffer*, adequado a malhas rápidas em microcontroladores e DSPs.

---

## Experimentos

Executados via [`scripts/sarsa_tile_coding_experimentos.py`](./scripts/sarsa_tile_coding_experimentos.py) em CPU (~3,5 min no modo completo, `--semente 202601`), com `MountainCar-v0`, $\gamma = 1$, $\varepsilon = 0$ e teto de $1000$ passos.

### 1. Ablação: *Tile Coding* ($m = 8$) supera uma grade discreta única ($m = 1$)?

Inspirados no contraste entre agregação de estados (1 *tiling*) e *tile coding* de Sutton & Barto (2018, § 9.5.4, Fig. 9.10, p. 218), mantivemos grade $8 \times 8$ e $\alpha \cdot m = 0{,}5$, comparando política aleatória (baseline), grade única ($m = 1$) e *tile coding* ($m = 8$) em **10 sementes** por 500 episódios.

![Ablação do Tile Coding no MountainCar-v0](media/curva_aprendizado_ablacao.png)

| Configuração | Passos médios (500 eps) | Últimos 50 episódios |
|---|---:|---:|
| Política aleatória (baseline) | $999{,}9 \pm 0{,}2$ | $999{,}6 \pm 1{,}3$ |
| Grade única ($m = 1$, $8 \times 8$) | $599{,}8 \pm 325{,}5$ | $451{,}1 \pm 366{,}6$ |
| *Tile Coding* ($m = 8$, $8 \times 8$) | $142{,}4 \pm 0{,}6$ | $117{,}2 \pm 2{,}8$ |

Sem generalização entre células vizinhas, $m = 1$ oscila fortemente entre sementes ($\pm 366{,}6$ passos). Com $m = 8$, o agente cai abaixo de 200 passos antes do episódio 50 e converge de forma estável em todas as sementes ($117{,}2 \pm 2{,}8$).

### 2. Superfície de custo-para-ir ao longo dos episódios

Plotamos $-\max_a \hat{q}(s, a, \mathbf{w})$ — análogo à Figura 10.1 de Sutton & Barto (2018, § 10.1, p. 245, onde a nota de rodapé 2 da p. 246 observa que os gráficos do livro usaram SARSA($\lambda$), com perfil qualitativamente idêntico ao SARSA de 1 passo) — nos episódios 12, 100 e 500.

![Superfície de custo-para-ir nos episódios 12, 100 e 500](media/superficie_custo_para_ir.png)

Do episódio 12 (334 passos, pico ~41) aos episódios 100 (115 passos, pico ~92) e 500 (148 passos, pico ~114), surge um pico em $(x \approx -0{,}5,\; \dot{x} \approx 0)$ — o vale parado exige embalo prévio — cercado por uma rampa em espiral que zera em $x = 0{,}5$ (variações pontuais entre 115 e 148 refletem a posição inicial aleatória em $[-0{,}6,\; -0{,}4)$ e o *chattering* com $\alpha$ constante). A animação abaixo — gerada por [`scripts/sarsa_tile_coding_demo_visual.py`](./scripts/sarsa_tile_coding_demo_visual.py), que também pode ser executada em janela interativa ao vivo — sincroniza o movimento do carro na montanha com sua trajetória sobre a superfície de custo-para-ir nos episódios 12, 50 e 300:

![Demonstração ao vivo: carro na montanha e superfície de custo-para-ir nos episódios 12, 50 e 300](media/demo_ao_vivo.gif)

### 3. Varredura de $\alpha \cdot m$ e número de *tilings* $m$

Para testar empiricamente a regra de escala $\alpha = \tilde{\alpha}/m$ (§ 9.6, Eq. 9.19) e estender a análise de taxas de passo das Figuras 10.2 e 10.4 (pp. 246, 248) para diferentes valores de $m$, varremos $\alpha \cdot m \in \{0{,}1,\; 0{,}2,\; 0{,}4,\; 0{,}6,\; 0{,}9,\; 1{,}3,\; 1{,}7\}$ com $m \in \{1, 4, 8, 16\}$ em **5 sementes** (250 episódios).

![Varredura de alpha*m e número de tilings m](media/varredura_alfa_tilings.png)

| $m$ (*tilings*) | Memória (`float32`) | Melhor $\alpha \cdot m$ | Passos médios (250 eps) |
|---:|---:|---:|---:|
| 1 | $0{,}8\text{ KiB}$ | $0{,}9$ | $662{,}0 \pm 189{,}3$ |
| 4 | $3{,}8\text{ KiB}$ | $0{,}9$ | $171{,}6 \pm 2{,}4$ |
| 8 | $7{,}6\text{ KiB}$ | $1{,}3$ | $154{,}2 \pm 1{,}0$ |
| 16 | $15{,}2\text{ KiB}$ | $1{,}3$ | $143{,}7 \pm 1{,}3$ |

Em escala logarítmica, normalizar o eixo por $\alpha \cdot m$ alinha o vale ótimo de $m = 4, 8, 16$ em $[0{,}6,\; 1{,}3]$ (confirmando $\alpha \propto 1/m$). Saltar de $m = 1$ para $m = 8$ reduz o erro em mais de 4× por apenas $7{,}6\text{ KiB}$, enquanto $m = 16$ dobra o custo para ganhar ~10 passos — reforçando nossa ideia central de compromisso ótimo em $O(m)$ para sistemas embarcados.

---

## Limites

1. **Maldição da dimensionalidade:** o número de células cresce como $\prod_{d=1}^D (n_d + 1)$. Acima de poucas dimensões contínuas, exige-se *hashing* (tabela `IHT` em Sutton & Barto, § 9.5.4) ou aproximação por redes neurais como **DQN** (Lapan, 2024, cap. 6).
2. **Apenas ações discretas:** exige enumerar $\max_a \hat{q}(s, a, \mathbf{w})$. Em **controle de máquinas elétricas**, onde ações são tensões contínuas $v_d, v_q$ ou *duty-cycles* PWM, discretizar gera *ripple* de torque e corrente; a evolução natural são métodos de gradiente de política como **Actor-Critic com política gaussiana** (Sutton & Barto, § 13.7), **DDPG** ou **TD3** (Lapan, 2024, cap. 16).
3. **Propagação em 1 passo:** em sistemas com atrasos longos ou recompensa esparsa, evoluir para **SARSA($n$-passos)** (§ 10.2) ou **SARSA($\lambda$)** com traços de elegibilidade (§ 12.7) acelera a atribuição de crédito preservando o baixo custo *online*.

---

## Referências

- **SUTTON, R. S.; BARTO, A. G.** *Reinforcement Learning: An Introduction*. 2. ed. MIT Press, 2018. §§ 6.4, 9.1–9.6 (pp. 199–223, Eqs. 9.1, 9.4–9.5, 9.14, 9.19, Figs. 9.10–9.11), §§ 10.1–10.4 (pp. 243–256, Eqs. 10.1–10.3, Exemplo 10.1, Figs. 10.1, 10.2 e 10.4; incluindo citações a Miller & Glanz, 1996, p. 220, e Gordon, 1996a, 2001, pp. 254–256), § 11.3, § 12.7 e § 13.7.
- **LAPAN, M.** *Deep Reinforcement Learning Hands-On*. 3. ed. Packt Publishing, 2024. Caps. 1, 4, 6 e 16 (referência complementar da bibliografia da disciplina).
- **FARAMA FOUNDATION.** *Gymnasium — MountainCar-v0*. Disponível em: <https://gymnasium.farama.org/environments/classic_control/mountain_car/>.

### Divergências entre fontes

- **Índice da recompensa e subscritos do pseudocódigo:** Lapan (2024) e exemplos do Gymnasium usam $r_t$; adotamos $R_{t+1}$ (`R_prox`), conforme o glossário da disciplina. Além disso, o pseudocódigo de S&B (p. 244) omite índices temporais ($S, A, R, S', A'$), enquanto mantemos $S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}$ para consistência com a Eq. (10.2).
- **Símbolo do número de *tilings*:** S&B (§ 9.5.4) usa $n$; adotamos $m$ neste texto para evitar conflito com o $n$ de *n-step* SARSA (§ 10.2).
- **Limite de passos e domínio do `MountainCar-v0`:** Sutton & Barto (p. 245) delimitam $x \in [-1{,}2,\; 0{,}5]$ sem limite de passos por episódio, enquanto o Gymnasium declara caixa $[-1{,}2,\; 0{,}6]$ e trunca em `200` passos. Adotamos `max_episode_steps=1000` (parametrizável) e distinguimos `terminated` de `truncated`.
- **Indexação do *tile coding*:** a referência `tiles3.py` citada na nota de rodapé 1 da p. 246 de S&B usa *hashing* (`IHT(4096)`); implementamos indexação explícita sem colisões para clareza didática em 2D.

### Uso de IA generativa

 Ferramentas de IA generativa (Claude / Gemini) foram empregadas como apoio na organização do plano, revisão de redação, otimização do laço de treino, checagem da simbolos e estruturação base dos scripts;
