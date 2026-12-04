"""
SARSA semi-gradiente episodico com Tile Coding no ambiente MountainCar-v0.

Implementa do zero o algoritmo Episodic Semi-gradient Sarsa (Sutton & Barto
2018, § 10.1, Exemplo 10.1), seguindo a notacao do glossario da disciplina:

    S_t, A_t          estado e acao no passo t
    R_{t+1}, S_{t+1}  recompensa e proximo estado resultantes de A_t
    q_hat(s, a, w)    aproximacao linear w^T x(s, a)
    gamma             fator de desconto (1.0 no MountainCar episodico)
    alpha             taxa de aprendizado por tiling (alpha_total / m)
    epsilon           probabilidade de exploracao (0.0 usa otimismo de w = 0)

Distincao importante de implementacao:
    Em Gymnasium, um episodio termina por `terminated` (alcancou o objetivo
    x >= 0.5) ou por `truncated` (atingiu o limite de passos). O alvo de
    bootstrapping so zera quando `terminated` e verdadeiro — nunca quando
    houve truncamento artificial de tempo.

Requer numpy e gymnasium.

Usar:
    python sarsa_semigradiente.py
    python sarsa_semigradiente.py --episodios 500 --tilings 8 --alfa-total 0.5
    python sarsa_semigradiente.py --tilings 1 --alfa-total 0.3 --semente 42
"""

from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np

from tile_coding import TileCoder

# Limites oficiais de observacao do MountainCar-v0: [posicao x, velocidade v]
LIMITES_MOUNTAINCAR = ((-1.2, 0.6), (-0.07, 0.07))
N_ACOES_MOUNTAINCAR = 3


def criar_ambiente(max_passos: int = 1000) -> gym.Env:
    """Cria MountainCar-v0 com limite de passos configuravel.

    O padrao do Gymnasium e 200 passos, enquanto o Exemplo 10.1 do Sutton &
    Barto nao trunca tao cedo para permitir que episodios iniciais descubram
    a bandeira. Usar 1000 passos equilibra fidelidade ao livro e tempo de CPU.
    """
    return gym.make(
        "MountainCar-v0",
        max_episode_steps=max_passos,
        disable_env_checker=True,
    )


def escolher_acao_eps_gulosa(
    valores_q: tuple[float, float, float] | np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Politica epsilon-gulosa com desempate aleatorio entre acoes maximas."""
    if epsilon > 0.0 and rng.random() < epsilon:
        return int(rng.integers(len(valores_q)))
    q0, q1, q2 = float(valores_q[0]), float(valores_q[1]), float(valores_q[2])
    max_q = q0 if q0 >= q1 else q1
    if q2 > max_q:
        max_q = q2
    # Caminho rapido sem empate (caso mais frequente apos os primeiros passos)
    empates = (q0 == max_q) + (q1 == max_q) + (q2 == max_q)
    if empates == 1:
        if q0 == max_q:
            return 0
        return 1 if q1 == max_q else 2
    melhores = [a for a, q in ((0, q0), (1, q1), (2, q2)) if q == max_q]
    return melhores[int(rng.integers(len(melhores)))]


def treinar_sarsa_semigradiente(
    episodios: int = 500,
    n_tilings: int = 8,
    grade: tuple[int, int] = (8, 8),
    alpha_total: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.0,
    max_passos: int = 1000,
    semente: int = 42,
    episodios_snapshot: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray, TileCoder, dict[int, np.ndarray]]:
    """Executa Episodic Semi-gradient SARSA com Tile Coding no MountainCar-v0.

    Retorna
    -------
    passos_por_ep : np.ndarray de forma (episodios,)
        Numero de passos (equivalente a -G_0, pois R_{t+1} = -1) em cada episodio.
    w : np.ndarray
        Vetor de pesos aprendido ao final do treinamento.
    codificador : TileCoder
        Instancia usada para mapear (s, a) -> indices ativos.
    snapshots : dict[int, np.ndarray]
        Copias de w gravadas ao final dos episodios pedidos (1-indexados).
    """
    rng = np.random.default_rng(semente)
    env = criar_ambiente(max_passos=max_passos)

    codificador = TileCoder(
        limites=LIMITES_MOUNTAINCAR,
        grade=grade,
        n_tilings=n_tilings,
        n_acoes=N_ACOES_MOUNTAINCAR,
    )

    # Inicializacao otimista: w = 0 => q_hat(s, a, w) = 0, acima dos retornos
    # negativos do MountainCar (R_{t+1} = -1 por passo).
    # Mantemos uma visao (n_acoes, celulas_por_acao) sobre o mesmo vetor w,
    # evitando alocacoes repetidas no laco interno.
    w = np.zeros(codificador.n_caracteristicas, dtype=np.float64)
    w_acoes = [
        [0.0] * codificador.celulas_por_acao for _ in range(N_ACOES_MOUNTAINCAR)
    ]

    # Regra de escala do Tile Coding (S&B § 9.5.4): dividir pela norma ||x||^2 = m
    alpha = alpha_total / n_tilings

    passos_por_ep = np.empty(episodios, dtype=np.int64)
    alvos_snapshot = set(episodios_snapshot)
    snapshots: dict[int, np.ndarray] = {}

    def _copiar_pesos_para_array() -> np.ndarray:
        for a_idx in range(N_ACOES_MOUNTAINCAR):
            ini = a_idx * codificador.celulas_por_acao
            fim = ini + codificador.celulas_por_acao
            w[ini:fim] = w_acoes[a_idx]
        return w.copy()

    w0, w1, w2 = w_acoes[0], w_acoes[1], w_acoes[2]
    indices_estado = codificador.indices_ativos_estado

    try:
        for ep in range(episodios):
            S, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            ativos_S = indices_estado(S)
            q0 = sum(w0[i] for i in ativos_S)
            q1 = sum(w1[i] for i in ativos_S)
            q2 = sum(w2[i] for i in ativos_S)
            A = escolher_acao_eps_gulosa((q0, q1, q2), epsilon, rng)
            q_atual = q0 if A == 0 else (q1 if A == 1 else q2)

            passos = 0
            while True:
                S_prox, R_prox, terminated, truncated, _ = env.step(A)
                passos += 1

                w_A = w_acoes[A]
                if terminated:
                    # Estado terminal real: nao ha valor futuro (alvo = R_{t+1})
                    passo_delta = alpha * (float(R_prox) - q_atual)
                    for idx in ativos_S:
                        w_A[idx] += passo_delta
                    break

                ativos_S_prox = indices_estado(S_prox)
                q0_p = sum(w0[i] for i in ativos_S_prox)
                q1_p = sum(w1[i] for i in ativos_S_prox)
                q2_p = sum(w2[i] for i in ativos_S_prox)
                A_prox = escolher_acao_eps_gulosa((q0_p, q1_p, q2_p), epsilon, rng)
                q_prox = q0_p if A_prox == 0 else (q1_p if A_prox == 1 else q2_p)

                # Atualizacao semi-gradiente TD(0) com bootstrapping
                passo_delta = alpha * (float(R_prox) + gamma * q_prox - q_atual)
                for idx in ativos_S:
                    w_A[idx] += passo_delta

                if truncated:
                    # Limite de tempo atingido: atualizou com bootstrapping acima,
                    # agora encerra o episodio sem zerar o alvo indevidamente.
                    break

                S = S_prox
                A = A_prox
                ativos_S = ativos_S_prox
                # Recalcula q_atual se A_prox == A e compartilhou ladrilhos com S
                q_atual = sum(w_acoes[A][i] for i in ativos_S)

            passos_por_ep[ep] = passos
            if (ep + 1) in alvos_snapshot:
                snapshots[ep + 1] = _copiar_pesos_para_array()
    finally:
        env.close()

    w_final = _copiar_pesos_para_array()
    return passos_por_ep, w_final, codificador, snapshots


def avaliar_politica_aleatoria(
    episodios: int = 500, max_passos: int = 1000, semente: int = 42
) -> np.ndarray:
    """Linha de base obrigatoria: escolhe acoes uniformemente ao acaso."""
    rng = np.random.default_rng(semente)
    env = criar_ambiente(max_passos=max_passos)
    passos_por_ep = np.empty(episodios, dtype=np.int64)
    try:
        for ep in range(episodios):
            env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            passos = 0
            while True:
                A = int(rng.integers(N_ACOES_MOUNTAINCAR))
                _, _, terminated, truncated, _ = env.step(A)
                passos += 1
                if terminated or truncated:
                    break
            passos_por_ep[ep] = passos
    finally:
        env.close()
    return passos_por_ep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodios", type=int, default=500, help="numero de episodios de treino")
    ap.add_argument("--tilings", type=int, default=8, help="numero m de grades deslocadas")
    ap.add_argument("--grade", type=int, default=8, help="divisoes por dimensao em cada grade")
    ap.add_argument(
        "--alfa-total",
        type=float,
        default=0.5,
        help="passo efetivo alpha * m (o passo por tiling sera alfa-total / m)",
    )
    ap.add_argument("--gamma", type=float, default=1.0, help="fator de desconto")
    ap.add_argument("--eps", type=float, default=0.0, help="exploracao epsilon-gulosa")
    ap.add_argument("--max-passos", type=int, default=1000, help="limite de passos por episodio")
    ap.add_argument("--semente", type=int, default=42, help="semente aleatoria")
    args = ap.parse_args()

    passos, _, codificador, _ = treinar_sarsa_semigradiente(
        episodios=args.episodios,
        n_tilings=args.tilings,
        grade=(args.grade, args.grade),
        alpha_total=args.alfa_total,
        gamma=args.gamma,
        epsilon=args.eps,
        max_passos=args.max_passos,
        semente=args.semente,
    )

    mem_kb = codificador.memoria_bytes(np.float32) / 1024.0
    print(
        f"MountainCar-v0 · SARSA semi-gradiente · m={args.tilings} tilings "
        f"({args.grade}x{args.grade}) · alpha={args.alfa_total/args.tilings:.4f} "
        f"(alpha*m={args.alfa_total:g}) · eps={args.eps:g} · semente={args.semente}"
    )
    print(
        f"Parametros |w| = {codificador.n_caracteristicas} "
        f"({mem_kb:.1f} KiB em float32) · custo por passo = {args.tilings} somas"
    )
    print(f"Passos medios (primeiros 50 eps): {passos[:50].mean():.1f}")
    print(f"Passos medios (ultimos 50 eps):   {passos[-50:].mean():.1f}")
    print(f"Melhor episodio:                  {passos.min()} passos")


if __name__ == "__main__":
    main()
