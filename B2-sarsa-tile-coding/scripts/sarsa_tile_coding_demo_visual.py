"""
Demonstracao visual ao vivo do metodo B2 — SARSA semi-gradiente com Tile Coding.

Exibe dois paineis sincronizados em tempo real durante o aprendizado no
MountainCar-v0, sem exigir pygame (usa apenas numpy, gymnasium e matplotlib):

    Esquerda  O carro na montanha y = sin(3x), seta da acao A_t (-1, 0, +1),
              rastro recente, bandeira do objetivo (x = 0.5) e telemetria
              (episodio, passo t, posicao, velocidade, erro TD e q_hat).
    Direita   Superficie 3D de custo-para-ir -max_a q_hat(s, a, w) (Fig. 10.1
              de Sutton & Barto, § 10.1) se escavando ao vivo, com marcador e
              rastro indicando onde o carro esta na superficie naquele instante.

Por padrao, anima episodios-marco (1, 12, 50, 150, 300) enquanto treina rapido
entre eles — ideal para ver a evolucao completa em poucos segundos. Use
`--todos-episodios` para acompanhar continuamente ou `--salvar-gif` para gerar
uma animacao portavel (usa Pillow, ja instalado com matplotlib).

Usar:
    python sarsa_tile_coding_demo_visual.py
    python sarsa_tile_coding_demo_visual.py --episodios-animados 1 12 100 300
    python sarsa_tile_coding_demo_visual.py --todos-episodios --episodios 30
    python sarsa_tile_coding_demo_visual.py --salvar-gif demo.gif --sem-janela
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from sarsa_tile_coding import (
    LIMITES_MOUNTAINCAR,
    N_ACOES_MOUNTAINCAR,
    TileCoder,
    criar_ambiente,
    escolher_acao_eps_gulosa,
)

ROTULOS_ACAO = {
    0: "Esquerda (-1)",
    1: "Neutro (0)",
    2: "Direita (+1)",
}
CORES_ACAO = {
    0: "#d62728",
    1: "#7f7f7f",
    2: "#2ca02c",
}


def altura_montanha(x: np.ndarray | float) -> np.ndarray | float:
    """Perfil visual do vale no MountainCar-v0: y(x) = sin(3x)."""
    return np.sin(3.0 * x)


def calcular_superficie_custo(
    codificador: TileCoder,
    w_acoes: list[list[float]],
    malha_x: np.ndarray,
    malha_v: np.ndarray,
) -> np.ndarray:
    """Calcula Z = -max_a q_hat(s, a, w) sobre a grade 2D (posicao, velocidade)."""
    w0, w1, w2 = w_acoes[0], w_acoes[1], w_acoes[2]
    indices_estado = codificador.indices_ativos_estado
    n_lin, n_col = malha_x.shape
    Z = np.empty((n_lin, n_col), dtype=np.float64)
    for i in range(n_lin):
        for j in range(n_col):
            ativos = indices_estado((malha_x[i, j], malha_v[i, j]))
            q0 = sum(w0[k] for k in ativos)
            q1 = sum(w1[k] for k in ativos)
            q2 = sum(w2[k] for k in ativos)
            max_q = q0 if q0 >= q1 else q1
            if q2 > max_q:
                max_q = q2
            Z[i, j] = -max_q
    return Z


def custo_no_estado(
    codificador: TileCoder, w_acoes: list[list[float]], s: np.ndarray
) -> float:
    """Retorna o custo-para-ir -max_a q_hat(s, a, w) em um unico estado s."""
    ativos = codificador.indices_ativos_estado(s)
    q0 = sum(w_acoes[0][k] for k in ativos)
    q1 = sum(w_acoes[1][k] for k in ativos)
    q2 = sum(w_acoes[2][k] for k in ativos)
    max_q = q0 if q0 >= q1 else q1
    if q2 > max_q:
        max_q = q2
    return -max_q


def rodar_demo_visual(
    episodios: int = 300,
    episodios_animados: tuple[int, ...] = (1, 12, 50, 150, 300),
    todos_episodios: bool = False,
    n_tilings: int = 8,
    grade: tuple[int, int] = (8, 8),
    alpha_total: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.0,
    max_passos: int = 1000,
    semente: int = 202601,
    pausa: float = 0.02,
    pular_passos: int = 3,
    atualizar_superficie: int = 20,
    salvar_gif: str | None = None,
    salvar_frame: str | None = None,
    sem_janela: bool = False,
) -> None:
    """Executa o treino e anima ao vivo o carro e a superficie de custo-para-ir."""
    import matplotlib

    if sem_janela:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    if not sem_janela:
        backend_atual = matplotlib.get_backend().lower()
        backends_nao_interativos = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
        if backend_atual in backends_nao_interativos:
            print(
                f"Aviso: backend Matplotlib '{matplotlib.get_backend()}' nao e interativo "
                "(ambiente sem GUI ou sem python3-tk). Executando em modo --sem-janela."
            )
            sem_janela = True

    rng = np.random.default_rng(semente)
    env = criar_ambiente(max_passos=max_passos)

    codificador = TileCoder(
        limites=LIMITES_MOUNTAINCAR,
        grade=grade,
        n_tilings=n_tilings,
        n_acoes=N_ACOES_MOUNTAINCAR,
    )
    w_acoes = [
        [0.0] * codificador.celulas_por_acao for _ in range(N_ACOES_MOUNTAINCAR)
    ]
    w0, w1, w2 = w_acoes[0], w_acoes[1], w_acoes[2]
    indices_estado = codificador.indices_ativos_estado
    alpha = alpha_total / n_tilings

    alvos_animacao = (
        set(range(1, episodios + 1))
        if todos_episodios
        else {ep for ep in episodios_animados if 1 <= ep <= episodios}
    )
    if not alvos_animacao:
        alvos_animacao = {1, episodios}

    # Malha da montanha (esquerda) e da superficie 3D (direita)
    xs_montanha = np.linspace(LIMITES_MOUNTAINCAR[0][0], LIMITES_MOUNTAINCAR[0][1], 240)
    ys_montanha = altura_montanha(xs_montanha)
    n_malha = 26
    malha_pos = np.linspace(LIMITES_MOUNTAINCAR[0][0], LIMITES_MOUNTAINCAR[0][1], n_malha)
    malha_vel = np.linspace(LIMITES_MOUNTAINCAR[1][0], LIMITES_MOUNTAINCAR[1][1], n_malha)
    X_grid, V_grid = np.meshgrid(malha_pos, malha_vel)

    if not sem_janela:
        plt.ion()

    fig = plt.figure(figsize=(13.5, 5.6))
    ax_car = fig.add_subplot(1, 2, 1)
    ax_surf = fig.add_subplot(1, 2, 2, projection="3d")

    # Configuracao fixa do painel do carro na montanha
    ax_car.plot(xs_montanha, ys_montanha, color="#2c3e50", lw=2.4)
    ax_car.fill_between(xs_montanha, ys_montanha, -1.25, color="#dce4ec", alpha=0.55)
    # Bandeira no topo (x = 0.5)
    y_bandeira = float(altura_montanha(0.5))
    ax_car.plot([0.5, 0.5], [y_bandeira, y_bandeira + 0.35], color="#222222", lw=2.0)
    ax_car.scatter([0.5], [y_bandeira + 0.35], marker=">", s=120, color="#e67e22", zorder=6)
    ax_car.text(0.5, y_bandeira + 0.42, "Objetivo\n(x = 0.5)", ha="center", va="bottom", fontsize=8.5)

    (linha_rastro_car,) = ax_car.plot([], [], color="#e74c3c", lw=2.0, alpha=0.55, zorder=4)
    (ponto_car,) = ax_car.plot([], [], "o", color="#c0392b", ms=12, mec="white", mew=1.5, zorder=7)
    seta_acao = ax_car.annotate(
        "",
        xy=(0.0, 0.0),
        xytext=(0.0, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=2.5, color="#2ca02c"),
        zorder=8,
    )
    texto_hud = ax_car.text(
        0.02,
        0.97,
        "",
        transform=ax_car.transAxes,
        va="top",
        ha="left",
        fontsize=9.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        zorder=9,
    )
    ax_car.set_xlim(-1.25, 0.65)
    ax_car.set_ylim(-1.18, 1.55)
    ax_car.set_xlabel("Posicao x")
    ax_car.set_ylabel("Altura do vale sin(3x)")
    ax_car.set_title("Carro na montanha (ao vivo)")
    ax_car.grid(alpha=0.25, linestyle=":")
    ax_car.spines[["top", "right"]].set_visible(False)

    # Elementos dinamicos do painel 3D
    superficie_artist = None
    (linha_rastro_3d,) = ax_surf.plot([], [], [], color="#e74c3c", lw=2.0, alpha=0.85, zorder=9)
    (ponto_3d,) = ax_surf.plot([], [], [], "o", color="#ff1e1e", ms=8.5, mec="white", mew=1.2, zorder=10)

    def _configurar_eixos_3d(z_max: float) -> None:
        ax_surf.set_xlim(LIMITES_MOUNTAINCAR[0][0], LIMITES_MOUNTAINCAR[0][1])
        ax_surf.set_ylim(LIMITES_MOUNTAINCAR[1][0], LIMITES_MOUNTAINCAR[1][1])
        ax_surf.set_zlim(0.0, max(10.0, z_max * 1.12))
        ax_surf.set_xlabel("Posicao x", labelpad=6)
        ax_surf.set_ylabel("Velocidade v", labelpad=8)
        ax_surf.set_zlabel("Custo-para-ir", labelpad=6)
        ax_surf.view_init(elev=28, azim=-125)
        ax_surf.tick_params(labelsize=8)

    frames_gif: list[np.ndarray] = []

    def _capturar_frame_rgb() -> np.ndarray:
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        return buf[:, :, :3].copy()

    def _atualizar_quadro(
        ep: int,
        passo: int,
        S: np.ndarray,
        A: int,
        q_atual: float,
        erro_td: float,
        rastro_x: list[float],
        rastro_v: list[float],
        rastro_z: list[float],
        Z_atual: np.ndarray,
        redesenhar_superficie: bool,
        alcancou_topo: bool = False,
    ) -> bool:
        nonlocal superficie_artist

        if not sem_janela and not plt.fignum_exists(fig.number):
            return False

        x_t, v_t = float(S[0]), float(S[1])
        y_t = float(altura_montanha(x_t))

        # Atualiza painel esquerdo (carro + rastro + seta de acao)
        ponto_car.set_data([x_t], [y_t])
        linha_rastro_car.set_data(rastro_x, [float(altura_montanha(rx)) for rx in rastro_x])

        direcao = A - 1  # -1 (esquerda), 0 (neutro), +1 (direita)
        if direcao != 0:
            dx = 0.17 * direcao
            dy = 3.0 * np.cos(3.0 * x_t) * dx
            norma = float(np.hypot(dx, dy))
            dx, dy = 0.22 * dx / norma, 0.22 * dy / norma
            seta_acao.set_visible(True)
            seta_acao.xy = (x_t + dx, y_t + dy)
            seta_acao.set_position((x_t, y_t))
            seta_acao.arrow_patch.set_color(CORES_ACAO[A])
        else:
            seta_acao.set_visible(False)

        status = "  [TOPO ALCANCADO!]" if alcancou_topo else ""
        texto_hud.set_text(
            f"Episodio:   {ep:>3d} / {episodios}{status}\n"
            f"Passo t:    {passo:>4d}\n"
            f"Posicao x:  {x_t:+.3f}   Vel. v: {v_t:+.4f}\n"
            f"Acao A_t:   {ROTULOS_ACAO[A]}\n"
            f"q_hat:      {q_atual:+7.2f}  Erro TD: {erro_td:+.2f}"
        )

        # Atualiza painel direito (superficie 3D + posicao atual do carro nela)
        if redesenhar_superficie or superficie_artist is None:
            if superficie_artist is not None:
                superficie_artist.remove()
            superficie_artist = ax_surf.plot_surface(
                X_grid,
                V_grid,
                Z_atual,
                cmap="viridis",
                edgecolor="none",
                alpha=0.82,
                antialiased=True,
            )
            _configurar_eixos_3d(float(Z_atual.max()))
            ax_surf.set_title(f"Custo-para-ir -max_a q_hat(s,a,w) · Ep. {ep} (t={passo})")

        z_t = rastro_z[-1]
        linha_rastro_3d.set_data_3d(rastro_x, rastro_v, rastro_z)
        ponto_3d.set_data_3d([x_t], [v_t], [z_t])

        fig.suptitle(
            f"SARSA Semi-Gradiente com Tile Coding (m={n_tilings}, alpha*m={alpha_total:g}) — Ao Vivo",
            fontsize=12,
            y=0.98,
        )

        if salvar_gif is not None:
            frames_gif.append(_capturar_frame_rgb())

        if not sem_janela:
            fig.canvas.draw_idle()
            plt.pause(pausa)

        return True

    Z_atual = calcular_superficie_custo(codificador, w_acoes, X_grid, V_grid)
    encerrado_usuario = False

    print(
        f"Demo visual · MountainCar-v0 · {episodios} episodios · "
        f"episodios animados: {sorted(alvos_animacao)}"
    )

    try:
        for ep in range(1, episodios + 1):
            animar_ep = ep in alvos_animacao
            S, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            ativos_S = indices_estado(S)
            q0 = sum(w0[i] for i in ativos_S)
            q1 = sum(w1[i] for i in ativos_S)
            q2 = sum(w2[i] for i in ativos_S)
            A = escolher_acao_eps_gulosa((q0, q1, q2), epsilon, rng)
            q_atual = q0 if A == 0 else (q1 if A == 1 else q2)

            if animar_ep:
                Z_atual = calcular_superficie_custo(codificador, w_acoes, X_grid, V_grid)
                rastro_x = [float(S[0])]
                rastro_v = [float(S[1])]
                rastro_z = [custo_no_estado(codificador, w_acoes, S)]
                ok = _atualizar_quadro(
                    ep, 0, S, A, q_atual, 0.0, rastro_x, rastro_v, rastro_z, Z_atual, True
                )
                if not ok:
                    encerrado_usuario = True
                    break

            passos = 0
            while True:
                S_prox, R_prox, terminated, truncated, _ = env.step(A)
                passos += 1

                w_A = w_acoes[A]
                if terminated:
                    erro_td = float(R_prox) - q_atual
                    passo_delta = alpha * erro_td
                    for idx in ativos_S:
                        w_A[idx] += passo_delta
                    if animar_ep:
                        Z_atual = calcular_superficie_custo(codificador, w_acoes, X_grid, V_grid)
                        rastro_x.append(float(S_prox[0]))
                        rastro_v.append(float(S_prox[1]))
                        rastro_z.append(0.0)
                        ok = _atualizar_quadro(
                            ep,
                            passos,
                            S_prox,
                            A,
                            0.0,
                            erro_td,
                            rastro_x[-45:],
                            rastro_v[-45:],
                            rastro_z[-45:],
                            Z_atual,
                            True,
                            alcancou_topo=True,
                        )
                        if not ok:
                            encerrado_usuario = True
                        elif not sem_janela:
                            plt.pause(0.45)
                    break

                ativos_S_prox = indices_estado(S_prox)
                q0_p = sum(w0[i] for i in ativos_S_prox)
                q1_p = sum(w1[i] for i in ativos_S_prox)
                q2_p = sum(w2[i] for i in ativos_S_prox)
                A_prox = escolher_acao_eps_gulosa((q0_p, q1_p, q2_p), epsilon, rng)
                q_prox = q0_p if A_prox == 0 else (q1_p if A_prox == 1 else q2_p)

                erro_td = float(R_prox) + gamma * q_prox - q_atual
                passo_delta = alpha * erro_td
                for idx in ativos_S:
                    w_A[idx] += passo_delta

                if animar_ep:
                    rastro_x.append(float(S_prox[0]))
                    rastro_v.append(float(S_prox[1]))
                    rastro_z.append(custo_no_estado(codificador, w_acoes, S_prox))
                    redesenhar_surf = (passos % atualizar_superficie == 0)
                    if redesenhar_surf:
                        Z_atual = calcular_superficie_custo(codificador, w_acoes, X_grid, V_grid)
                    if (passos % pular_passos == 0) or redesenhar_surf or truncated:
                        ok = _atualizar_quadro(
                            ep,
                            passos,
                            S_prox,
                            A_prox,
                            q_prox,
                            erro_td,
                            rastro_x[-45:],
                            rastro_v[-45:],
                            rastro_z[-45:],
                            Z_atual,
                            redesenhar_surf,
                        )
                        if not ok:
                            encerrado_usuario = True
                            break

                if truncated:
                    break

                S = S_prox
                A = A_prox
                ativos_S = ativos_S_prox
                q_atual = sum(w_acoes[A][i] for i in ativos_S)

            if encerrado_usuario:
                print("\nJanela fechada pelo usuario; encerrando demonstracao.")
                break

            if animar_ep or ep in (1, 10, 50, 100, 200, episodios):
                marcador = " [animado]" if animar_ep else ""
                print(f"  Episodio {ep:>4d}/{episodios}: {passos:>4d} passos{marcador}")

        if salvar_frame is not None:
            caminho_frame = Path(salvar_frame)
            caminho_frame.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(caminho_frame, dpi=150)
            print(f"Frame salvo em {caminho_frame}")

        if salvar_gif is not None and frames_gif:
            from PIL import Image

            caminho_gif = Path(salvar_gif)
            caminho_gif.parent.mkdir(parents=True, exist_ok=True)
            imgs = [Image.fromarray(f) for f in frames_gif]
            imgs[0].save(
                caminho_gif,
                save_all=True,
                append_images=imgs[1:],
                duration=max(30, int(pausa * 1000 * 2)),
                loop=0,
            )
            print(f"GIF salvo em {caminho_gif} ({len(imgs)} quadros)")

        if not sem_janela and not encerrado_usuario:
            print("\nDemonstracao concluida. Feche a janela grafica para encerrar.")
            plt.ioff()
            plt.show()
    finally:
        env.close()
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodios", type=int, default=300, help="total de episodios de treino")
    ap.add_argument(
        "--episodios-animados",
        type=int,
        nargs="+",
        default=[1, 12, 50, 150, 300],
        help="episodios-marco exibidos em animacao ao vivo",
    )
    ap.add_argument(
        "--todos-episodios",
        action="store_true",
        help="anima todos os episodios continuamente em vez de apenas os marcos",
    )
    ap.add_argument("--tilings", type=int, default=8, help="numero m de grades deslocadas")
    ap.add_argument("--grade", type=int, default=8, help="divisoes por dimensao em cada grade")
    ap.add_argument("--alfa-total", type=float, default=0.5, help="taxa efetiva alpha * m")
    ap.add_argument("--gamma", type=float, default=1.0, help="fator de desconto")
    ap.add_argument("--eps", type=float, default=0.0, help="exploracao epsilon-gulosa")
    ap.add_argument("--max-passos", type=int, default=1000, help="teto de passos por episodio")
    ap.add_argument("--semente", type=int, default=202601, help="semente aleatoria")
    ap.add_argument("--pausa", type=float, default=0.02, help="pausa em segundos entre quadros")
    ap.add_argument(
        "--pular-passos",
        type=int,
        default=3,
        help="desenha 1 quadro a cada k passos dentro do episodio animado",
    )
    ap.add_argument(
        "--atualizar-superficie",
        type=int,
        default=20,
        help="recalcula a superficie 3D a cada k passos durante o episodio animado",
    )
    ap.add_argument(
        "--salvar-gif",
        type=str,
        default=None,
        help="salva a animacao em arquivo GIF (ex.: ../media/demo_ao_vivo.gif)",
    )
    ap.add_argument(
        "--salvar-frame",
        type=str,
        default=None,
        help="salva o ultimo quadro renderizado em PNG",
    )
    ap.add_argument(
        "--sem-janela",
        action="store_true",
        help="executa em modo headless (util junto com --salvar-gif ou --salvar-frame)",
    )
    args = ap.parse_args()

    rodar_demo_visual(
        episodios=args.episodios,
        episodios_animados=tuple(args.episodios_animados),
        todos_episodios=args.todos_episodios,
        n_tilings=args.tilings,
        grade=(args.grade, args.grade),
        alpha_total=args.alfa_total,
        gamma=args.gamma,
        epsilon=args.eps,
        max_passos=args.max_passos,
        semente=args.semente,
        pausa=args.pausa,
        pular_passos=max(1, args.pular_passos),
        atualizar_superficie=max(1, args.atualizar_superficie),
        salvar_gif=args.salvar_gif,
        salvar_frame=args.salvar_frame,
        sem_janela=args.sem_janela,
    )


if __name__ == "__main__":
    main()
