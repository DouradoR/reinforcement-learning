"""
Experimentos do material P1 (B2) — SARSA semi-gradiente com Tile Coding no MountainCar-v0.

Importa a implementacao didatica de `sarsa_tile_coding.py` e gera tres figuras
em ../media/, cada uma respondendo a uma pergunta concreta:

    ablacao     Politica aleatoria x grade unica (m=1) x Tile Coding (m=8)
                com media e faixa de +/- 1 desvio padrao entre sementes.
    superficie  Superficie de custo-para-ir -max_a q_hat(s, a, w) nos episodios
                12, 100 e 500 (analogo a Figura 10.1 do Sutton & Barto).
    varredura   Passos medios por episodio x taxa efetiva (alpha * m) para
                m in {1, 4, 8, 16} — curva em U (S&B Eq. 9.19, Figs. 10.2 e 10.4).

Requer numpy, gymnasium e matplotlib (dispensavel com --sem-figura).

Usar:
    python sarsa_tile_coding_experimentos.py
    python sarsa_tile_coding_experimentos.py --rapido
    python sarsa_tile_coding_experimentos.py --experimento ablacao --sementes 10
    python sarsa_tile_coding_experimentos.py --rapido --sem-figura
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from sarsa_tile_coding import (
    LIMITES_MOUNTAINCAR,
    avaliar_politica_aleatoria,
    treinar_sarsa_semigradiente,
)

DIR_MEDIA = Path(__file__).resolve().parent.parent / "media"


def _importar_pyplot():
    """Importa matplotlib em modo headless (Agg) para salvar figuras sem GUI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def experimento_ablacao(
    sementes: int,
    episodios: int,
    max_passos: int,
    semente_base: int,
    alpha_total: float = 0.5,
    salvar_figura: bool = True,
) -> dict[str, np.ndarray]:
    """Experimento 1: aleatoria x grade unica (m=1) x Tile Coding (m=8)."""
    print(
        f"\n[1/3] Ablacao (MountainCar-v0 · {sementes} sementes · {episodios} episodios · "
        f"alpha*m={alpha_total:g})"
    )

    resultados: dict[str, np.ndarray] = {}
    configuracoes = [
        ("Politica aleatoria (baseline)", "aleatoria"),
        ("Grade unica (m=1, 8x8)", 1),
        ("Tile Coding (m=8, 8x8)", 8),
    ]

    for rotulo, modo in configuracoes:
        matriz = np.empty((sementes, episodios), dtype=np.float64)
        for i in range(sementes):
            s = semente_base + i * 101
            if modo == "aleatoria":
                matriz[i] = avaliar_politica_aleatoria(
                    episodios=episodios, max_passos=max_passos, semente=s
                )
            else:
                passos, _, _, _ = treinar_sarsa_semigradiente(
                    episodios=episodios,
                    n_tilings=int(modo),
                    grade=(8, 8),
                    alpha_total=alpha_total,
                    gamma=1.0,
                    epsilon=0.0,
                    max_passos=max_passos,
                    semente=s,
                )
                matriz[i] = passos
        resultados[rotulo] = matriz
        ult50 = matriz[:, -50:].mean(axis=1)
        todos = matriz.mean(axis=1)
        print(
            f"  {rotulo:<32} | media geral: {todos.mean():6.1f} +/- {todos.std():5.1f} "
            f"| ult. 50 eps: {ult50.mean():6.1f} +/- {ult50.std():5.1f}"
        )

    if not salvar_figura:
        return resultados

    plt = _importar_pyplot()

    DIR_MEDIA.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    eps_x = np.arange(1, episodios + 1)

    estilos = {
        "Politica aleatoria (baseline)": ("#7f7f7f", "--"),
        "Grade unica (m=1, 8x8)": ("#d62728", "-"),
        "Tile Coding (m=8, 8x8)": ("#1f77b4", "-"),
    }

    for rotulo, matriz in resultados.items():
        cor, ls = estilos[rotulo]
        media = matriz.mean(axis=0)
        desvio = matriz.std(axis=0)
        ax.plot(eps_x, media, color=cor, ls=ls, lw=1.6, label=rotulo)
        ax.fill_between(
            eps_x,
            np.maximum(media - desvio, 0.0),
            np.minimum(media + desvio, max_passos),
            color=cor,
            alpha=0.18,
        )

    ax.set_xlabel("Episodio")
    ax.set_ylabel("Passos ate o topo (-G_0)")
    ax.set_ylim(0, max_passos + 50)
    ax.set_title(
        f"MountainCar-v0 — Ablacao do Tile Coding "
        f"(media +/- 1 d.p., {sementes} sementes, alpha*m = {alpha_total:g})",
        pad=26,
    )
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
    )
    ax.grid(alpha=0.25, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)

    caminho = DIR_MEDIA / "curva_aprendizado_ablacao.png"
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  -> Figura salva em {caminho}")
    return resultados


def experimento_superficie(
    episodios: int,
    max_passos: int,
    semente_base: int,
    alpha_total: float = 0.5,
    salvar_figura: bool = True,
) -> dict[int, np.ndarray]:
    """Experimento 2: superficie de custo-para-ir -max_a q_hat(s, a, w)."""
    if episodios < 1:
        raise ValueError("episodios deve ser pelo menos 1.")
    candidatos = (12, min(100, episodios // 2), episodios)
    marcos = tuple(sorted({ep for ep in candidatos if 1 <= ep <= episodios}))
    if not marcos:
        marcos = (episodios,)
    print(f"\n[2/3] Superficie de custo-para-ir (episodios {marcos}, m=8, semente={semente_base})")

    passos, _, codificador, snapshots = treinar_sarsa_semigradiente(
        episodios=episodios,
        n_tilings=8,
        grade=(8, 8),
        alpha_total=alpha_total,
        gamma=1.0,
        epsilon=0.0,
        max_passos=max_passos,
        semente=semente_base,
        episodios_snapshot=marcos,
    )
    for ep in marcos:
        print(f"  Episodio {ep:>4}: {passos[ep - 1]} passos")

    if not salvar_figura:
        return snapshots

    plt = _importar_pyplot()

    DIR_MEDIA.mkdir(parents=True, exist_ok=True)
    n_pontos = 45
    posicoes = np.linspace(LIMITES_MOUNTAINCAR[0][0], LIMITES_MOUNTAINCAR[0][1], n_pontos)
    velocidades = np.linspace(LIMITES_MOUNTAINCAR[1][0], LIMITES_MOUNTAINCAR[1][1], n_pontos)
    X, V = np.meshgrid(posicoes, velocidades)

    fig = plt.figure(figsize=(14.5, 4.6))
    for idx, ep in enumerate(marcos, start=1):
        w_ep = snapshots[ep]
        Z = np.empty_like(X)
        for i in range(n_pontos):
            for j in range(n_pontos):
                vals = codificador.valores_todas_acoes(np.array([X[i, j], V[i, j]]), w_ep)
                Z[i, j] = -vals.max()

        ax = fig.add_subplot(1, len(marcos), idx, projection="3d")
        ax.plot_surface(
            X,
            V,
            Z,
            cmap="viridis",
            edgecolor="none",
            alpha=0.92,
            antialiased=True,
        )
        ax.set_title(f"Episodio {ep} ({passos[ep - 1]} passos)", pad=8)
        ax.set_xlabel("Posicao x", labelpad=6)
        ax.set_ylabel("Velocidade v", labelpad=8)
        ax.set_zlabel("Custo-para-ir", labelpad=6)
        ax.view_init(elev=28, azim=-125)
        ax.tick_params(labelsize=8)

    fig.suptitle(
        "Superficie de custo-para-ir: -max_a q_hat(s, a, w) com SARSA semi-gradiente (m=8)",
        y=0.99,
    )
    fig.tight_layout()
    caminho = DIR_MEDIA / "superficie_custo_para_ir.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  -> Figura salva em {caminho}")
    return snapshots


def experimento_varredura(
    sementes: int,
    episodios: int,
    max_passos: int,
    semente_base: int,
    salvar_figura: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Experimento 3: varredura de alpha * m para m in {1, 4, 8, 16}."""
    tilings_lista = (1, 4, 8, 16)
    alfas_totais = np.array([0.1, 0.2, 0.4, 0.6, 0.9, 1.3, 1.7], dtype=np.float64)
    print(
        f"\n[3/3] Varredura de hiperparametros ({sementes} sementes · {episodios} episodios · "
        f"m={tilings_lista})"
    )

    resumo: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    memorias_kb: dict[int, float] = {}

    for m in tilings_lista:
        medias = np.empty(len(alfas_totais), dtype=np.float64)
        desvios = np.empty(len(alfas_totais), dtype=np.float64)
        for j, alpha_total in enumerate(alfas_totais):
            medias_sementes = np.empty(sementes, dtype=np.float64)
            for i in range(sementes):
                passos, _, cod, _ = treinar_sarsa_semigradiente(
                    episodios=episodios,
                    n_tilings=m,
                    grade=(8, 8),
                    alpha_total=float(alpha_total),
                    gamma=1.0,
                    epsilon=0.0,
                    max_passos=max_passos,
                    semente=semente_base + i * 101,
                )
                medias_sementes[i] = passos.mean()
                memorias_kb[m] = cod.memoria_bytes(np.float32) / 1024.0
            medias[j] = medias_sementes.mean()
            desvios[j] = medias_sementes.std()

        resumo[m] = (medias, desvios)
        melhor_idx = int(np.argmin(medias))
        print(
            f"  m={m:>2} ({memorias_kb[m]:5.1f} KiB f32) | "
            f"melhor alpha*m = {alfas_totais[melhor_idx]:.1f} "
            f"-> {medias[melhor_idx]:6.1f} +/- {desvios[melhor_idx]:4.1f} passos/ep"
        )

    if not salvar_figura:
        return resumo

    plt = _importar_pyplot()

    DIR_MEDIA.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    cores = {1: "#d62728", 4: "#ff7f0e", 8: "#1f77b4", 16: "#2ca02c"}
    marcadores = {1: "s", 4: "^", 8: "o", 16: "D"}

    for m in tilings_lista:
        medias, desvios = resumo[m]
        cor = cores[m]
        rotulo = f"m = {m} ({memorias_kb[m]:.1f} KiB em float32)"
        ax.plot(
            alfas_totais,
            medias,
            color=cor,
            marker=marcadores[m],
            lw=1.7,
            ms=6,
            label=rotulo,
        )
        ax.fill_between(
            alfas_totais,
            np.maximum(medias - desvios, 1.0),
            np.minimum(medias + desvios, max_passos),
            color=cor,
            alpha=0.14,
        )

    ax.set_yscale("log")
    ax.set_yticks([150, 200, 300, 500, 700, 1000])
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(120, max_passos + 120)
    ax.set_xlabel("Taxa de aprendizado efetiva (alpha * m)")
    ax.set_ylabel(f"Passos medios por episodio — escala log (primeiros {episodios} eps)")
    ax.set_title(
        f"Varredura de alpha * m e numero de tilings m "
        f"(media +/- 1 d.p., {sementes} sementes)",
        pad=46,
    )
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
    )
    ax.grid(alpha=0.25, linestyle=":", which="both")
    ax.spines[["top", "right"]].set_visible(False)

    caminho = DIR_MEDIA / "varredura_alfa_tilings.png"
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    print(f"  -> Figura salva em {caminho}")
    return resumo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--experimento",
        choices=("todos", "ablacao", "superficie", "varredura"),
        default="todos",
        help="qual experimento rodar",
    )
    ap.add_argument("--sementes", type=int, default=10, help="sementes na ablacao")
    ap.add_argument(
        "--sementes-varredura",
        type=int,
        default=5,
        help="sementes por ponto na varredura de hiperparametros",
    )
    ap.add_argument("--episodios", type=int, default=500, help="episodios na ablacao e superficie")
    ap.add_argument(
        "--episodios-varredura",
        type=int,
        default=250,
        help="episodios por configuracao na varredura de hiperparametros",
    )
    ap.add_argument("--max-passos", type=int, default=1000, help="teto de passos por episodio")
    ap.add_argument("--semente", type=int, default=202601, help="semente base")
    ap.add_argument(
        "--rapido",
        action="store_true",
        help="modo reduzido para teste rapido (3 sementes, 200/100 eps)",
    )
    ap.add_argument("--sem-figura", action="store_true", help="nao salva arquivos PNG")
    args = ap.parse_args()

    sementes_ab = 3 if args.rapido else args.sementes
    sementes_var = 3 if args.rapido else args.sementes_varredura
    episodios = 200 if args.rapido else args.episodios
    episodios_var = 100 if args.rapido else args.episodios_varredura
    salvar = not args.sem_figura

    t0 = time.perf_counter()
    if args.experimento in ("todos", "ablacao"):
        experimento_ablacao(
            sementes=sementes_ab,
            episodios=episodios,
            max_passos=args.max_passos,
            semente_base=args.semente,
            salvar_figura=salvar,
        )
    if args.experimento in ("todos", "superficie"):
        experimento_superficie(
            episodios=episodios,
            max_passos=args.max_passos,
            semente_base=args.semente,
            salvar_figura=salvar,
        )
    if args.experimento in ("todos", "varredura"):
        experimento_varredura(
            sementes=sementes_var,
            episodios=episodios_var,
            max_passos=args.max_passos,
            semente_base=args.semente,
            salvar_figura=salvar,
        )

    dt = time.perf_counter() - t0
    print(f"\nConcluido em {dt:.1f}s.")


if __name__ == "__main__":
    main()
