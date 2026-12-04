"""
Codificacao por ladrilhos (Tile Coding) didatica, implementada do zero.

Mapeia um par estado continuo e acao discreta (s, a) para um vetor binario
esparso x(s, a) em {0, 1}^d com exatamente m posicoes iguais a 1 — uma por
grade (tiling) deslocada.

A aproximacao linear do valor de acao fica:

    q_hat(s, a, w) = w^T x(s, a) = soma_{i in F(s, a)} w[i]

onde F(s, a) e o conjunto dos m indices ativos devolvidos por `indices_ativos`.
Como apenas m pesos participam de cada avaliacao e de cada atualizacao, o
custo por passo e O(m) em tempo e memoria — independentemente da resolucao
total das grades.

Referencia:
    Sutton & Barto (2018), Reinforcement Learning: An Introduction, § 9.5.4.
"""

from __future__ import annotations

import numpy as np


class TileCoder:
    """Codificador por m grades deslocadas para estados continuos e acoes discretas.

    Parametros
    ----------
    limites : sequencia de (minimo, maximo)
        Intervalo continuo [min_d, max_d] de cada dimensao do estado s.
    grade : sequencia de int
        Numero de divisoes base por dimensao em cada grade (ex.: (8, 8)).
    n_tilings : int
        Numero m de grades sobrepostas. Quando m = 1, o codificador reduz-se
        a agregacao simples de estados em uma unica grade discreta.
    n_acoes : int
        Numero de acoes discretas |A|. Cada acao recebe seu proprio bloco de
        pesos para manter o vetor x(s, a) disjunto entre acoes.
    deslocamento_assimetrico : bool, padrao=True
        Usa deslocamentos proporcionais a inteiros impares (1, 3, 5, ...)
        conforme Sutton & Barto (§ 9.5.4), evitando alinhamentos diagonais.
    """

    def __init__(
        self,
        limites: list[tuple[float, float]] | tuple[tuple[float, float], ...],
        grade: list[int] | tuple[int, ...],
        n_tilings: int,
        n_acoes: int,
        deslocamento_assimetrico: bool = True,
    ) -> None:
        if n_tilings < 1:
            raise ValueError("n_tilings (m) deve ser pelo menos 1.")
        if n_acoes < 1:
            raise ValueError("n_acoes deve ser pelo menos 1.")
        if len(limites) != len(grade):
            raise ValueError("limites e grade devem ter a mesma dimensionalidade.")

        self.limites = np.asarray(limites, dtype=np.float64)
        self.minimos = self.limites[:, 0]
        self.maximos = self.limites[:, 1]
        self.grade = np.asarray(grade, dtype=np.int64)
        self.n_dim = len(self.grade)
        self.n_tilings = int(n_tilings)
        self.n_acoes = int(n_acoes)

        # Largura de cada ladrilho (tile) em cada dimensao: Delta_d = L_d / n_d
        self.larguras = (self.maximos - self.minimos) / self.grade

        # Com m > 1, o deslocamento em [0, 1) pode empurrar pontos proximos do
        # limite superior para uma celula extra; usar n_d + 1 celulas preserva
        # largura uniforme nas bordas. Para m = 1 (grade unica), bastam n_d.
        self.celulas_por_dim = self.grade + (1 if self.n_tilings > 1 else 0)
        self.max_indice_dim = self.celulas_por_dim - 1

        # Deslocamentos fracionarios em unidades de ladrilho, no intervalo [0, 1)
        ks = np.arange(self.n_tilings, dtype=np.float64)[:, None]
        if deslocamento_assimetrico:
            # Vetor de inteiros impares (1, 3, 5, ...) — Sutton & Barto § 9.5.4
            multiplicadores = (2 * np.arange(self.n_dim, dtype=np.float64) + 1)[None, :]
        else:
            multiplicadores = np.ones((1, self.n_dim), dtype=np.float64)
        self.deslocamentos = np.mod(ks * multiplicadores, self.n_tilings) / self.n_tilings

        # Strides para converter coordenadas (i_0, ..., i_{D-1}) em indice linear
        self.celulas_por_tiling = int(np.prod(self.celulas_por_dim))
        self.strides = np.empty(self.n_dim, dtype=np.int64)
        acumulado = 1
        for d in range(self.n_dim - 1, -1, -1):
            self.strides[d] = acumulado
            acumulado *= int(self.celulas_por_dim[d])

        self.celulas_por_acao = self.n_tilings * self.celulas_por_tiling
        self.n_caracteristicas = self.n_acoes * self.celulas_por_acao

        # Base fixa de cada tiling dentro de uma acao: [0, C, 2C, ..., (m-1)C]
        self._bases_tiling = np.arange(self.n_tilings, dtype=np.int64) * self.celulas_por_tiling

        # Atalhos pre-calculados para o caso 2D (ex.: MountainCar: posicao e velocidade)
        # Usar tuplas escalares evita o overhead de alocar mini-arrays NumPy a cada passo.
        self._eh_2d = self.n_dim == 2
        if self._eh_2d:
            self._min0 = float(self.minimos[0])
            self._min1 = float(self.minimos[1])
            self._inv_larg0 = float(1.0 / self.larguras[0])
            self._inv_larg1 = float(1.0 / self.larguras[1])
            self._max_idx0 = int(self.max_indice_dim[0])
            self._max_idx1 = int(self.max_indice_dim[1])
            self._stride0 = int(self.strides[0])
            self._tilings_2d = tuple(
                (int(self._bases_tiling[k]), float(self.deslocamentos[k, 0]), float(self.deslocamentos[k, 1]))
                for k in range(self.n_tilings)
            )

    def indices_ativos_estado(self, s: np.ndarray) -> list[int] | np.ndarray:
        """Retorna os m indices ativos relativos a acao 0 para o estado s."""
        if self._eh_2d:
            u0 = (float(s[0]) - self._min0) * self._inv_larg0
            u1 = (float(s[1]) - self._min1) * self._inv_larg1
            max0 = self._max_idx0
            max1 = self._max_idx1
            stride0 = self._stride0
            indices: list[int] = []
            for base, d0, d1 in self._tilings_2d:
                i0 = int(u0 + d0)
                if i0 < 0:
                    i0 = 0
                elif i0 > max0:
                    i0 = max0
                i1 = int(u1 + d1)
                if i1 < 0:
                    i1 = 0
                elif i1 > max1:
                    i1 = max1
                indices.append(base + i0 * stride0 + i1)
            return indices

        u = (np.asarray(s, dtype=np.float64) - self.minimos) / self.larguras
        coords = np.floor(u[None, :] + self.deslocamentos).astype(np.int64)
        np.clip(coords, 0, self.max_indice_dim, out=coords)
        return self._bases_tiling + coords @ self.strides

    def indices_ativos(self, s: np.ndarray, a: int) -> np.ndarray:
        """Retorna os m indices ativos de x(s, a) no vetor global de pesos w."""
        base = self.indices_ativos_estado(s)
        deslocamento_acao = int(a) * self.celulas_por_acao
        return np.asarray(base, dtype=np.int64) + deslocamento_acao

    def valores_todas_acoes(self, s: np.ndarray, w: np.ndarray) -> np.ndarray:
        """Calcula [q_hat(s, 0, w), ..., q_hat(s, |A|-1, w)] em uma passagem."""
        base = self.indices_ativos_estado(s)
        w_acoes = w.reshape(self.n_acoes, self.celulas_por_acao)
        return w_acoes[:, base].sum(axis=1)

    def memoria_bytes(self, dtype=np.float64) -> int:
        """Memoria ocupada pelo vetor de pesos w (util para analise de Edge AI)."""
        return self.n_caracteristicas * np.dtype(dtype).itemsize
