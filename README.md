# Reinforcement Learning — PPGI071 (UFAL)

Repositório de estudos e materiais demonstrativos desenvolvidos para a disciplina **PPGI071 — Aprendizado por Reforço** (Mestrado em Informática, Instituto de Computação — UFAL), com foco em fundamentos formais, implementações didáticas do zero e aplicações voltadas a controle de sistemas físicos e *Edge AI*.

**Autor:** Roberto da Silva Dourado Vasconcelos · `2026.2`

---

## Materiais

| Código | Tema | Ambiente | Referência | Links |
|---|---|---|---|---|
| **B2** | SARSA Semi-Gradiente com *Tile Coding* | `MountainCar-v0` | Sutton & Barto (2018), §§ 10.1–10.2 (e §§ 9.5.4–9.6) | [Material (README)](./B2-sarsa-tile-coding/README.md) · [Scripts](./B2-sarsa-tile-coding/scripts/) · [Guia dos scripts](./B2-sarsa-tile-coding/scripts/README.md) · [requirements.txt](./B2-sarsa-tile-coding/requirements.txt) |

## Execução rápida (B2)

```bash
cd B2-sarsa-tile-coding
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python scripts/sarsa_tile_coding.py
python scripts/sarsa_tile_coding_experimentos.py
python scripts/sarsa_tile_coding_demo_visual.py
```

---

## Licença

Publicado sob a licença [MIT](./LICENSE).
