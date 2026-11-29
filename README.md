# pde-blocks

**Partial differential equations as generators of neural network architectures.**

Anwendungsprojekt (Modul 31.1) — B.Sc. Applied Mathematics & Physics, TH Nürnberg, WiSe 2026/27.
Supervisor: Prof. Dr. Elke Wilczok.

## Idea

A residual network computes `Y_{j+1} = Y_j + F(θ_j, Y_j)` — which is a forward Euler step for the ODE `∂_t Y = F(θ(t), Y)`. Reading the procedure backwards, one can start from a PDE and a numerical scheme with known properties, and derive a network block that inherits them: the stability condition of the scheme becomes a constraint on the learning rate and depth, symmetric filters halve the parameter count, multigrid becomes a U-Net.

This project builds a small PyTorch library in which one chooses a PDE and a scheme and obtains a block together with its stability condition, then benchmarks these blocks against standard ResNets.

## Literature

| Paper | Role |
|---|---|
| Alt, Schrader, Augustin, Peter, Weickert (2023), *Connections Between Numerical Algorithms for PDEs and Neural Networks*, JMIV 65 | methodological anchor — the "dictionary" scheme → block |
| Ruthotto, Haber (2020), *Deep Neural Networks Motivated by PDEs*, JMIV 62 | theoretical basis (stability theorems), template for experiments |
| Gu, Huang, Xu (2021), *PDEs is All You Need for Generating Neural Architectures*, arXiv:2103.08313 | historical entry point and motivation |

Reading notes live in [`literature/`](literature/).

## Installation

Requires Python ≥ 3.10.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Milestones

| Milestone | Date | Status |
|---|---|---|
| J1 — Explicit scheme for 1D heat equation and von Neumann stability | 26.11.2026 | 🔄 in progress |
| J2 — Reproducible ResNet baseline on MNIST, papers read | 10.12.2026 | planned |
| J3 — First PDE block tested (`v0.1`) | 17.12.2026 | planned |
| J4 — Symmetric block and stability tool | 23.12.2026 | planned |
| J5 — Core library complete (`v0.2`) and benchmark results | 14.01.2027 | planned |
| J6 — Code freeze (`v1.0`), full report draft | 21.01.2027 | planned |
| J7 — Report submitted, talk given | by 11.02.2027 | planned |

Scope and schedule are to be confirmed with the supervisor.

## License

MIT
