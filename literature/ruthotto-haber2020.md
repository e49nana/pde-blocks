# Ruthotto, Haber (2020) — Deep Neural Networks Motivated by Partial Differential Equations

*Journal of Mathematical Imaging and Vision* 62 (2020). Preprint arXiv:1804.04272 (April 2018).
Lars Ruthotto (Emory), Eldad Haber (UBC).

## Thesis in three sentences

A residual network, `Y_{j+1} = Y_j + F(θ_j, Y_j)`, is a forward Euler step (time step 1) for the initial value problem `∂_t Y = F(θ(t), Y)`, `Y(0) = Y_0`; the depth of the network plays the role of the final time `T`. When the layer is a convolution, the 3×3 kernel decomposes into a reaction, a convection and a diffusion term, so a convolutional ResNet is the discretisation of a reaction–convection–diffusion PDE whose coefficients are learned. Reversing the viewpoint, one can start from a PDE with known properties and derive architectures that inherit them: parabolic (dissipative), hyperbolic (energy-preserving) and Hamiltonian (reversible) networks.

## Results I reuse

**The symmetric layer.** `F_sym(θ, Y) = −K(θ)^T σ(N(K(θ)Y, θ))`, with `N` a normalisation and `σ` an increasing activation. Two consequences:
- the second convolution is `−K^T`: the two convolutions share their weights, so the layer has half the parameters;
- the Jacobian is negative semi-definite, so there is a time step `δt` with `max_i |1 + δt λ_i| ≤ 1` (a CFL-type condition).

**Theorem 1 (parabolic, stability).** If `σ` is monotonically increasing, forward propagation is stable: `‖Y(T) − Ỹ(T)‖_F ≤ M ‖Y_0 − Ỹ_0‖_F` with `M` independent of `T`. Proof idea: `∂_t ‖Y − Ỹ‖²_F ≤ 0` by monotonicity of `F_sym`.

**Theorem 2 (hyperbolic, second order in time).** `∂²_t Y = F_sym(θ(t), Y)`, discretised by leapfrog `Y^{j+1} = 2Y^j − Y^{j−1} + δt² F_sym(θ, Y^j)`. If `θ` is constant in time and `|σ(x)| ≤ |x|`, the network is stable; its energy is bounded by that of the linear wave equation, which is conserved.

**Hamiltonian block (Verlet).** `Y^{j+1} = Y^j + δt F_sym(θ^{(1)}, Z^j)`, `Z^{j+1} = Z^j − δt F_sym(θ^{(2)}, Y^{j+1})`. The scheme is reversible: intermediate states can be recomputed during backpropagation instead of stored (the authors estimate ~60 % memory saving).

**Normalisation.** "Total variation" normalisation `N_tv(y) = diag(1 / (A^T sqrt((Ay)² + ε))) y`.

**Experiments** (test accuracy / number of weights):

| Dataset | Parabolic | Hamiltonian | Second order |
|---|---|---|---|
| STL-10 | 80.9 % / 1.01 M | 80.4 % / 0.52 M | 79.6 % / 1.01 M |
| CIFAR-10 | 90.5 % / 0.50 M | 90.7 % / 0.26 M | 90.6 % / 0.50 M |
| CIFAR-100 | 67.4 % / 0.65 M | 67.1 % / 0.36 M | 66.9 % / 0.65 M |

Competitive with the literature of the time with far fewer parameters, not state of the art. Authors' conclusion: hyperbolic networks suit extrapolation, parabolic ones filtering (denoising). Also: a regularisation in time favouring piecewise-constant weights, and a multiscale strategy (train on coarse images first).

## Open questions (to check or to ask)

- Why exactly does the symmetric form `−K^T σ(N(KY))` give a negative semi-definite Jacobian? Write out the Jacobian for `σ = id` first, then for general increasing `σ`.
- Where does the CFL-type condition `max |1 + δt λ_i| ≤ 1` come from: how is it related to the von Neumann analysis from Numerik 1?
- In Theorem 2, why is the condition `|σ(x)| ≤ |x|` needed, and which activations satisfy it (tanh yes, ReLU?)?
- What does the TV normalisation do in practice, and is it necessary for the stability results or only for the experiments?

## Role in the project

Main theoretical basis: Theorems 1 and 2 are the stability statements to reproduce in the theory part of the report. Template for the experiments: same architectures (parabolic first, Hamiltonian as extension) on smaller datasets (MNIST / Fashion-MNIST instead of CIFAR). The symmetric layer is the first block to implement in `pde-blocks` (`SymResBlock`), together with the computation of the admissible time step (`stability.py`).
