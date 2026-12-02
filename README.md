# block-DDA_Py  [![version](https://img.shields.io/badge/version-v0.8.4-blue)](https://github.com/NobuhiroMoteki/block-DDA_Py/releases)

## 📌 Description
A Python code for the Discrete Dipole Approximation (DDA) using block-Krylov type iterative solvers, with custom features for light-scattering simulations of environmental particles (e.g., mineral dust).

**Version used in the published paper.** The DDA results of Moteki (2026), *J. Quant. Spectrosc. Radiat. Transfer* 362, 110046, were produced with [v0.7.8](https://github.com/NobuhiroMoteki/block-DDA_Py/releases/tag/v0.7.8). Use that release to reproduce the paper. Later versions add the shifted refractive-index sweep (v0.8.0 to v0.8.3) and follow the corrected definition of the backward-scattering amplitude *S*<sub>bak</sub> (from v0.8.2). The corrected *S*<sub>bak</sub> is 1/√2 times that of v0.7.8. The solver, the cross sections and the forward-scattering amplitudes are the same as in v0.7.8 when the shifted sweep is not used.

**Changes and corrections:** see [CHANGELOG.md](CHANGELOG.md). Its first section lists the corrections that change numerical results, with the affected versions.

### Main Features
1. Supports batch calculations for many particle orientations using a **deterministic uniform Euler angle grid** on SO(3): `N_alpha` × `N_beta` × `N_gamma` divisions, with equal-area polar sampling (`cos(beta)` equally spaced).
2. Supports birefringent particle materials (anisotropic complex refractive index along x, y, z axes).
3. Supports a parametric irregular shape model suitable for mineral dust particles: Gaussian Random Ellipsoid ([GRE](https://doi.org/10.1016/j.jqsrt.2011.02.013)).
4. The lattice spacing is set directly from the user-specified **dpl** (dipoles per wavelength inside the particle): `d = λ₀ / (max|m_p| × dpl)`. The default is `dpl=17`. After discretisation, the lattice is rescaled so that the volume-equivalent radius matches `r_v_base` exactly (**volume-preserving lattice rescaling**; see [docs/theory_note.pdf](docs/theory_note.pdf), Sec. 7.3–7.4).
5. Supports simulation of the key quantities in the Complex Amplitude Sensing version 2 ([CAS-v2](https://doi.org/10.1364/OE.533776)): the polarized complex forward-scattering amplitudes {Re*S*(0°)<sub>*s*</sub>, Im*S*(0°)<sub>*s*</sub>, Re*S*(0°)<sub>*p*</sub>, Im*S*(0°)<sub>*p*</sub>} and the complex backward-scattering amplitude *S*<sub>bak</sub> = (−*S*<sub>11</sub> + *S*<sub>22</sub>)/2 (definition of the erratum to the CAS-v2 paper, from v0.8.2).
6. For reference, block-DDA_Py outputs a comparison of the DDA solution to the Mie solution for a volume-equivalent sphere with axes-average refractive index.
7. Supports parameter sweeps over vacuum wavelength, medium refractive index, particle refractive index (including anisotropic cases), particle size and shape parameters, with results stored in HDF5 format.
8. **Spheroid mode**: For spheroids (`ab_ratio=1`, `beta=0`), the azimuthal orientation average is computed analytically from a single DDA solve per polar angle, reducing the required number of solves from $N_\theta \times N_\phi$ to $N_\theta$ (see [docs/theory_note.pdf](docs/theory_note.pdf), Sec. 8). While the T-matrix method is generally faster for spheroids, it becomes numerically unstable at extreme aspect ratios; DDA with spheroid mode provides a stable alternative in such regimes.
9. **Shifted refractive-index sweep**: For a homogeneous isotropic particle, all refractive indices of a sweep are solved by one shifted block-GMRES process on a common lattice. The cost is close to that of the single hardest refractive index. With 15 to 30 refractive indices a sweep runs about 8 to 18 times faster than one solve per refractive index (see [Shifted refractive-index sweep](#shifted-ri-sweep) below and [docs/theory_note.pdf](docs/theory_note.pdf), Sec. 5).

### Algorithms
1. block-DDA_Py solves the matrix equation with an unrestarted block GMRES, a [block-Krylov method](https://people.math.ethz.ch/~mhg/pub/delhipap.pdf). All incident beams are solved simultaneously. Solving them together also reduces the number of iterations. See [Faster convergence with block Krylov](#block-krylov-convergence).
2. A batch solution for many incident beams is internally converted to the batch solution for many orientations through rotational transformation.
3. Fast matrix-vector products via the [Goodman 3D FFT algorithm](https://doi.org/10.1364/OL.16.001198): the interaction tensor is stored in a doubled grid of shape `(2Nx, 2Ny, 2Nz, 3, 3)` and convolved using `scipy.fft.fftn/ifftn` with multi-threaded batch FFT.
4. Multi-orientation batch processing is fully vectorized using NumPy/SciPy broadcasting, with no external parallelization library required.
5. Refractive-index sweeps of a homogeneous isotropic particle use a **shifted block GMRES** (`bl_gmres_shifted_mvp_fft` in `bl_krylov/bl_krylov.py`). One block-Arnoldi process serves all refractive indices and all orientations. See [Shifted refractive-index sweep](#shifted-ri-sweep).

### Limitations

There are some notable limitations of the current block-DDA_Py:

1. The shape models are the GRE and a cluster of two equal spheres (`shape_model/two_sphere_cluster.py`). The notebooks and the two sweep drivers use the GRE only.
2. Current shape model supports only single-component particles (refractive index is uniform inside each particle).
3. Supported incident beam type is only a plane wave or a set of plane waves from different directions.

I'll remove these limitations upon user requests and application needs.

---

<a id="block-krylov-convergence"></a>
## 📉 Faster convergence with block Krylov

An orientation average needs the same particle at many orientations. In block-DDA_Py each orientation is one right-hand side, and the block GMRES solves all *L* of them in one process. This does more than share the matrix–vector products. It also reduces the number of iterations. The analysis and the full benchmark are in Moteki (2026), Secs. 3.5 and 4.4, Appendix C and Fig. 5.

### Why the iterations drop

After *n* steps a single-vector GMRES searches its solution in a Krylov subspace of dimension *n*. The block GMRES builds one subspace for all *L* right-hand sides. Its dimension grows by up to *L* per step. The solution of every orientation is sought in this whole subspace, which includes the vectors generated from the other incident fields.

The convergence of GMRES is controlled by the eigenvalues of the DDA matrix. Eigenvalues close to zero or spread over resonance regions force a single-vector GMRES into many iterations. The block method can deflate up to *L* such directions per step. The gain is therefore largest where a single solve is hardest: large particles and high refractive-index contrast.

### Measured effect

Number of block-GMRES steps for a sphere at λ₀ = 0.638 µm in vacuum (tolerance 1e-5). The orientations are random, and the set of each *L* contains the set of the smaller *L*.

| m_p | r_ve (µm) | N_dip | L = 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | Solver time per orientation, L = 1 → 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.5 + 0.01i | 0.20 | 2,199  | 12  | 12  | 12 | 11 | 10 | 10 | 10 | 10 | 0.085 s → 0.065 s (1.3×) |
| 1.5 + 0.01i | 0.40 | 17,822 | 32  | 29  | 25 | 19 | 15 | 13 | 13 | 12 | 5.95 s → 0.75 s (8.0×) |
| 2.0         | 0.20 | 5,233  | 31  | 28  | 22 | 18 | 17 | 16 | 16 | 16 | 1.60 s → 0.27 s (5.9×) |
| 2.0         | 0.40 | 41,897 | 154 | 122 | 80 | 53 | 35 | 26 | 22 | 20 | 61.2 s → 3.17 s (19×) |

- For the largest and highest-index case, the number of steps drops from 154 to 20, and the solver time per orientation by a factor of 19.
- For a small particle that converges in about 10 steps anyway, the gain is small.
- The cost of one step grows with *L*. The matrix–vector product scales with *L*, the block Gram–Schmidt orthogonalization with *L*², and the memory with *L* (see [Memory requirements](#memory-requirements)). The time per orientation therefore falls less than the number of steps would suggest. Beyond *L* ≈ 32 it no longer fell consistently in these cases.
- The spheroid benchmarks in this README show the same trend. See [Computation time](#computation-time) and the step counts of the benchmark in [Shifted refractive-index sweep](#shifted-ri-sweep) at 5, 13 and 64 orientations.
- The data were computed for the paper and are stored in the group `target/rhs_scaling` of `dda_results/paper/sphere_n15.hdf5` and `sphere_n20.hdf5`. The script is `scripts/run_rhs_scaling.py`. The times are solver times on an Intel Core i9-14900K with 8 FFT threads. The block GMRES `bl_gmres_mvp_fft` has not changed since these runs.

---

<a id="shifted-ri-sweep"></a>
## 🔁 Shifted refractive-index sweep

A lookup table needs the scattering properties of one particle at many refractive indices. Since v0.8.0, block-DDA_Py solves all refractive indices of such a sweep, and all orientations, with one block-Krylov process. This section explains why this works, when it applies, how accurate it is and how much time it saves. The derivation and the full benchmarks are in Sec. 5 of [docs/theory_note.pdf](docs/theory_note.pdf).

### Principle

The DDA matrix is the sum of a diagonal part and an off-diagonal part, $\mathbf{A} = \mathbf{D} + \mathbf{A}_\mathrm{off}$. The diagonal holds the inverse polarizabilities $1/\alpha$. The off-diagonal part holds the Green's tensor between the dipoles. It depends on the lattice, the wavelength and the medium, but not on the particle refractive index $m_p$. The right-hand side $\mathbf{B}$ holds the incident field at the dipoles. It does not depend on $m_p$ either.

For a homogeneous isotropic particle the polarizability is one scalar $\alpha(m_p)$ for all dipoles and all Cartesian components. The systems of a sweep $m_1, \ldots, m_{N_m}$ then differ only by a multiple of the identity:

$$\left(\sigma_s \mathbf{I} + \mathbf{A}_\mathrm{off}\right) \mathbf{X}_s = \mathbf{B}, \qquad \sigma_s = \frac{1}{\alpha(m_s)}, \qquad s = 1, \ldots, N_m .$$

A Krylov subspace does not change when a multiple of the identity is added to the matrix. One block-Arnoldi process on $\mathbf{A}_\mathrm{off}$ therefore builds a basis that serves every $\sigma_s$. Each step needs one FFT matrix–vector product and one block Gram–Schmidt orthogonalization, shared by all refractive indices. Only a small least-squares problem is solved for each refractive index. Its size does not depend on the number of dipoles.

The iterate of each refractive index minimizes its own residual over the same subspace as an independent block-GMRES solve. It is therefore the same iterate. Each refractive index has its own stopping test and drops out of the process when it converges. The process runs until the slowest refractive index has converged.

The observables $C_\mathrm{ext}$, $C_\mathrm{abs}$ and the forward and backward amplitudes are computed from the small coefficient block of each refractive index. The solution vectors are never formed. The cost of the observables per refractive index therefore does not depend on the number of dipoles either.

### Conditions

- **Homogeneous isotropic particle.** Complex refractive indices of absorbing particles are allowed. Birefringent particles are always solved one refractive index at a time. A sweep at fixed birefringence changes the three inverse polarizabilities by different amounts, so the shift structure is lost (Sec. 5.5 of the theory note).
- **One lattice for all refractive indices.** The lattice is built for the largest |m| of the sweep. The lower refractive indices are discretized more finely than `dpl` requires. The number of dipoles grows as max|m|³, so a sweep over a wide range of |m| should be split into bands, each with its own lattice.
- **Unrestarted block GMRES without preconditioning.** The whole Krylov basis is kept. A restart would destroy the common basis.

### Accuracy

- **Same lattice.** The shifted solve reproduces independent block-GMRES solves on the same lattice. Every refractive index needs the same number of steps, and the solutions agree to rounding error (relative difference about 1e-15). The observables agree within 8e-15 (Sec. 5.8 of the theory note). The longest tested run had 58 steps.
- **Mie theory.** The sphere of `test_dda.ipynb` solved through the shifted path deviates from Mie theory by the same amount as the existing solver on the same lattice, within the tolerance of 1 %.
- **Default mode.** The default mode builds a separate lattice for each refractive index. The two modes agree to rounding error at the largest |m|, where the lattices coincide. At the lower refractive indices they differ at the level of the discretization error, by up to 0.5 % in the tested spheroid sweep.
- **Convergence.** A refractive index that does not converge within `itermax` steps (default 25, tolerance 1e-2) is stored as NaN with `converged = False`, as in the default mode.

### Speed-up

A block-GMRES run of $K$ steps costs about $T(K) \approx K\, t_\mathrm{mvp} + \tfrac{1}{2} K(K+1)\, t_\mathrm{gs}$. Here $t_\mathrm{mvp}$ is the time of one block matrix–vector product and $t_\mathrm{gs}$ the time of one block inner product and update of the Gram–Schmidt process. Let $n_s$ be the number of steps of refractive index $m_s$. Independent solves cost $\sum_s T(n_s)$. The shifted solve costs $T(\max_s n_s)$ plus the small least-squares problems. The speed-up of the solver is therefore

$$S_\mathrm{solve} \approx \frac{\sum_{s=1}^{N_m} T(n_s)}{T(\max_s n_s)} \le N_m .$$

It approaches $N_m$ when all refractive indices converge at a similar rate. The lattice generation and the FFT of the interaction tensor are also done once instead of $N_m$ times.

Measured times for an oblate spheroid (`b/c = 2`, λ₀ = 0.638 µm in air, 13 orientations). The $N_m$ refractive indices are equispaced real values from 1.35 to 1.70. The common lattice has 11,018 dipoles for D_ve = 0.6 µm and 50,770 dipoles for D_ve = 1.0 µm.

| D_ve (µm) | tol | N_m | steps per index | S_solve | Default mode, total (s) | `--shifted-ri`, total (s) | Total speed-up |
|---|---|---|---|---|---|---|---|
| 0.6 | 1e-2 | 15 | 5–10  | 10.3 |  49.7 |  5.5 |  9.0 |
| 0.6 | 1e-2 | 30 | 5–10  | 20.5 |  98.6 |  5.5 | 17.8 |
| 0.6 | 1e-5 | 15 | 10–18 | 10.1 |  76.0 |  9.0 |  8.5 |
| 0.6 | 1e-5 | 30 | 10–18 | 19.0 | 150.1 |  9.4 | 15.9 |
| 1.0 | 1e-2 | 15 | 8–20  |  9.5 | 256.9 | 32.2 |  8.0 |
| 1.0 | 1e-2 | 30 | 8–20  | 18.9 | 516.6 | 32.7 | 15.8 |
| 1.0 | 1e-5 | 15 | 16–34 |  9.1 | 497.4 | 65.0 |  7.7 |
| 1.0 | 1e-5 | 30 | 16–34 | 18.0 | 987.0 | 65.3 | 15.1 |

- *S*<sub>solve</sub> compares the solver time alone with independent block-GMRES solves on the common lattice. The total times include the lattice generation, the FFT of the interaction tensor and the evaluation of the observables. The default mode builds one lattice per refractive index and solves each refractive index separately.
- The time of the shifted solve hardly depends on $N_m$. From $N_m$ = 1 to 30 it grows by at most 16 %. The only work that grows with $N_m$ is the small least-squares problems.
- The total speed-up is smaller than *S*<sub>solve</sub> at the same $N_m$, because it is not a comparison on equal lattices. The default mode uses coarser lattices at the lower refractive indices, with on average 74 % of the dipoles of the common lattice.
- With 5 and 64 orientations, *S*<sub>solve</sub> is 8.1 to 10.5 for $N_m$ = 15 and 16.3 to 20.5 for $N_m$ = 30. The number of steps falls as the number of orientations grows. For D_ve = 1.0 µm at tol 1e-5 it is 22–58 with 5 orientations, 16–34 with 13 and 11–19 with 64.
- The gain is small for a sweep of only a few refractive indices, or when one refractive index needs many more steps than the others.
- Machine: two Intel Xeon E5-2620 v4 (16 cores), 16 threads. The benchmark script is `scripts/run_shift_scaling.py`. These runs used the least-squares method of v0.8.0 (`lsq_method="dense"`). The default since v0.8.1 (`"incremental"`) shortens the least-squares part. With 64 orientations and $N_m$ = 30 at tol 1e-5 it reduces the solver time from 32.2 s to 26.2 s (D_ve = 0.6 µm) and from 169.2 s to 153.5 s (D_ve = 1.0 µm). The details are in Sec. 5.9 of the theory note.

### Memory

The shifted sweep needs the memory of one solve on the common lattice (see [Memory requirements](#memory-requirements)). It does not grow with the number of refractive indices. The state kept for each refractive index does not scale with the number of dipoles. In the benchmark the measured peak memory exceeded that of independent solves on the same lattice by at most 5 %. It was 0.9 GiB for D_ve = 0.6 µm and 3.8 GiB for D_ve = 1.0 µm with 13 orientations, and 13.3 GiB for D_ve = 1.0 µm with 64 orientations.

### How to use it

- [General sweep](#parameter-sweep-general-shapes): `python run_dda.py --shifted-ri`. Any GRE shape. The isotropic entries of `m_p_xyz_list` are solved together for each combination of shape, size and wavelength.
- [Spheroid sweep](#spheroid-parameter-sweep-large-scale): `python run_dda_spheroid_sweep.py --shifted-ri`. The whole `RI_real` axis of each `(wavelength, D_ve, AR)` slot is solved together.
- [API](#refractive-index-sweep-of-any-isotropic-particle-through-the-api): `set_interaction_matrix_shifted`, `solve_matrix_equation_shifted` and `compute_observables_shifted` of `DiscreteDipoles`.

Use `--shifted-ri` for new output files only. A file keeps the mode it was started with.

### Relation to the shifted solver of ADDA

Argentin et al. (2026) introduced the shifted solve of refractive-index sweeps to the DDA and implemented it in ADDA. Both codes rest on the same shift structure. ADDA uses a shifted COCG method based on the complex-symmetric Lanczos process. It treats one incident wave at a time. Its memory grows with the number of refractive indices but not with the number of steps. block-DDA_Py uses the block Arnoldi process with a minimal residual for every refractive index. It solves all orientations at once. Its memory grows with the number of steps but not with the number of refractive indices. The method of ADDA suits long iterations with a moderate number of refractive indices. The method of block-DDA_Py suits many refractive indices with a moderate number of steps. Sec. 5.10 of the theory note compares the two in detail.

---

## 🔗 Companion project for high-contrast particles: block-VIEM.jl

For scattering problems where DDA does not converge or provides insufficient accuracy — for example, particles with **high refractive-index contrast** (|m_p/m_m| ≳ 2–3) or plasmonic metals (gold, silver, iron oxide aggregates) — use the companion Julia code [**block-VIEM.jl**](https://github.com/NobuhiroMoteki/block-VIEM.jl).

block-VIEM.jl is a **higher-accuracy successor** that solves the same volume integral equation physics with a tetrahedral-mesh SWG / half-SWG basis, Duffy-transform singular integration, and AIM-FFT-accelerated block-Krylov iteration. The two codes share the same physical input conventions (`wl_0`, `m_m`, `m_p`, including anisotropic `m_p_xyz`), Euler-angle convention (ZYZ intrinsic), GRE shape parametrization, HDF5 output schema, and CAS-v2 observable definitions, so downstream analysis pipelines work with either without modification.

### Summary decision rule

```text
if |m_p / m_m| < 2 and DDA converges:
    use block-DDA_Py         # 100–1000× faster setup for low contrast
else:
    use block-VIEM.jl        # converges where DDA cannot (high contrast, plasmonic)
```

For a detailed benchmark comparison (e.g., a plasmonic gold sphere at m_p = 0.175 + 3.48i where DDA may not converge at all while VIEM reaches sub-1 % accuracy with N = 2134 DOFs), see the "When to use block-VIEM.jl vs block-DDA_Py" section of the [block-VIEM.jl README](https://github.com/NobuhiroMoteki/block-VIEM.jl#when-to-use-block-viemjl-vs-block-dda_py).

---

## 📄 Technical Note

For a detailed description of the theory and algorithms, see [docs/theory_note.pdf](docs/theory_note.pdf).

---

## 🚀 Installation

block-DDA_Py is developed and tested with **Python 3.13 on Linux (WSL2)**.

For step-by-step instructions on building the runtime environment from scratch on either a **Windows machine (WSL2 + Ubuntu)** or a **native Linux (Ubuntu)** machine, see [installation_guide.md](installation_guide.md).

### Quick start (existing Linux/WSL2 environment with `uv` already installed)

```sh
git clone https://github.com/NobuhiroMoteki/block-DDA_Py.git
cd block-DDA_Py
uv venv --python 3.13
uv pip install -r requirements.txt
```

---

## 🔧 Usage

### Visualization of the GRE model particle (Optional)
1. Open `run_gaussian_ellipsoid.ipynb` and edit the following input parameters:
   - Volume-equivalent radius of base ellipsoid: `r_v_base`
   - Ratio of semiradius along y axis (b) to z axis (c): `bc_ratio`
   - Ratio of semiradius along x axis (a) to y axis (b): `ab_ratio`
   - Standard deviation of GRE surface deformation: `beta`
2. Execute the notebook (a 3D plot of the GRE particle will appear).

### Single execution
1. Open `test_dda.ipynb` and edit the following input parameters:
   - GRE shape parameters: `r_v_base`, `bc_ratio`, `ab_ratio`, `beta`
   - Vacuum wavelength: `wl_0` (length unit must be consistent with `r_v_base`)
   - Medium refractive index (real): `m_m`
   - Particle refractive index (complex) for each axis: `m_p_x`, `m_p_y`, `m_p_z`
   - Orientation grid divisions: `N_alpha_ori`, `N_beta_ori`, `N_gamma_ori`
2. Execute `test_dda.ipynb`. DDA results are compared to the Mie reference.

### Sweeping refractive index, volume, shape and orientation

There are three ways to sweep the parameters. Choose by the particle shape and by the size of the sweep.

| | General sweep | Spheroid sweep | Direct use of the API |
|---|---|---|---|
| Entry point | `dda_results/create_h5py.ipynb` + `run_dda.py` | `run_dda_spheroid_sweep.py` | your own script |
| Particle shape | any GRE shape, isotropic or anisotropic | spheroids only | any GRE shape |
| Refractive index | list `m_p_xyz_list`; one solve per entry, or one solve for all isotropic entries with `--shifted-ri` | regular grid `RI_REAL_RANGE`; one solve per value, or one solve for the whole axis with `--shifted-ri` | list of isotropic values, one solve for the whole list |
| Volume | list `r_v_base_list` (volume-equivalent radius) | grid `D_VE_RANGE` (volume-equivalent diameter, log-spaced) | one lattice per size |
| Shape parameters | lists `bc_ratio_list`, `ab_ratio_list`, `gre_beta_list` | grid `LOG10_AR_RANGE` (aspect ratio `b/c`) | one lattice per shape |
| Orientation | Euler-angle grid `N_alpha_ori` × `N_beta_ori` × `N_gamma_ori` | grid in `cos(theta_o)` and `phi_o` | any list of Euler angles |
| Output | HDF5, all observables | HDF5 lookup table, forward amplitudes only | arrays in memory |

How each parameter is handled:

- **Orientation** is never looped. All orientations of one particle are right-hand sides of one block-Krylov solve. For spheroids only the polar angle is solved, and the other two Euler angles are filled in analytically (spheroid mode).
- **Refractive index** needs a new solve per value, except for a homogeneous isotropic particle. There the shifted block GMRES solves all values in one process on a common lattice. It is available as `--shifted-ri` in both sweep drivers and through the API. Birefringent particles are always solved one refractive index at a time.
- **Volume and shape** change the lattice. Every combination is a separate lattice and a separate solve.
- **Wavelength and medium** are given as `(wl_0, m_m)` pairs in both drivers. Each pair is a separate set of solves.

The three ways are described below.

### Parameter sweep (general shapes)
1. Open `dda_results/create_h5py.ipynb` and configure the sweep parameters:
   - List of (vacuum wavelength, medium RI) pairs: `wl_m_m_pairs` — shape `(N_pairs, 2)`
   - List of particle refractive indices (supports anisotropic x/y/z): `m_p_xyz_list` — shape `(N_mp, 3)`
   - List of volume-equivalent radii: `r_v_base_list`
   - List of axis ratios: `bc_ratio_list`, `ab_ratio_list`
   - List of GRE roughness parameters: `gre_beta_list`
   - Orientation grid divisions: `N_alpha_ori`, `N_beta_ori`, `N_gamma_ori`
   - Output filename: `OUTPUT_FILE` in `run_dda.py`
2. Execute `dda_results/create_h5py.ipynb` to generate the HDF5 output file.
3. Execute `run_dda.py`. The sweep loops over all combinations of `wl_m_m_pairs`, `m_p_xyz_list`, `r_v_base_list` and the shape parameters. Each combination is one block solve for all orientations. For spheroids (`ab_ratio=1`, `gre_beta=0`), spheroid mode is activated automatically: only `N_beta` DDA solves are performed, and the full orientation grid is filled analytically.
   **Shifted refractive-index sweep (`--shifted-ri`).** With this flag all isotropic entries of `m_p_xyz_list` (equal `x`, `y` and `z` values) of a (shape, wavelength) slot are solved by one shifted block-GMRES process:

   ```sh
   python run_dda.py --shifted-ri --output dda_results/my_new_sweep.hdf5
   ```

   - The isotropic entries of a slot share one lattice, built for the largest `|m|` among the isotropic entries of the list. The default mode builds a separate lattice for each entry. The results of the two modes therefore differ at the level of the discretization error, except for the entry with the largest `|m|`.
   - Anisotropic entries are solved one at a time on their own lattice, exactly as in the default mode.
   - The time of a slot is close to that of its hardest refractive index alone. The gain grows with the number of isotropic entries.
   - Use the flag for new output files only. A file keeps the mode it was started with, and resuming it in the other mode is refused. The attributes `shifted_ri` and `lattice_policy` of the group `target` mark a file made in this mode.
   - `--output PATH` selects the output file in both modes. Without it the script uses `OUTPUT_FILE`.
4. Use `dda_results/check_h5py.ipynb` to inspect the HDF5 file contents and verify results.
5. Use `plot_dda_results.ipynb` to visualize the parameter-swept DDA results.

### Spheroid parameter sweep (large-scale)

For dedicated spheroid sweeps over a regular grid of physical parameters, use `run_dda_spheroid_sweep.py`.

1. Choose a preset and, if needed, edit the settings section at the top of the script:
   - `--preset` selects the host medium, the wavelengths and the output file: `air` (default; 453, 638 and 834 nm), `liquid` (water; 637 and 773 nm), `liquid512` (water; 512 nm) or `liquid_prolate` (water; prolate spheroids in a narrow refractive-index band). Each preset sets `MEDIUM_CONDITIONS`, the list of `(wavelength [um], n_medium)` pairs. Each pair produces its own HDF5 group.
   - `D_VE_RANGE`, `RI_REAL_RANGE`, `LOG10_AR_RANGE`: each `(min, max, N_grid)`. The volume-equivalent diameter [um] is equidistant in log10. The real refractive index and log10(aspect ratio) are equidistant.
   - `M_IMAG`: imaginary part of the particle refractive index, the same for all grid points (default 0).
   - `N_COS_THETA_O_HALF`, `N_PHI_O`: orientation grid sizes on the reduced domain (`cos(theta_o)` in [0, 1], `phi_o` in [0, pi])
   - `--output PATH` overrides the output file of the preset.
   - `--delta-n-eff DN` makes the spheroid uniaxial with the optic axis along the symmetry axis and the birefringence `n_e - n_o = DN`. The mean index `(2 n_o + n_e)/3` stays on the `RI_real` axis.

2. Execute the script:

   ```sh
   python run_dda_spheroid_sweep.py                    # preset air
   python run_dda_spheroid_sweep.py --preset liquid    # water host
   ```

   The script creates the HDF5 file of the preset (`dda_results/dda_results_spheroid_sweep.h5` for `air`) if it does not exist and runs the sweep. Intermediate results are written per condition, so the run can be interrupted and resumed.

   **Shifted refractive-index sweep (`--shifted-ri`).** For a homogeneous isotropic particle, changing the refractive index only adds a scalar multiple of the identity to the interaction matrix. With this flag all `RI_real` values of a `(wavelength, D_ve, AR)` slot are solved by one shifted block-GMRES process instead of one solve per value:

   ```sh
   python run_dda_spheroid_sweep.py --shifted-ri --output dda_results/my_new_lut.h5
   ```

   - All `RI_real` values of a slot share one lattice, built for the largest `|m|` of the `RI_real` axis. The default mode builds a separate lattice for each value. The results of the two modes therefore differ at the level of the discretization error, except at the largest `RI_real`, where the lattices coincide.
   - Use the flag for new output files only. A file keeps the mode it was created with, and resuming it in the other mode is refused.
   - The flag cannot be combined with a nonzero `--delta-n-eff`. The shifted solve needs the inverse polarizabilities of all axes to change by the same amount, and a sweep at fixed birefringence does not have this property (Sec. 5.5 of `docs/theory_note.pdf`). Birefringent particles are solved one refractive index at a time.
   - The HDF5 layout is unchanged. The root attributes `shifted_ri` and `lattice_policy` and the provenance `config_hash` mark a file made in this mode.
   - With 15 `RI_real` values the total time drops by a factor of 7.7 to 9.0, and with 30 values by a factor of 15.1 to 17.8. The measured times are given in [Shifted refractive-index sweep](#shifted-ri-sweep).

3. See `read_spheroid_sweep.ipynb` for how to browse the file overview and retrieve results interactively.

**Output HDF5 structure** (`dda_results/dda_results_spheroid_sweep.h5` for the preset `air`):

- Shared grid axes (root): `log_D_ve_grid` (log10 of the volume-equivalent diameter in um), `RI_real_grid`, `log_AR_grid`, `cos_theta_o_half_grid`, `phi_o_grid`
- Per-wavelength groups (e.g. `wl_0p453/`, `wl_0p638/`, `wl_0p834/`):
  - Forward scattering amplitudes (5D, float64): `S_fw_theta_re`, `S_fw_theta_im`, `S_fw_phi_re`, `S_fw_phi_im` — shape `(N_Dve, N_RI, N_AR, N_u_half, N_ph)`
  - Convergence flag: `converged` — shape `(N_Dve, N_RI, N_AR)`, bool
  - Group attributes `wl_0` and `m_m` store the exact wavelength and the medium refractive index
- Root attributes: `m_imag`, `delta_n_eff`, `rng_seed`, `solver_tol`, `block_dda_version`, and `m_m` of the first wavelength. `shifted_ri` and `lattice_policy` are present only in a file made with `--shifted-ri`.
- Group `provenance`: attributes `producer_repo`, `producer_version`, `git_sha`, `git_dirty`, `contract_version`, `config_hash` and `created_utc`. `config_hash` identifies the grid and the settings of the sweep.
- Symmetry operations (cos_theta_o mirror to [-1,1], phi_o extension to [0,2pi]) are handled by the downstream consumer, not by block-DDA_Py

### Refractive-index sweep of any isotropic particle through the API

The shifted block GMRES is not limited to spheroids. For any homogeneous isotropic GRE particle, build the lattice for the largest `|m|` of the sweep and pass the list of refractive indices:

```python
import numpy as np
from shape_model.gaussian_ellipsoid import gaussian_ellipsoid_shape_model
from bl_dda.scatterer import Target, IncidentField, DiscreteDipoles

wl_0, m_m = 0.638, 1.0                        # vacuum wavelength [um], medium index
r_v_base, bc_ratio, ab_ratio, beta = 0.2, 1.5, 1.2, 0.1
m_list = np.linspace(1.35, 1.70, 8) + 0j      # refractive indices of the sweep
m_max = m_list[np.argmax(np.abs(m_list))]
m_p_xyz = np.array([m_max, m_max, m_max])     # the lattice is built for the largest |m|

rng = np.random.default_rng(12345)
gre = gaussian_ellipsoid_shape_model(r_v_base, bc_ratio, ab_ratio, beta, wl_0, m_p_xyz)
r_pts, _ = gre.compute_r_points_on_GRE(rng)
_, lattice_n, grid = gre.create_cuboid_lattice_that_encloses_GRE_shape(r_pts)
dist = gre.find_nearest_distance_from_the_GRE_surf(grid, r_pts)
is_in = gre.extract_lattice_address_in_GRE_volume(gre.lattice_lf, gre.distance_factor, lattice_n, dist)
target = Target(gre.name, lattice_n, gre.lattice_lf, grid, is_in, m_p_xyz, r_v_base)

euler = np.array([[0.0, 0.5, 0.0], [1.0, 1.2, 0.3]])   # (L, 3) Euler angles [rad]
dd = DiscreteDipoles(target, IncidentField(wl_0, m_m, euler))
dd.set_interaction_matrix_shifted(m_list)
dd.solve_matrix_equation_shifted()
obs = dd.compute_observables_shifted()        # dict of arrays of shape (N_m, L)
```

`obs` holds `C_ext`, `C_abs`, `S_fw_PCAS_theta`, `S_fw_PCAS_phi` and `S_bk_OCBS` for every refractive index and orientation. `dd.converge_shifted` tells which refractive indices converged within `dd.tol` (default 1e-2) and `dd.itermax` (default 25). Loop over volume and shape in your own script, with one lattice per combination.

---

## ⚡ Performance

The effect of the number of orientations on convergence is described in [Faster convergence with block Krylov](#block-krylov-convergence). The speed-up of refractive-index sweeps is described in [Shifted refractive-index sweep](#shifted-ri-sweep).

### Multi-core CPU parallelism

block-DDA_Py achieves multi-core parallelism through two complementary mechanisms. No external parallelization library is needed.

| Layer | Mechanism | How to control |
|-------|-----------|----------------|
| **FFT** | `scipy.fft` multi-threaded 3D FFT | `_FFT_WORKERS = max(1, cpu_count − 2)` (auto); override with `DDA_FFT_WORKERS=N python run_dda.py` |
| **Block-Krylov** | All *L* orientations processed simultaneously in each Krylov iteration via NumPy/SciPy broadcasting and BLAS multi-threading | *L* = `N_alpha × N_beta × N_gamma` (general) or `N_beta` (spheroid mode) |

By default, the FFT uses all available CPU cores minus 2 (to keep the system responsive).
To dedicate all cores, set:
```sh
DDA_FFT_WORKERS=$(nproc) python run_dda.py
```

### Memory requirements

The dominant memory consumers are:

| Array | Shape | Size |
|-------|-------|------|
| Interaction tensor FFT (static, allocated once) | `(2Nx, 2Ny, 2Nz, 3, 3)` complex128 | `1152 × N_cuboid` bytes |
| Work arrays of one matrix–vector product (four at the peak) | `(2Nx, 2Ny, 2Nz, 3, L)` complex128 each | `1536 × L × N_cuboid` bytes |
| Krylov basis of the block GMRES (grows by one block per iteration) | `(3 N_dip, L)` complex128 per block | `48 × L × N_dip × (n + 1)` bytes |

**Peak memory ≈ `(1152 + 1536 × L) × N_cuboid + 48 × L × N_dip × (n + 1)` bytes**

Here `N_cuboid = Nx × Ny × Nz` is the number of cuboid grid cells (including vacuum), `N_dip` is the number of dipoles inside the particle (about half of `N_cuboid` for a sphere), `L` is the number of orientations that are solved and `n` is the number of block-GMRES iterations.

The estimate was compared with the measured peak memory of the benchmark runs (Sec. 5.9 of [docs/theory_note.pdf](docs/theory_note.pdf)). For `L = 64` the two agree within 4 %. For `L = 5` and `L = 13` the measured value is larger by 0.2 to 0.4 GB of fixed overhead.

The shifted refractive-index sweep needs the memory of one solve on its lattice. It does not grow with the number of refractive indices.

The cuboid size scales approximately as:

$$N_\text{cuboid} \approx \left(\frac{2 \times \text{dpl} \times r_v \times \max|m_p|}{\lambda_0}\right)^3$$

The factor $2 \times \text{dpl}$ arises from two steps: (1) the cuboid must span the particle diameter $2r_v$, and (2) the lattice spacing is $d = \lambda_0 / (\max|m_p| \times \text{dpl})$ (default `dpl=17`).

### Practical examples: general mode vs spheroid mode

Conditions: λ₀ = 0.55 μm, max|m_p| = 1.5, dpl = 17, orientation grid *N*<sub>α</sub> = 40, *N*<sub>β</sub> = 20, *N*<sub>γ</sub> = 1 (total 800 orientations).

Both modes output 800 orientations. The difference is the number of DDA solves (*L*):

| Mode | DDA solves (*L*) | Output grid | Description |
|------|------------------|-------------|-------------|
| General  | 800 | 800 orientations | All orientations solved by DDA |
| Spheroid | 20  | 800 orientations | Only *N*<sub>β</sub> = 20 solved; remaining filled analytically |

#### Peak memory

Estimated with the formula above for a sphere-like particle (`N_dip ≈ 0.52 N_cuboid`) and `n = 10` iterations.

| r_v (μm) | N_cuboid | General mode | Spheroid mode |
|-----------|----------|---------------------|---------------------|
| 0.3       | ~22,000  | ~31 GB              | ~0.8 GB             |
| 0.5       | ~100,000 | ~145 GB             | ~3.7 GB             |
| 1.0       | ~800,000 | ~1160 GB            | ~30 GB              |

The terms that depend on *L* dominate, so the spheroid mode reduces the peak memory by about *L*<sub>spheroid</sub> / *L*<sub>general</sub> = 20 / 800 = **1/40**.

#### Computation time

Measured solve time of one particle with the block GMRES (oblate spheroid with `b/c = 2`, m_p = 1.70 in air, λ₀ = 0.638 μm, tolerance 1e-2; two Intel Xeon E5-2620 v4, 16 threads). The number of iterations is given in parentheses.

| D_ve (μm) | N_cuboid | *L* = 5 | *L* = 13 | *L* = 64 |
|-----------|----------|---------|----------|----------|
| 0.6       | 27,380   | 2.1 s (12)  | 3.6 s (10)  | 12.5 s (8)  |
| 1.0       | 111,600  | 21.8 s (31) | 29.5 s (20) | 76.0 s (11) |

In this range the solve time grows more slowly than *L*, because the number of iterations falls as *L* grows. The time saved by the spheroid mode is therefore smaller than the memory it saves. Per iteration the matrix–vector product costs in proportion to *L* and the orthogonalization of the block GMRES in proportion to *L*². Solve times for several hundred orientations have not been measured.

---

## 🔄 Change Log

The changes of every version are listed in [CHANGELOG.md](CHANGELOG.md). Its first section lists the corrections that change numerical results. Read it if you have results from an earlier version.

---

## 📝 License
This project is licensed under the MIT License. See the LICENSE file for details.

## 📖 References
- Discrete Dipole Approximation
    - Chaumet, P. C. (2022). The discrete dipole approximation: A review. Mathematics, 10(17), 3049.
    - Moteki, N. (2016). Discrete dipole approximation for black carbon-containing aerosols in arbitrary mixing state: A hybrid discretization scheme. Journal of Quantitative Spectroscopy and Radiative Transfer, 178, 306–314.
    - Yurkin, M. A., & Hoekstra, A. G. (2007). The discrete dipole approximation: An overview and recent developments. Journal of Quantitative Spectroscopy and Radiative Transfer, 106(1–3), 558–589.
    - Draine, B. T., & Flatau, P. J. (1994). Discrete-dipole approximation for scattering calculations. Journal of the Optical Society of America A, 11(4), 1491–1499.
    - Chaumet, P. C., & Rahmani, A. (2009). Coupled-dipole method for magnetic and negative-refraction materials. Journal of Quantitative Spectroscopy and Radiative Transfer, 110(1–2), 22–29. (polarizability with radiative correction used in this code)

- Gaussian Random Ellipsoid
    - Muinonen, K., & Pieniluoma, T. (2011). Light scattering by Gaussian random ellipsoid particles: First results with discrete-dipole approximation. Journal of Quantitative Spectroscopy and Radiative Transfer, 112(11), 1747–1752.

- Block-Krylov Subspace Methods
  - Saad, Y., & Schultz, M. H. (1986). GMRES: A generalized minimal residual algorithm for solving nonsymmetric linear systems. SIAM Journal on Scientific and Statistical Computing, 7(3), 856–869.
  - Simoncini, V., & Gallopoulos, E. (1996). Convergence properties of block GMRES and matrix polynomials. Linear Algebra and its Applications, 247, 97–119.
  - Moteki, N. (2026). Block-Krylov discrete-dipole and volume-integral-equation solvers for multi-orientation light scattering across the dielectric–metal contrast range. Journal of Quantitative Spectroscopy and Radiative Transfer, 362, 110046.
  - Frommer, A., & Glässner, U. (1998). Restarted GMRES for shifted linear systems. SIAM Journal on Scientific Computing, 19(1), 15–26.
  - Argentin, C., Inzhevatkin, K. G., & Yurkin, M. A. (2026). Efficient refractive-index sweeps in the discrete dipole approximation using shifted Krylov methods. arXiv:2611.15909. (shifted solve in ADDA; Sec. 5.10 of `docs/theory_note.pdf` compares it with the method of this code)
  - El Guennouni, A., Jbilou, K., & Sadok, H. (2003). A block version of BiCGSTAB for linear systems with multiple right-hand sides. Electronic Transactions on Numerical Analysis, 16, 129–142.
  - Tadano, H., Sakurai, T., & Kuramashi, Y. (2009). Block BiCGGR: a new Block Krylov subspace method for computing high accuracy solutions. JSIAM Letters, 1, 44–47. (form of the Block BiCGSTAB algorithm implemented here)
  - Gu, X. M., Carpentieri, B., Huang, T. Z., & Meng, J. (2016). Block variants of the COCG and COCR methods for solving complex symmetric linear systems with multiple right-hand sides. In Numerical Mathematics and Advanced Applications ENUMATH 2015 (pp. 305–313). Springer International Publishing.

- FFT-based acceleration
  - Goodman, J. J., Draine, B. T., & Flatau, P. J. (1991). Application of fast-Fourier-transform techniques to the discrete-dipole approximation. Optics Letters, 16(15), 1198–1200.

- Complex Amplitude Sensing (particle measurement technique)
  - Moteki, N. (2021). Measuring the complex forward-scattering amplitude of single particles by self-reference interferometry: CAS-v1 protocol. Optics Express, 29(13), 20688–20714.
  - Moteki, N., & Adachi, K. (2024). Measuring the polarized complex forward-scattering amplitudes of single particles in unbounded fluid flow: CAS-v2 protocol. Optics Express, 32(21), 36500–36522.
  - Moteki, N., & Adachi, K. (2026). Measuring the polarized complex forward-scattering amplitudes of single particles in unbounded fluid flow: CAS-v2 protocol: erratum. Optics Express (submitted). (corrected definition of *S*<sub>bak</sub>)

## 📢 Author
Name: Nobuhiro Moteki
GitHub: @NobuhiroMoteki
Email: nobuhiro.moteki@gmail.com
