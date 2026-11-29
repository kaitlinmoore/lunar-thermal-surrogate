# Methodology

Stubs. Each section is filled in by the work that builds it.

## Question

## Physics model

The regolith is a one-dimensional column with depth-dependent density and temperature-dependent conductivity and heat capacity, following Hayne et al. (2017), *Global regolith thermophysical properties of the Moon from the Diviner Lunar Radiometer Experiment*, JGR Planets 122, 2371–2400 (doi:10.1002/2017JE005387). Code: `src/lunar_thermal/properties.py`.

Equation, table, figure and section numbers below are those of the published article. Its appendix numbering (Eqs. A1–A36, Tables A1–A2) matches the openly available arXiv preprint (arXiv:1711.00977).

| Property | Formula | Source |
|---|---|---|
| Density | ρ(z) = ρd − (ρd − ρs) e^(−z/H) | Eq. A2 (Eq. 1 in the main text) |
| Contact conductivity | Kc = Kd − (Kd − Ks)(ρd − ρ)/(ρd − ρs) | Eq. A5 |
| Conductivity | K(z, T) = Kc(z) [1 + χ (T / 350 K)³] | Eq. A4 (Eq. A3 with B = Kc χ / 350³) |
| Heat capacity | cp(T) = c0 + c1 T + c2 T² + c3 T³ + c4 T⁴ | Eq. A6 |
| Skin depth (sets the grid) | zs = √(κ P / π), κ = K / (ρ cp) | Eq. A31 |

| Parameter | Default | Source |
|---|---|---|
| H (scale height) | 0.068 m | Section 4 and Figure 9: measured global (±60°) mean and mode. The standard model's 0.06 m (Table A1) is `RegolithParams.standard_model()`; see "Parameter choices" |
| ρs, ρd | 1100, 1800 kg m⁻³ | Table A1 |
| Ks, Kd | 7.4×10⁻⁴, 3.4×10⁻³ W m⁻¹ K⁻¹ | Table A1 |
| χ | 2.7 | Table A1 |
| c0 … c4 | −3.6125, 2.7431, 2.3616×10⁻³, −1.2340×10⁻⁵, 8.9093×10⁻⁹ (J kg⁻¹ K⁻⁽ⁱ⁺¹⁾) | Table A1 (fit to Hemingway et al. 1981 and Ledlow et al. 1992) |
| Emissivity ε | 0.95 | Table A1 |
| Geothermal flux Q | 0.018 W m⁻² | Table A1 (Langseth et al. 1976) |

### Parameter choices

The paper gives two values for H and two for Kd.

- **H, default 0.068 m.** Section 4 reports that the H values fitted to Diviner have a global (latitude ±60°) average and mode of 6.8 cm, with a standard deviation of about 0.7 cm. Figure 9 gives the mean as 0.068 m, and the abstract says "~7 cm". Table A1 instead lists "0 to > 0.2 m (avg. = 0.06 m)", and the paper's standard-model runs (Figures A2, A3) use 0.06 m. This project predicts temperatures at real sites, so the default is the measured mean. It is also the better fit to the paper's own Diviner night data. Against the nine equatorial Figure A2 points, it gives an RMSE of 0.21 K, against 0.69 K for 0.06 m (see "Diviner check"). The cost: equatorial nights are 0.8 K colder than at 0.06 m (pre-dawn 92.9 against 93.7 K), which moves them further from Table A2's 95 K minimum. The noon maximum doesn't change.
- **The standard model is kept for paper comparisons.** `RegolithParams.standard_model()` is Table A1 throughout, which is the default with H = 0.06 m. Every comparison with the paper's model runs or with heat1d set up as the paper's standard case uses it, or states its own H. The default only matters where no H is given.
- **H is unknown at the polar sites.** The 0.068 m mean comes from ±60°, and the paper's H map (Figure 7) spans ±70°. The 17 polar and Artemis sites lie beyond both, so there the default stands in for an unmeasured value.
- **Kd = 3.4×10⁻³ W m⁻¹ K⁻¹.** Table A1 and the text give 3.4×10⁻³; the caption of Figure 5 lists 4.3×10⁻³. The default follows Table A1, and the caption is treated as a typo (a transposition of the digits).

The heat-capacity fit is stated valid from below 90 K to above 400 K and turns negative below about 1.3 K; values below about 90 K (polar night) are extrapolation. `specific_enthalpy`, the exact integral of cp, is this project's addition. The solver steps it so that energy is conserved exactly while cp varies.

## Ground-truth solver

Code: `src/lunar_thermal/solver.py`; entry point `solve_periodic`. The numerical scheme is this project's own. It solves the equations of Hayne et al. (2017) Appendix A, but does not follow the paper's explicit scheme (their Appendix A2), and `heat1d`'s code was not read. That keeps the triangulation against `heat1d` (deliverable 5) a comparison between independent implementations. Numba compiles the time-stepping kernel; all numerics are implemented here. Written with AI assistance (Claude Code) and checked by the tests listed below.

**Equations.** ρ cp ∂T/∂t = ∂/∂z (K ∂T/∂z) (Eq. A1). Surface: K ∂T/∂z|₀ + F(t) = ε σ T₀⁴ (Eq. A7), where F is the absorbed flux supplied by the caller (albedo and incidence already applied). Bottom: K ∂T/∂z = Q at the base (Eq. A12).

**Contract.** `solve_periodic(absorbed_flux, dt, params=None, grid=None, spinup=None, output_depths=None) -> SolverResult`. The forcing is one period sampled at uniform step `dt`, so the period is `len(absorbed_flux) * dt`, and it wraps around. Between samples the flux is interpolated linearly. The result holds the sample times, surface temperature at each sample, temperatures at the requested depths (interpolated linearly between nodes), the grid, all node temperatures over the final cycle, the end-of-cycle profile, the cycle count, a converged flag, the final cycle-to-cycle change and the projected remaining drift. Output depths are optional; whether to use them is open decision 1.

**Spatial discretization.** Finite volumes. Nodes sit at depths z₀ = 0 < z₁ < … < z_N; each owns the slab halfway to its neighbours (half slabs at both ends), with mass ρ(zᵢ)·wᵢ. The flux between nodes i and i+1 is ½(Kᵢ + Kᵢ₊₁)(Tᵢ₊₁ − Tᵢ)/Δzᵢ, which is second-order accurate and conserves energy by construction. The surface node's half slab carries the radiative balance, and the bottom node's half slab receives Q.

**Grid.** The top layer is zs/m thick, where zs is the skin depth of the surface material at 250 K. Layers then grow by a factor (1 + 1/n) (Hayne et al. Eq. A33) until the column reaches b skin depths of the deep material. Skin depths are taken at 250 K, near the diffusivity minimum, so the top layer is conservatively thin. Using the deep material's skin depth for the bottom matters: it is 1.7 times larger than the surface one for the Table A1 parameters. Defaults m = 20, n = 10, b = 10 give 39 nodes, a 2.0 mm top layer and a 0.73 m column for one lunation. The grid is the same at H = 0.06 and 0.068 m, since it depends only on the surface and deep material. The grid depends on the period, so a longer forcing automatically gets a deeper column.

**Time stepping.** BDF2 on enthalpy: ρw(3h(Tⁿ⁺¹) − 4h(Tⁿ) + h(Tⁿ⁻¹))/(2Δt) = net heat into the slab at tⁿ⁺¹. The very first step of a run uses backward Euler. Each forcing interval is split into ⌈dt / max_step⌉ equal substeps (default max_step 1800 s). Each step is solved with Newton's method on the whole column: the Jacobian is tridiagonal and includes the T-derivatives of K, cp and εσT⁴. It converges to a largest update below 10⁻⁸ K, typically in 2–3 iterations. A Newton failure raises an error rather than returning a result.

Alternatives considered:

- *Explicit (forward Euler), as in the paper.* Simple, but its stability limit is set by the thinnest layer, where accuracy needs thin layers: about 580 s for the 2 mm surface layer at noon. It would also replicate the reference implementation's scheme, weakening the triangulation.
- *Crank–Nicolson.* Second order, but not L-stable, so terrain shadowing (abrupt on/off forcing) would excite undamped oscillations in the stiff surface layer.
- *Backward Euler.* L-stable but first order. BDF2 is also L-stable and second order, at the cost of one extra stored state.
- *Linearising T⁴ once per step instead of iterating Newton.* Cheaper, but its error depends on the step, and the energy balance would close only approximately.

**Spin-up.** The period repeats until two conditions hold. First, the largest change between cycles, over every node and sample time, is below the tolerance (default 0.01 K). Second, the projected remaining drift is below it too. Once fast transients die, the deep column relaxes by a nearly constant ratio r per cycle: about 0.95 per lunation at the equator (0.950 at the default H = 0.068 m, 0.949 at 0.06 m). A small per-cycle change can therefore hide a large remaining drift, change·r/(1 − r), about 20 times the last change. With a per-cycle criterion alone, runs stopped 0.2–0.4 K short of steady state at depth (measured during development, H = 0.06 m). When r is stable over three successive estimates and at most 0.98, the solver extrapolates the end-of-cycle state by change·r/(1 − r) (vector Aitken extrapolation). For equatorial forcing at the default H = 0.068 m, this cuts spin-up from 141–185 cycles to 27–49, starting from the default estimate, 150 K or 300 K (138–180 to 25–49 at 0.06 m). The ratio cap and the three-estimate stability check guard against a failure seen in testing, where a transient ratio near 1 caused an overshooting jump. An unconverged run returns `converged = False` with its residual and drift, and raises a `RuntimeWarning`.

**Tests** (`tests/test_solver.py`, `tests/test_energy.py`, `tests/test_properties.py`). Each test isolates one part of the solver. Tolerances are stated in each test. "Measured" is at the default H = 0.068 m, on the synthetic forcing of `tests/synthetic_forcing.py` (29.530589 d lunation). Cases (a) and (b) use constant properties, so H doesn't enter. Measured values at H = 0.06 m, where they differ, are in brackets.

| Test | Isolates | Tolerance | Measured |
|---|---|---|---|
| (a) Constant properties, fixed sinusoidal surface temperature, against T₀ + A e^(−z/d) sin(ωt − z/d) | interior conduction | 0.25 K (A = 100 K), depths d/4 to 3d | 0.125 K |
| (b) No sunlight, constant properties: Tₛ = (Q/εσ)^¼, T = Tₛ + Qz/K | radiative surface and geothermal bottom | 10⁻³ K | 4×10⁻⁵ K |
| (c) No sunlight, Hayne profile, Q = 0.5 W m⁻²: against RK4 integration of K(z,T) dT/dz = Q | depth- and T-dependent conductivity | 0.05 K | 0.007 K |
| (d) Spin-up flags; converged result against a reference converged to 10⁻⁶ K | convergence bookkeeping and honesty | flags exact; 2× tolerance | 0.008 K (0.006 K) |
| (e) Halve grid spacing and time step | discretization error | 0.25 K max, 0.05 K rms | 0.15 K, 0.017 K |
| Bottom at 15 instead of 10 skin depths | bottom boundary placement | 0.01 K | 0.0035 K (0.0015 K) |
| Energy: mean absorbed + Q = mean emitted, from samples | global energy balance | 0.005 W m⁻² | 0.0010 W m⁻² (0.0009) |
| Energy: stored heat returns to start | periodicity | 10⁻⁴ of daily swing | 2.3×10⁻⁵ (1.5×10⁻⁵) |
| Energy: one step per sample, net flux = stored-heat rate | discrete conservation | 10⁻⁶ W m⁻² | 3×10⁻⁹ W m⁻² (2×10⁻⁹) |

Test (c) raises the geothermal flux because at the default Q the column sits near 24–30 K, where the radiative conductivity term is negligible.

**Convergence study** (equatorial forcing, `practice/solver_grid.ipynb`, H = 0.068 m; the same to the precision given at 0.06 m). The error is mostly spatial and largest at sunrise. Against a reference with eight times finer spacing, the maximum surface error is 0.71 K with the paper's suggested m = 10, n = 5 (21 nodes), 0.19 K at the defaults (39 nodes) and 0.046 K at m = 40, n = 20 (74 nodes): second order. Time error at hourly forcing is at most 0.015 K with 1800 s steps.

**Cost.** One equatorial lunation sampled hourly (708 samples), default settings, H = 0.06 m: about 15 ms per cycle and 0.38 s to periodic steady state (25 cycles), single-threaded, on an Intel Core Ultra 9 275HX (Numba 0.68.1, NumPy 2.5.5). At the default H = 0.068 m, steady state takes 27 cycles; the time per cycle doesn't depend on H. The first call in a fresh environment also compiles the kernel (about 5 s, then cached on disk).

**Sanity check (not a validation).** Flat equator, synthetic clipped-cosine forcing at 1 AU with Hayne's angle-dependent albedo (Eq. A8, A0 = 0.12). At the default H = 0.068 m: noon maximum 385.2 K, pre-dawn minimum 92.9 K, midnight 99.4 K. With the standard model (H = 0.06 m): 385.2 K, 93.7 K and 100.2 K. The Diviner equatorial values quoted in Hayne et al. Table A2 (from Vasavada et al. 2012) are 385 K, 95 K and 101 K. Deliverable 5 does the real comparison.

**Limits.** One-dimensional and driven by the absorbed flux it is given: no lateral conduction, scattered light or terrain re-radiation (see Limitations). Below about 90 K the heat capacity is an extrapolation. Depth outputs are linear interpolations between nodes. Midway between nodes this adds error where the profile curves most: up to 1.1 K in the top centimetre (against 0.16 K at the nodes themselves) and 0.3–0.4 K at 2–5 cm, for the equatorial case at H = 0.06 or 0.068 m. If depth outputs are adopted (open decision 1), placing nodes at the requested depths or using higher-order interpolation would remove most of this.


## Solver triangulation and Diviner check

Code: `scripts/triangulate_heat1d.py` (runs every case below, writes one results file outside the repo and the figures here); regression guards in `tests/test_triangulation.py`. Written with AI assistance (Claude Code). The comparison, the digitization and the diagnostics are this project's own; the reference temperatures come from `heat1d` and from Hayne et al. (2017).

Two questions, answered separately. **Triangulation:** does the solver solve Hayne et al.'s equations correctly? It is run against an independent implementation of the same equations on the same inputs. **Diviner check:** do those equations, with Table A1's parameters, give lunar temperatures? It is compared with the Diviner-derived values Hayne et al. report. Agreement in the first says nothing about the second.

### The reference implementation

`heat1d` is Paul Hayne's thermal model (github.com/phayne/heat1d, MIT license, confirmed from the repository's `LICENSE`). It is a dev dependency pinned to commit `5b73a6c` (Python package `heat1d` 0.4.1, unreleased, in the repository's `python/` folder), installed through uv from GitHub. Its explicit solver is the scheme of Hayne et al. Appendix A2: forward Euler on Eq. A17, with a Newton solve of the surface balance (Eqs. A21–A29). That is the solver used here. This project's solver was written without reading heat1d's code (see "Ground-truth solver"). heat1d's code was read in full for this comparison, after the solver was finished, and the solver is not changed by it.

**heat1d's defaults for the open parameters.** H = 0.07 m (`heat1d.planets.Moon.H`, also its example YAML). Kd = 3.4×10⁻³ W m⁻¹ K⁻¹ (Python and C). Ks = 7.4×10⁻⁴ W m⁻¹ K⁻¹. heat1d's own validation suite overrides H to 0.06 m, calling it "the paper's standard model value". The C program takes H on its command line, and its usage text says "0.06 is typical". So heat1d's defaults agree with neither 0.06 m (Table A1) nor 0.068 m (the paper's global mean) for H, and agree with Table A1 for Kd. This repo's default H is 0.068 m (see "Parameter choices"), but nothing in this section uses it: every case runs the standard model (H = 0.06 m) or the H stated in the case.

### Method: same forcing, same parameters, both at periodic steady state

- **Forcing.** One absorbed-flux series per case, computed by heat1d (`precompute_diurnal_flux`), is given to both solvers. It is sampled 708 times per synodic day (dt = 3603.7 s); each solver interpolates linearly between samples. The flat surface sits at the stated latitude, at zero declination and 1 AU, with Eq. A8 albedo (A0, a = 0.06, b = 0.25). heat1d's default Moon follows Earth's eccentric orbit with local noon at perihelion (0.983 AU) and a declination that drifts through the month. The script removes both (circular orbit, zero obliquity), giving the paper's standard case. An independent evaluation of Eqs. A8–A9 in the script matches heat1d's series to 2×10⁻⁷ W m⁻², which is rounding (checked for every case, and in `tests/test_triangulation.py`).
- **Parameters.** Table A1 for both, with heat1d's H set to each case's value.
- **heat1d's spin-up.** heat1d is equilibrated with its own explicit solver for 10 years (20 on the refined grid), as the paper does (Appendix A2.4). It then runs 4 output lunations on the supplied series, and the last one is compared. heat1d's default equilibration (a Fourier-matrix solution followed by three explicit cycles) is not used. It leaves the explicit solver's deep column drifting by about 0.15 K per lunation with about 2 K still to go, because heat1d's Fourier-matrix and explicit solvers settle at deep temperatures about 4 K apart. Every heat1d run's last cycle-to-cycle change is 0.005 K or less, except 75° on the refined grid (0.077 K). That one is a persistent jitter at the surface just after sunrise, not unfinished spin-up: it is unchanged between 10 and 20 years of equilibration and falls to 0.0006 K when heat1d's property cache (below) is disabled.
- **This solver** at its default grid, and at a refined grid (m = 40, n = 20, 900 s steps) to measure its own discretization error. All runs converged.
- **Grids.** heat1d at its default grid (m = 10, n = 4, bottom at 20 surface skin depths: 19 nodes, 3.0 mm top layer, 0.66 m) and refined (m = 40, n = 20: 78 nodes). At the equator, also at m = 20, n = 10 (40 nodes).
- **Metrics.** Noon maximum is the cycle's maximum. The pre-dawn minimum is the lowest temperature while the flux is zero. Midnight is sample 354 of 708, which falls exactly at local midnight. Depth temperatures are linear between nodes in both codes.

### Modelling differences that remain

| Aspect | This solver | heat1d (explicit, as run here) |
|---|---|---|
| Solar constant, orbit, albedo law | identical by construction: heat1d's series, S = 1361 W m⁻², circular orbit, 1 AU, zero declination, Eq. A8 | same series. heat1d applies S at the Moon's semi-major axis, 1.0000142 AU; the 0.003 % difference from 1 AU is shared by both |
| Synodic day | 29.53059 d (heat1d's), through the shared series | 29.53059 d |
| Spatial scheme | finite volumes; interface conductivity is the mean of the two nodes (second order); the surface node owns a half layer with heat capacity | finite differences, Eq. A17; interface conductivity is the upper node's (first order in layer thickness); the surface node has no heat capacity, and its gradient is a 3-point one-sided difference |
| Grid | top layer = surface skin depth at 250 K / 20, growth 1.1, bottom at 10 deep skin depths: 39 nodes, 2.0 mm, 0.73 m | top layer = skin depth from Ks, ρs and cp = 600 J kg⁻¹ K⁻¹, / 10; growth 1.25; bottom at 20 of those skin depths: 19 nodes, 3.0 mm, 0.66 m |
| Time stepping | BDF2 on enthalpy, coupled Newton to 10⁻⁸ K, at most 1800 s | forward Euler at Fourier number 0.5 (about 970 s at the default grid); surface Newton split from the interior, stopping at a 0.1 K update |
| Properties | cp and K evaluated at every Newton iterate | cp and K recomputed only after some node has moved more than 1 K since the last update |
| Energy | enthalpy stepped, so energy is conserved exactly as cp varies | temperature stepped with the current cp |
| Spin-up | to 0.01 K, with extrapolation (about 25 cycles) | 10–20 years of explicit time stepping, plus 1 warm-up and 4 output lunations |
| Bottom boundary | geothermal flux Q = 0.018 W m⁻² into the bottom half layer | T_N = T_{N−1} + Q Δz / K_{N−1} (Eq. A30) |

### Results

![heat1d against this solver at four latitudes](figures/triangulation_latitudes.png)

![heat1d against this solver at the equator, H and albedo varied](figures/triangulation_equator_params.png)

**Surface temperature, K.** This solver at its default grid; heat1d at its default grid (m = 10, n = 4) and refined (m = 40, n = 20). Differences are heat1d minus this solver, over the 708 samples.

| Case | This solver: noon / pre-dawn / midnight | heat1d default | heat1d refined | RMSE, max: default | RMSE, max: refined |
|---|---|---|---|---|---|
| 0°, H = 0.06 m, A0 = 0.12 | 385.2 / 93.7 / 100.2 | 385.3 / 93.0 / 99.4 | 385.2 / 93.7 / 100.2 | 0.73, 3.27 | 0.07, 0.23 |
| 30°, H = 0.06 m, A0 = 0.12 | 369.6 / 91.4 / 97.7 | 369.7 / 90.6 / 96.8 | 369.6 / 91.3 / 97.6 | 0.73, 2.94 | 0.08, 0.18 |
| 60°, H = 0.06 m, A0 = 0.12 | 308.5 / 82.5 / 88.2 | 308.6 / 81.7 / 87.2 | 308.6 / 82.4 / 88.1 | 0.75, 2.16 | 0.10, 0.20 |
| 75°, H = 0.06 m, A0 = 0.12 | 242.8 / 73.2 / 78.1 | 243.0 / 72.3 / 77.1 | 242.9 / 73.1 / 77.9 | 0.74, 1.17 | 0.11, 0.19 |
| 0°, H = 0.03 m, A0 = 0.12 | 385.0 / 98.0 / 105.1 | 385.0 / 98.8 / 105.7 | 385.0 / 98.5 / 105.5 | 0.55, 1.72 | 0.29, 0.62 |
| 0°, H = 0.10 m, A0 = 0.12 | 385.3 / 90.6 / 97.1 | 385.4 / 89.2 / 95.7 | 385.3 / 90.3 / 96.8 | 1.07, 4.02 | 0.17, 0.27 |
| 0°, H = 0.06 m, A0 = 0.08 | 389.5 / 94.4 / 101.0 | 389.6 / 93.6 / 100.1 | 389.5 / 94.3 / 100.9 | 0.73, 3.47 | 0.07, 0.28 |
| 0°, H = 0.06 m, A0 = 0.16 | 380.7 / 93.0 / 99.5 | 380.8 / 92.3 / 98.6 | 380.7 / 93.0 / 99.4 | 0.73, 3.05 | 0.07, 0.20 |

**Diurnal mean temperature at depth, K.** In brackets: the largest difference from this solver over the cycle.

| Case | 10 cm: this solver | heat1d default | heat1d refined | 50 cm: this solver | heat1d default | heat1d refined |
|---|---|---|---|---|---|---|
| 0°, H = 0.06 m, A0 = 0.12 | 251.2 | 256.4 (7.3) | 252.5 (1.8) | 252.9 | 258.3 (5.4) | 254.2 (1.4) |
| 30°, H = 0.06 m, A0 = 0.12 | 238.0 | 242.8 (6.6) | 239.2 (1.6) | 239.7 | 244.6 (4.9) | 240.9 (1.3) |
| 60°, H = 0.06 m, A0 = 0.12 | 191.4 | 194.2 (4.2) | 192.1 (1.1) | 193.1 | 196.0 (2.9) | 193.9 (0.8) |
| 75°, H = 0.06 m, A0 = 0.12 | 147.8 | 148.8 (2.1) | 148.2 (0.6) | 149.7 | 150.8 (1.1) | 150.1 (0.4) |
| 0°, H = 0.03 m, A0 = 0.12 | 252.0 | 257.4 (7.9) | 253.4 (2.0) | 253.9 | 259.4 (5.5) | 255.4 (1.5) |
| 0°, H = 0.10 m, A0 = 0.12 | 250.6 | 256.0 (7.1) | 251.9 (1.7) | 252.3 | 257.8 (5.6) | 253.7 (1.4) |
| 0°, H = 0.06 m, A0 = 0.08 | 254.8 | 260.2 (7.4) | 256.2 (1.8) | 256.6 | 262.1 (5.5) | 258.0 (1.4) |
| 0°, H = 0.06 m, A0 = 0.16 | 247.3 | 252.5 (7.1) | 248.6 (1.7) | 249.0 | 254.3 (5.3) | 250.4 (1.3) |

**Each solver's own discretization error**: the default grid against that solver's refined grid. Surface difference, and the shift in the diurnal mean at 50 cm.

| Case | This solver: surface RMSE, max | 50 cm mean shift | heat1d: surface RMSE, max | 50 cm mean shift |
|---|---|---|---|---|
| 0°, H = 0.06 m, A0 = 0.12 | 0.02, 0.15 | +0.09 | 0.69, 3.44 | −4.02 |
| 30°, H = 0.06 m, A0 = 0.12 | 0.02, 0.14 | +0.09 | 0.68, 3.00 | −3.63 |
| 60°, H = 0.06 m, A0 = 0.12 | 0.01, 0.10 | +0.05 | 0.67, 2.30 | −2.09 |
| 75°, H = 0.06 m, A0 = 0.12 | 0.01, 0.06 | +0.02 | 0.65, 1.28 | −0.73 |
| 0°, H = 0.03 m, A0 = 0.12 | 0.02, 0.15 | +0.11 | 0.42, 2.16 | −4.01 |
| 0°, H = 0.10 m, A0 = 0.12 | 0.02, 0.15 | +0.08 | 0.92, 4.20 | −4.18 |
| 0°, H = 0.06 m, A0 = 0.08 | 0.02, 0.17 | +0.10 | 0.69, 3.56 | −4.12 |
| 0°, H = 0.06 m, A0 = 0.16 | 0.02, 0.14 | +0.09 | 0.69, 3.23 | −3.93 |

**heat1d under grid refinement, equator, standard model (H = 0.06 m).** This solver: 93.73 K pre-dawn, 100.24 K at midnight, 252.87 K mean at 50 cm (252.96 K on its refined grid).

| heat1d run | Nodes | Pre-dawn min | Midnight | 50 cm mean | Surface RMSE, max vs this solver |
|---|---|---|---|---|---|
| m = 10, n = 4 (default) | 19 | 92.97 | 99.37 | 258.26 | 0.73, 3.27 |
| m = 20, n = 10 | 40 | 93.61 | 100.07 | 255.49 | 0.17, 0.65 |
| m = 40, n = 20 | 78 | 93.68 | 100.16 | 254.24 | 0.07, 0.23 |
| m = 10, n = 4, midpoint conductivity (diagnostic) | 19 | 91.27 | 97.69 | 251.92 | 1.86, 4.38 |

![heat1d's equatorial pre-dawn minimum and 50 cm mean under grid refinement](figures/triangulation_heat1d_convergence.png)

### Reading the results

- **Daytime agrees everywhere.** Noon maxima are within 0.2 K in every case and at every grid. Daytime temperature is close to radiative balance with the absorbed flux, so this confirms the forcing, emissivity and surface balance match.
- **The disagreement at heat1d's default grid is heat1d's own discretization error.** At its default grid, heat1d's surface is 0.55–1.07 K RMSE from this solver. Its sunrise spike reaches 4 K, and its nights are 0.7–1.4 K colder (0.5–0.8 K warmer at H = 0.03 m). Its 50 cm mean is 1–5.6 K warmer. Those differences exceed this solver's own discretization error (≤ 0.17 K at the surface, ≤ 0.11 K at 50 cm) by more than an order of magnitude. But they are the same size as heat1d's own: refining heat1d's grid moves it by 0.4–0.9 K RMSE at the surface and 0.7–4.2 K at 50 cm, toward this solver in every case. Refined, the two agree to 0.07–0.29 K RMSE at the surface. At the equator the gap in the 50 cm mean goes 5.4 → 2.6 → 1.4 K as heat1d's grid is refined twice: first-order convergence. A first-order Richardson extrapolation from heat1d's two finer grids gives 252.99 K, against this solver's 252.87 K (252.96 K refined).
- **The cause is identified.** heat1d's Eq. A17 gives the flux between nodes i and i+1 the conductivity of node i, the upper one. Because conductivity rises steeply with temperature (the T³ radiative term), that over-conducts heat downward by day, when the upper node is hotter, and under-conducts it upward by night, when it is colder. The column stores too much heat, by an amount proportional to the layer thickness. A diagnostic copy of heat1d's update using the mean of the two nodes' conductivities (`_solve_explicit_midpoint`, applied to one worker process only) moves heat1d's 50 cm mean from 258.3 to 251.9 K on the same 19-node grid. The remaining error then has the opposite sign and shrinks under refinement. For H = 0.03 m (a supplementary run with the same function, not part of the script's default output), heat1d with the patch converges toward this solver from below: pre-dawn 94.87 → 96.70 → 97.42 K at 19, 40 and 78 nodes, extrapolating to about 97.9 K, against this solver's 98.02 K. Its 50 cm mean goes 252.7 → 253.5 → 253.8 K, against 253.9 K. Unpatched, heat1d's pre-dawn sequence at H = 0.03 m is not monotonic (98.76, 98.78, 98.5 K): there, two of its errors partly cancel. That is why its refined grid is still 0.29 K RMSE away for that case.
- **Smaller heat1d artefacts** visible in the difference curves: small steps in the default-grid curve in mid-morning and mid-afternoon, and the 75° jitter above. Both are consistent with its 1 K property cache.
- **Cost.** About 9–14 ms per lunation for this solver and 72–83 ms for heat1d's explicit solver at its default grid. Both were measured while the script ran 10 heat1d processes in parallel on an Intel Core Ultra 9 275HX. This solver also reaches steady state in about 25 lunations. heat1d was given 128 here (the paper's own recipe is 5 years, about 62, which left a 0.01 K-per-cycle drift in a trial run). To match this solver's accuracy, heat1d needs its m = 40 grid: about 1.1 s per lunation, roughly 100 times slower. Most of heat1d's cost is a Python-level loop per explicit step.

**What this shows and doesn't.** The solver and an independent implementation of the same equations converge to the same answer on flat, periodically lit surfaces at 0–75° latitude, for H from 0.03 to 0.10 m and A0 from 0.08 to 0.16. The remaining differences are explained by heat1d's discretization. That is evidence against implementation bugs in the conduction scheme, the surface and bottom boundaries, and the property formulas. It does not test terrain shadowing (abrupt on/off forcing), forcing that isn't periodic, polar night below about 70 K, or physics outside Hayne et al.'s model. Nor does it show the model matches the Moon; that is the next part.

### Diviner check

![Equatorial curve against Table A2, and nights at 0°, 30° and 60° against Figure A2](figures/diviner_check.png)

Sources, all from Hayne et al. (2017), doi:10.1002/2017JE005387:

- **Table A2:** equatorial Diviner values from Vasavada et al. (2012). Noon 385 K, midnight 101 K, minimum night 95 K, stated for A0 = 0.12.
- **Figure A2 (approximate: values read off a figure):** nighttime Diviner regolith temperatures, nine points each at 0°, 30° and 60°. The published PDF draws the figure as vectors, so each marker's centre was taken from its drawing path and converted with the axis tick marks (tick-fit residuals below 0.001 h and 0.001 K). They agree with the digitization heat1d ships (`data/diviner_regtemp_lat*.csv`) to within 0.5 K.
- **Figure A1 (approximate: values read off a figure):** the paper's model curves of diurnal mean temperature at the surface and at 1 m against latitude, sampled along their drawing paths (reading error under 0.5 K).
- **Table A2:** Apollo 17 (20°N) and Apollo 15 (26°N) heat-flow measurements of diurnal mean temperature at the surface and at 1.30 m and 0.83 m, ±5 K.

**Equator, 1 AU** (this solver; the Figure A2 residual is this solver minus the nine 0° points):

| Run | Noon max | Midnight | Pre-dawn min | Fig. A2 mean residual | Fig. A2 RMSE |
|---|---|---|---|---|---|
| Table A2 (Diviner) | 385 | 101 | 95 | | |
| Eq. A8 albedo, H = 0.06 m (standard model) | 385.2 | 100.2 | 93.7 | +0.68 | 0.69 |
| constant A0 = 0.12, H = 0.06 m | 385.2 | 101.8 | 95.1 | +2.28 | 2.30 |
| Eq. A8 albedo, H = 0.03 m | 385.0 | 105.1 | 98.0 | +5.49 | 5.50 |
| Eq. A8 albedo, H = 0.068 m (paper's global mean; default) | 385.2 | 99.4 | 92.9 | −0.15 | 0.21 |
| Eq. A8 albedo, H = 0.07 m (heat1d's default) | 385.2 | 99.2 | 92.7 | −0.33 | 0.36 |
| Eq. A8 albedo, H = 0.10 m | 385.3 | 97.1 | 90.6 | −2.47 | 2.48 |

**Figure A2 nighttime points, standard model (H = 0.06 m)** (this solver minus Diviner): mean residual +0.68 K at 0° (largest 0.97 K), +0.41 K at 30° (0.66 K), +0.47 K at 60° (1.00 K).

**Diurnal means.** This solver with the standard model (H = 0.06 m), Figure A1's model curves (approximate) and the Apollo measurements (±5 K), K. The column is deepened to 20 deep skin depths (1.44 m) so 1.30 m lies inside it.

| Forcing | Latitude | Surface: this solver / Fig. A1 / Apollo | 1 m: this solver / Fig. A1 | Probe depth: this solver / Apollo |
|---|---|---|---|---|
| Table A1, A0 = 0.12, 1.017 AU (Fig. A1 caption) | 0° | 209.3 / 217.5 | 251.7 / 261.2 | |
| Table A1, A0 = 0.12, 1.017 AU (Fig. A1 caption) | 20° (Apollo 17) | 205.6 / 213.3 / 216 | 246.1 / 255.3 | 1.30 m: 246.9 / 256 |
| Table A1, A0 = 0.12, 1.017 AU (Fig. A1 caption) | 26° (Apollo 15) | 203.0 / 210.3 / 211 | 242.1 / 251.1 | 0.83 m: 241.6 / 252 |
| Table A1, A0 = 0.12, 1 AU | 0° | 210.9 / 217.5 | 254.2 / 261.2 | |
| Table A1, A0 = 0.12, 1 AU | 20° (Apollo 17) | 207.2 / 213.3 / 216 | 248.5 / 255.3 | 1.30 m: 249.3 / 256 |
| Table A1, A0 = 0.12, 1 AU | 26° (Apollo 15) | 204.5 / 210.3 / 211 | 244.5 / 251.1 | 0.83 m: 244.0 / 252 |
| A0 = 0.06, a, b halved, 1 AU (heat1d's Apollo setting) | 0° | 218.2 / 217.5 | 263.2 / 261.2 | |
| A0 = 0.06, a, b halved, 1 AU (heat1d's Apollo setting) | 20° (Apollo 17) | 214.8 / 213.3 / 216 | 258.0 / 255.3 | 1.30 m: 258.7 / 256 |
| A0 = 0.06, a, b halved, 1 AU (heat1d's Apollo setting) | 26° (Apollo 15) | 212.4 / 210.3 / 211 | 254.3 / 251.1 | 0.83 m: 253.9 / 252 |

**Reading it.**

- **Equatorial noon** matches Table A2 (385.2 against 385 K) with either albedo law. Noon temperature is nearly radiative equilibrium at normal incidence, where Eq. A8 reduces to A0.
- **Equatorial night.** With the standard model (H = 0.06 m) and Eq. A8 albedo, the night is 0.8 K colder at midnight and 1.3 K colder before dawn than Table A2. It is 0.7 K warmer than the Figure A2 points. Table A2's values are stated for A0 = 0.12; with a constant A0 = 0.12 the night is 1.4–1.6 K warmer than with Eq. A8, because the angle-dependent albedo cuts the afternoon heating that the night radiates away. That run matches Table A2 to 0.8 K at midnight and 0.1 K before dawn. Which albedo law Table A2's "(A0 = 0.12)" means isn't stated; Table A2's midnight and pre-dawn values both fall between the two runs.
- **Night against H.** Nights get colder as H grows: a thicker low-density, low-conductivity layer insulates the surface from the heat stored below. Over 0.03–0.10 m the pre-dawn minimum spans 98.0–90.6 K. Against the Figure A2 points, H = 0.068 m (the paper's global mean, now the default) fits best (RMSE 0.21 K), 0.07 m next (0.36 K) and 0.06 m (Table A1, the standard model) third (0.69 K). Against Table A2's minimum, 0.06 m is closest of the three with Eq. A8 albedo. These are small differences, at a single equatorial location, against values read off a figure. They support the choice of default (see "Parameter choices") but don't fix H at any particular site.
- **30° and 60°.** The standard model is within 1 K of every Figure A2 point, 0.4–0.5 K warm on average.
- **Apollo and Figure A1.** With the Figure A1 caption's settings (Table A1 parameters, 1.017 AU), this solver is 7–10 K below both the paper's own Figure A1 curves and the Apollo measurements. It is outside Table A2's ±5 K at both sites. This is not a solver difference: heat1d's diurnal means agree with this solver's to within 0.5 K, and its deep temperatures converge to this solver's under refinement. The paper's Figure A1 curves are instead matched to within 0.7–3.2 K by the setting heat1d's own validation suite uses for these sites: mare albedo A0 = 0.06, with a and b scaled by the same factor, at 1 AU. With that setting this solver is within ±5 K of all four Apollo values (214.8 / 216, 258.7 / 256, 212.4 / 211, 253.9 / 252). The likeliest reading is that Figure A1 was not made with A0 = 0.12 at 1.017 AU as its caption says. Its distance and albedo can't be recovered from the paper. That is an open question about the source, so no Apollo constraint is used to set this project's parameters.

**Limits of the check.** Diviner values are for flat, equatorial to mid-latitude regolith; the figure points are approximate; the Diviner Figure A2 data were themselves the data Hayne et al. fitted Ks and Kd to, so a good match is expected rather than independent. Nothing here tests polar or shadowed conditions, where this 1D direct-sunlight model omits scattered light and terrain re-radiation (polar night minimums are not predictions).

## Forcing

Code: `src/lunar_thermal/forcing.py`; entry point `compute_forcing`. Written with AI assistance (Claude Code). Where the Sun is, how much of its disc clears the terrain, and the ground's slope and aspect come from the vendored Penumbra Luna engine (`src/lss`, unchanged, at `1865e8f`). This module adds the incidence on the facet, the albedo law, the distance factor and the sampling, and checks the engine's output against them.

**Contract.** `compute_forcing(lat, lon, height_m, window_start, *, a0, n_samples=709, period_s=29.530589 d, slope_deg=None, aspect_deg=None, horizon_params=None, layers=TERRAIN_LAYERS, albedo_a=0.06, albedo_b=0.25, solar_constant=1361.0) -> Forcing`. `Forcing` holds:

- the sample times and step;
- the absorbed flux;
- the Sun's elevation and azimuth;
- the visible fraction, cos i, the albedo and the Sun distance;
- the facet (slope, aspect, layer, baseline);
- the terrain stack (each layer's label, file, resolution, role and ray-distance range) and fidelity label;
- the horizon's missing and total ray samples;
- whether the horizon came from the cache, and timings.

Pass `absorbed_flux` and `dt_s` straight to `solve_periodic`. There is no default observer height (open decision).

**Terrain layers.** `TERRAIN_LAYERS`, defined in `forcing.py` as the terrain this repo trains and evaluates on, is the engine's `LAYERS_10M`: the 5 m site tiles, then the PGDA product 90 10 m south polar map (Barker et al. 2023; ±216.4 km from the pole, data in every pixel), then the 80 m and 240 m polar maps and the global layer. Since engine `1865e8f` this is also the engine's default: `LAYERS_10M` is the same object as `LAYERS`, so the engine's own defaults (`resolve`, `cached_horizon`, `compute_visibility`) give the same stacks as `TERRAIN_LAYERS`. The engine's earlier default, without the 10 m map, is now `LAYERS_80M`. `TERRAIN_LAYERS` is `compute_forcing`'s default, and the training sampler records each point's stack from the same layers. Callers pass `LAYERS_80M` for the 80 m near field (the held-out comparisons will).

- *Where the 10 m map is used.* The resolver keeps it only where it holds every point within 5 km of the location (an exact cap test, `holds_cap`), and uses it from 0 to 5 km, then the 80 m map to 100 km and the 240 m map to 400 km. In the seed-0 draw of 6,000 points that is 1,511 of the 3,000 south polar points (50.4%): every point south of 84°S, 99% at 84–83°S, 53% at 83–82°S, 21% at 82–81°S and 5% at 81–80°S (the map's square reaches further out along its diagonals). No other band is affected.
- *Why 5 km.* Penumbra Luna measured horizons at eight non-site points 88–83.6°S against a reference with the 10 m map used to 20 km (its methodology §3.2). Without the 10 m map (the 80 m near field) the 1 m horizon is off by up to 4.27° (95th percentile 2.26°). With the 10 m map to 2 km, 0.068° (0.018°); to 5 km, 0.023° (0.0053°); to 10 km, 0.020° (0.0021°). The reference itself moves by up to 0.018° between 20 and 40 km, so beyond 5 km there is little to gain. 5 km is also the 5 m site tiles' hand-over, so a location on a tile keeps exactly its `LAYERS_80M` stack and horizon cache key.
- *How it is read.* The 5.1 GB file (7.5 GB as float32) is never loaded whole. Each horizon reads a window that holds the 5 km cap plus a margin, about 1,000 × 1,000 pixels (4 MB). The facet's 3 × 3 block is read from the file directly, as on the other polar maps.
- *Fidelity.* The engine labels a near field of 10 m or finer "high", so points on the 10 m map record "high" and the summary "10 m polar map near field, 80 m polar map / 240 m polar map far field".

**Equation.** F(t) = S (1 AU / r)² × f × max(cos i, 0) × (1 − A(i)).

| Term | Definition | Source |
|---|---|---|
| S | 1361 W m⁻² at 1 AU | Hayne et al. Table A1 |
| r | Sun's distance from the observer, from SPICE (`lss.ephem.topocentric`, DE421, light-time and aberration corrected). It differs from the Sun–Moon centre distance by at most one lunar radius, 1.2×10⁻⁵ AU | engine ephemeris |
| f | limb-darkened fraction of the solar disc above the real terrain horizon (`lss.series.compute_visibility` for the Sun alone, `bodies=("SUN",)`) | engine |
| i | angle between the Sun's direction (disc centre) and the local facet's normal: cos i = cos s sin e + sin s cos e cos(A − a), with e and A the Sun's elevation and azimuth and s and a the slope and aspect | this module |
| A(i) | A0 + a (i / (π/4))³ + b (i / (π/2))⁸, a = 0.06, b = 0.25, at the local incidence on the slope (as heat1d does), with i clipped to 90° | Eq. A8, Table A1 |

The horizon and the facet each shadow the ground, and both are applied. f is zero when hills hide the Sun. max(cos i, 0) is zero when the Sun is above the horizon but behind the tilted ground. Eq. A8 at i = 90° is A0 + 0.73, so `compute_forcing` refuses an A0 above 0.27, where 1 − A would go negative. The sampling range, 0.05–0.25, is inside that.

**Conventions** (the engine's, `lss.ephem.core`; tested):

- Latitude planetocentric, longitude east, degrees.
- The local frame is east-north-up on the normal of the 1737.4 km reference sphere. The Sun's elevation is measured from that frame's horizontal plane, not from the sloped ground.
- Azimuths, of the Sun and of the aspect, are clockwise from north, 0–360°.
- Slope is the facet's angle from the horizontal. Aspect is the azimuth the facet faces: its downhill direction. At a southern-hemisphere point an equator-facing slope has aspect 0°.

**Slope and aspect.** They come from the engine (`lss.terrain.slope`, `SLOPE_VERSION` 2) on the near-field layer that `resolve` picks for the point: the 10 m polar map where it holds the 5 km cap (above), the 80 m polar map elsewhere south of about 80°S, the 240 m map to about 74°S (and in that map's corners), and `LDEM_128` elsewhere, including the whole north polar region. The definition is the engine's slope at a point, which reproduces Barker et al. (2021)'s published slope maps: central differences across the pixel containing the point (Penumbra Luna methodology §5.6).

- *Polar maps:* `slope_aspect`, with ground steps divided by the map's scale factor. The baseline is two pixels each way: 20 m on the 10 m map, 160 m on the 80 m map, 480 m on the 240 m map.
- *Global map:* `slope_aspect_lonlat`, with a matched east-west baseline (Penumbra Luna §5.6.1). North-south the difference spans two pixels, 474 m. East-west it spans n = round(1 / cos(lat)) pixels each side (`ew_offset_px`): n = 1 below 48.19°, 2 at 60°, 11 at 85°, 29 at 88°, 57 at 89°. The east-west baseline therefore stays between 2/3 and 4/3 of the north-south one at every latitude, instead of shrinking as cos(lat) to 8 m at 89°, where the map's 0.5 m height steps used to inflate the slope. Below 48.19° the slope is bit for bit what it was. The window read is widened east and west to hold the n-th neighbours.
- *Aspect* is the downhill azimuth, clockwise from north, from the same differences (Penumbra Luna §5.6.2). On a polar map the map-axis gradient is turned into east and north at the point itself (`slope_aspect(..., frame_x_m=, frame_y_m=)` with the point's map position), the frame in which the Sun's azimuth is computed; the gradient and the slope stay the pixel's. The engine's default, the pixel centre's frame, differs by the angle the two positions subtend at the pole: about the offset across the meridian over the distance from the pole, 0.015° at 85°S 90°E on the 80 m map and up to 0.03° at the 88°S comparison points, growing to degrees within a kilometre of the pole. On the global map east and north are the grid's own directions.
- *What this module adds:* reading the pixels, and two conventions. The engine gives NaN aspect on a flat pixel; here a flat facet has aspect 0. Where the engine gives no slope, `compute_forcing` raises `ValueError` with the reason. With `TERRAIN_LAYERS` that happens in two places. On the global map, within 0.0081° (about 246 m) of the north pole: the pole row of `LDEM_128` (1/128°), where east and north are undefined and the engine has no slope, plus about 10 m where the window would span every longitude, which the engine refuses for the same reason (the global map is never the near field near the south pole). And at exactly 90°S, where the aspect has no frame: the point is the pole itself, so east and north are undefined there, though the 10 m pixel's slope is defined (the pole is a pixel corner on the 10 m and 80 m maps). That point has zero area, so a sampler never draws it. Three metres from the pole the facet is given, with its aspect turned by 45° from the pixel centre's frame, and 30 m from it by 8°: the point's frame is the one its Sun azimuth is in, and it changes quickly that close to the pole. The horizon and the visible fraction are given at the pole itself (0 missing samples), so a flat facet supplied through the overrides works there.
- Every call checks that the slope from `slope_aspect` or `slope_aspect_lonlat` equals the engine's slope-only `slope_deg` or `slope_deg_lonlat` exactly, on the same pixels.

Why this definition: it is the engine's, so the facet matches Penumbra Luna's published slope statistics, and it is the finest the near-field layer resolves. The alternatives measured below change the flux materially at a polar point. The slope definition for training was settled as this one; at the held-out evaluation the polar sites are also run with a matched plane-fit slope through the slope and aspect overrides.

**Distance.** The true distance at each sample, not 1 AU. The Sun–Moon distance spans about 0.981–1.019 AU over a year: Earth's 0.983–1.017 widened by the Moon's orbit (0.0026 AU). Against a fixed 1 AU that is −3.8% to +4.0% in flux.

**Sampling.** n uniform samples per period, t_k = k T / n, k = 0 … n − 1, with no duplicated endpoint. The default is T = 29.530589 d (mean synodic month) and n = 709, giving dt = 3598.65 s. That is the step closest to an hour that divides the period evenly; 708 would give 3603.7 s, over the solver's hourly limit. The engine's internal grid is set to dt, so it evaluates the Sun at exactly those instants plus the endpoint, which is dropped. Each sample is an instantaneous value, not an average over the step.

**Visibility for the Sun alone.** `compute_visibility(..., bodies=("SUN",))` computes the Sun and not the Earth. A body's visibility depends only on its own ephemeris and the horizon, so the Sun is identical to the Sun of a full call: tested exactly here at both demonstration points, for every per-sample array and the flux. It takes about half the series time (median 0.022–0.027 s against 0.038–0.052 s per cached window).

**Horizon reuse and gaps.** `compute_visibility` reads horizons through the engine's cache (`LSS_DATA_DIR/cache/horizon/`, keyed on point, height, settings and terrain stack). A point's first window computes its horizon, and later windows load it. A 10 m near field is a different stack, so it has its own cache key: points on the 10 m map get new horizons, and every other point keeps its key. The missing-sample count is always returned. A nonzero count also raises `HorizonGapWarning`, so a gap is never silent.

*Rays across a pole.* Up to engine `1e45c30`, every horizon north of 76.81°N had a few missing ray samples (2 at 77–85°N, 4 at 88°N, 12 at 89°N, 1,375 at 89.9°N, of 30,164,400). From 76.81°N, 400 km rays reach the pole, and `LDEM_128`'s first line of pixel centres lies 1/256° short of it, so a sample between that line and the pole had no line beyond it to interpolate with. Since `4f82aa9`, horizon windows of `LDEM_128` that reach a pole add that edge line again beyond it, rolled half-way round (180° of longitude), which is the next line of centres along every meridian through the pole (Penumbra Luna methodology §3.5). Horizons north of 76.81°N now have no missing samples, and where the old horizon had data it is bit-identical. Slope windows are unchanged. The horizon cache key did not change, so the 45 cached horizons computed before the fix (77–89°N, all on `LDEM_128` alone, each with 2, 4 or 12 missing samples) were deleted on 2026-11-28 and are recomputed on demand. No cached horizon was on `LDEM_128` alone south of 76.81°S. With `TERRAIN_LAYERS` or `LAYERS_80M` no point is refused; with a custom layer list the engine raises `HorizonUnavailable` with its reason. Windows outside the kernels' coverage (1900 to 2051-01-01 TDB) raise `OutOfCoverage` before any computation.

**Tests** (`tests/test_forcing.py`; `data` tests need `LSS_DATA_DIR`). Every test location is checked to be at least 50 km from each of the 23 sites; no test reads a site's terrain.

| Test | Tolerance | Data |
|---|---|---|
| Eq. A8 at 0, 45, 60 and 90° against closed forms and `tests/synthetic_forcing.py` | 10⁻¹² | no |
| Flat ground: cos i = sin e; aspect and azimuth conventions (equator-facing beats pole-facing; east-facing beats west-facing in the morning; normal incidence) | 10⁻¹² | no |
| Flux exactly 0 where f = 0 or cos i ≤ 0, otherwise the formula | 10⁻¹² W m⁻² | no |
| Sample times: 709, uniform, no endpoint, dt ≤ 3600 s | 10⁻⁶ s | no |
| Slope and aspect through the engine, recovered from tilted planes on synthetic polar stereographic windows (both poles, five longitudes) and latitude/longitude windows (60°S to 89°N, with the matched east-west baseline); `slope_aspect` and `slope_aspect_lonlat` slopes equal to `slope_deg` and `slope_deg_lonlat`; the baselines | 0.01° slope; 0.01° (polar) and 0.05° (lat/lon) aspect; exact; 10⁻⁹ relative | no |
| Conventions: flat facet aspect 0; no slope or no aspect raises; a lat/lon window too narrow for the matched offset gives no slope; on an image of `LDEM_128`'s geometry, refused within 0.0081° of either pole and given at 0.0082° and 0.01° | exact | no |
| Sun distance over 2027 within 0.980–1.020 AU and spanning below 0.984 and above 1.016 | as stated | yes |
| Flat ground, zero horizon, 5°N and 45°S: flux against an independent evaluation from raw SPICE (elevation from the dot product with the sphere normal) and `synthetic_forcing.albedo`, wherever the whole disc is up; 0 wherever it is down | 10⁻⁶ W m⁻² | yes |
| 45°S, zero horizon: a 20° equator-facing slope gets more flux at the highest Sun and over the period than a pole-facing one | exact inequality | yes |
| Horizon gaps warn and report the count; windows outside the kernels raise | exact | yes |
| Demonstration points (85°S 90°E, 5°N 60°W): the Sun-only call equals a full call (both bodies) in every per-sample array and the facet; f, Sun azimuth and elevation equal `compute_visibility`'s Sun output on the same grid and layers; distance equals R☉ / sin(apparent radius) from the engine's series; flux zero exactly where hidden or behind the facet; output meets the solver contract and `solve_periodic` converges; slope equal to the engine's `slope_stats` (on the 10 m map at 85°S 90°E) / `global_slope_stats` at the point | exact; 10⁻⁹ relative; exact; 10⁻⁹° | yes |
| Point-frame aspect: a plane defined in the frame of a point off its pixel's centre (600 m to 152 km from the south pole, 900 m from the north pole, 10 m and 80 m pixels) is recovered in that point's frame; the pixel-centre frame differs by the meridians' turn; the slope is the same in both; a sloped facet at the pole itself is refused | 0.001°; 10⁻⁶°; exact | no |
| `compute_forcing` defaults to `TERRAIN_LAYERS` (the engine's `LAYERS_10M`, the same object as its `LAYERS`: `LAYERS_80M` in order plus the 10 m map) | exact | no |
| 85°S 90°E on the 80 m map (`LAYERS_80M`): slope 1.969769280922001° and aspect 288.99954° | exact; 10⁻⁵° | yes |
| 10 m map: the stack at 85°S 90°E is 10 m to 5 km, 80 m, 240 m; the 3 × 3 facet read equals the engine's own window (`DemWindow.grid`) there; baseline two 10 m pixels over the scale factor; `compute_forcing` there records the 10 m near field, "high" fidelity and 0 missing samples | 10⁻¹² m; exact | yes |

The zero-horizon tests replace the engine's horizon cache lookup inside the test (pytest `monkeypatch`), so the whole engine path runs on a horizon of 0°.

**Measurements** (exploratory; start 2027-01-01T00:00Z, one synodic month, A0 = 0.12, solver defaults with H = 0.068 m; Intel Core Ultra 9 275HX).

*Observer height, 0.1 m against 1 m* (the dataset default is open):

| Point | Mean flux, W m⁻² | Largest flux difference | Horizon difference, mean / max | Surface T, mean | Surface T difference, rms / max |
|---|---|---|---|---|---|
| 85°S 90°E (80 m near field) | 13.093 / 13.097 (−0.03%) | 0.48 W m⁻² | +0.001° / +0.004° | 97.77 / 97.79 K | 0.05 / 0.71 K |
| 5°N 60°W (`LDEM_128`) | 361.366 / 361.367 (−0.0003%) | 0.80 W m⁻² | +0.17° / +0.44° | 211.18 / 211.19 K | 0.06 / 1.46 K |

The two heights differ only around sunrise and sunset, by a sample or so of illumination, and in the night minimum by under 0.01 K. At the equatorial point the lower viewpoint raises the horizon by 0.17° on average. That is the near-field map's own tilt seen from closer to the ground, which the facet term already accounts for.

*Time per window* (one process, numba kernels already loaded): 3.5–4.2 s with the horizon computed (almost all of it the horizon), 0.11–0.36 s with it cached (visibility 0.08–0.26 s, distance 0.02–0.08 s, facet under 0.04 s), at either point (2026-11-24, both bodies computed). A point with four windows costs about 4 s plus 4 × 0.25 s. The horizon kernel is numba-parallel over every core. With the Sun alone (2026-11-25, 0.1 m, median of 10 cached windows, the old and new code run alternately): 0.050–0.052 s against 0.078–0.082 s at 85°S 90°E, 0.035–0.038 s against 0.052–0.054 s at 5°N 60°W, and 0.035 s against 0.055–0.064 s at 88°N 133°E. The facet read takes under 1 ms on the global map and 12 ms on the 80 m map, as before.

*Hourly point samples against 60 s samples* (same point and window, each run to steady state; the 60 s surface temperature interpolated to the hourly times): mean flux differs by −6×10⁻⁵ (polar) and −2×10⁻⁵ (equatorial), relative. Surface temperature differs by 0.16 K rms (95th percentile 0.07 K, largest 2.1 K at a brief grazing sunrise) at the polar point, and by 0.03 K rms (95th percentile 0.004 K) at the equatorial point. The equatorial largest, 0.73 K, is at the period's wrap (next item); elsewhere it is at most 0.011 K.

*The period's wrap.* The forcing repeats one mean synodic month. A point's actual noon-to-noon interval differs from it: by −1.85 to +1.95 h (standard deviation 1.3 h) at 5°N 60°W over 2025–2045. So where the series wraps around, the Sun jumps by up to about 1.9 h of hour angle. In the equatorial sample window the wrap falls in the afternoon, and the flux steps by 20 W m⁻² where the hourly change is 7 W m⁻². If the wrap falls at sunrise or sunset, the periodic day is up to 1.9 h longer or shorter than the real one. At the poles the Sun's declination also drifts over the month (seasons; open decision 2 of the planning package).

*Engine update to `4f82aa9` and the 10 m near field (2026-11-28).* The forcing was recomputed with `main`'s code (engine `1e45c30`, default layers, pixel-centre aspect) and the new code (`TERRAIN_LAYERS`, point-frame aspect), at 0.1 m, A0 0.12, from 2027-01-01, at both demonstration points (also at 1 m) and 25 south polar points: 10 longitudes at 85°S, 7 at 88°S (the points of the previous engine update), 4 at 83°S and 2 at 82°S (on both sides of the 10 m map's 5 km edge) and 2 at 80°S. Every point is at least 50 km from all 23 sites. A third run, the new code with the engine's default `LAYERS` of that commit (the 80 m near field, now `LAYERS_80M`), isolates what the 10 m map changes.

- *5°N 60°W:* identical in every output, at both heights.
- *Default layers (80 m near field), new code:* at all 27 points the horizon, its cache key, the visible fraction and the slope are identical to `main`'s. Only the aspect moves, back to the point's frame: at 85°S 90°E from 288.98443° to 288.99954°, the value before engine `1e45c30`; at the other polar points by up to 0.030°.
- *Which points get the 10 m map:* 20 of the 25 (all at 85°S and 88°S, 2 of the 4 at 83°S, 1 of the 2 at 82°S, none at 80°S), plus 85°S 90°E. At the other five the stack and horizon are unchanged, and the flux within 0.005 W m⁻² (from the aspect frame).
- *Horizon (0.1 m), 10 m against 80 m near field, at the 20 points:* the largest difference per point is 0.001–3.44° (median over points 0.98°), the 95th percentile 0.0007–3.05° (median 0.57°), and the median 0.0001–1.50° (median 0.004°). At 85°S 90°E, which lies on smooth ground, they are 0.002°, 0.001° and 0.0005°. Every new horizon has 0 missing samples.
- *Facet* (the 21 points on the 10 m map): the 10 m map gives a 20 m baseline instead of 160 m. Slope changes by a median 0.87° (up to 3.90°) and aspect by a median 7.1° (up to 60.9°). At 85°S 90°E the slope goes from 1.970° to 1.991° and the aspect from 289.0° to 317.1°. This is a change of scale, not a disagreement between the maps: the 10 m map sampled at the 80 m map's own 3 × 3 stencil (160 m baseline) gives the 80 m map's slope within a median 0.08° (up to 0.33°) and its aspect within a median 1.0° (up to 6.9°).
- *Mean flux over the window:* at 85°S 90°E, 13.091 → 15.770 W m⁻² (+20.5%), all of it from the facet (the 10 m horizon with the old facet changes it by under 0.01%). Over the 15 of the 20 points that are lit in this window, the change is −20% to +108% (median +6.6%); the other 5 are dark in this window at both resolutions. With the old facet kept, the horizon alone changes mean flux by at most 1.2% at 14 of the 15, and by −11.8% at 83°S 135°E, where the near-field horizon rises by up to 2.6° (median 0.32°) towards the Sun's path. The facet is the larger term, as the slope-baseline table below anticipated: with the Sun a few degrees up, a few degrees of slope or aspect move cos i by tens of percent.
- *Time:* a new horizon on the 10 m near field took 5.8–6.7 s (8.2–8.9 s for the first in a process, which opens the file), against 5.7–6.5 s on the 80 m near field in the same session. A cached window took 0.043–0.050 s at 85°S 90°E and 88°S 17°E on the 10 m map, against 0.044–0.052 s on the 80 m map; the facet read is 11–12 ms on either. At 5°N 60°W it is 0.032 s before and after.
- *North of 76.81°N:* at 77, 80, 85, 88, 89 and 89.9°N (107°E and 53°W), 0 missing samples (5.4–6.8 s per horizon). Recomputing three of the deleted horizons (77°N 107°E, 85°N 13°W, 89°N 147°E) with the old code gives 2, 2 and 12 missing samples, as cached; the new code gives 0, with every azimuth bit-identical.

*Engine update to `1865e8f` (2026-11-28).* The engine's default `LAYERS` now include the 10 m map; `TERRAIN_LAYERS` is unchanged (the same layers, in the same order). With `main`'s code (engine `4f82aa9`) and the new code, at 0.1 m, A0 0.12, from 2027-01-01: `compute_forcing` with `TERRAIN_LAYERS` at both demonstration points (also at 1 m) and 12 south polar points (the 10 longitudes at 85°S of the previous update, on the 10 m map, and 83°S 95°W and 82°S 105°E, off it) gives identical arrays, facet, stack and fidelity, each from the same cached horizon. The `TERRAIN_LAYERS` horizon cache key is identical at all 1,800 points of the horizon-similarity study (all cached). The seed-0 sampler v2 manifest and its configuration file are byte-identical. `LAYERS_80M` gives the old default's layer list, stack, fidelity, cache key and forcing at 85°S 90°E (1 m and 0.1 m).

*Engine update to `1e45c30` (2026-11-25).* The forcing was recomputed with the old and the new code at 127 points (0.1 m, A0 0.12, 2027-01-01): 10 longitudes at each of 50, 60, 70, 80, 85, 88 and 89°N and 50, 60, 70, 80 and 85°S, and 7 at 88°S. Every point is at least 50 km from all 23 sites; at 89°S none is, and at 88°S only 7 of 36 candidate longitudes are. The horizons, their cache keys, the visible fraction, the Sun's direction and the distance are identical at every point. At 5°N 60°W every output is identical. On the global map at 50°N–89°N and 50°S, where n ≥ 2, the slope changes: median absolute change 0.03° at 50°N, 0.6° at 70°N, 1.7° at 80°N, 2.6° at 88°N and 3.4° at 89°N. The median slope at 88°N falls from 10.9° to 6.6°. The mean flux over the window changes by up to 23.8 W m⁻² at one 85°N point, where the old slope was 51° and is now 27°. On the polar maps (60°S and south) the slope is the engine's `slope_deg` value, which the old code computed separately and matched to 10⁻⁹. At 10 of 47 points the two differ by at most 4×10⁻¹⁵° (rounding). The aspect moved by 0.004–0.03°, from the engine's pixel-centre frame (since `4f82aa9` the aspect is in the point's frame again). Mean flux changes by at most 0.006 W m⁻² (5.5×10⁻⁴ relative), and at 85°S 90°E by −0.0015 W m⁻² (−1.2×10⁻⁴).

*Slope baseline.* The engine's 2-pixel central differences against a least-squares plane over 3×3, 5×5 and 9×9 pixels:

| Point | Definition | Slope, aspect | Mean flux change | Surface T change, mean / max |
|---|---|---|---|---|
| 85°S 90°E (80 m) | central differences (used) | 1.97°, 289.0° | | |
| | plane 3×3 (240 m) | 2.08°, 295.8° | +6.1% | +1.1 / 2.8 K |
| | plane 5×5 (400 m) | 1.83°, 291.0° | +0.6% | +0.2 / 3.3 K |
| | plane 9×9 (720 m) | 0.90°, 295.6° | −3.4% | −0.3 / 18.3 K |
| 5°N 60°W (237 m) | central differences (used) | 0.67°, 275.2° | | |
| | plane 3×3 | 0.49°, 286.9° | −0.02% | −0.01 / 3.0 K |
| | plane 5×5 | 0.26°, 306.8° | −0.02% | −0.01 / 6.9 K |
| | plane 9×9 | 0.32°, 342.3° | −0.05% | −0.03 / 8.4 K |

With the Sun a few degrees up, as at the poles, a 1–2° change of slope or aspect moves cos i by tens of percent. The facet scale therefore matters at polar points. At the equator it matters only near sunrise and sunset.

**Limits.**

- Direct sunlight only: no light scattered from, or heat radiated by, surrounding terrain (see Limitations). Polar night minimums are not predictions.
- The facet is one plane over a two-pixel baseline (20 m on the 10 m map, 160–480 m on the other polar maps; on the global map 474 m north-south and a matched 320–630 m east-west); roughness below that scale is not resolved. No facet within 0.0081° of the north pole, nor at exactly 90°S.
- Terrain resolution differs between training and test. The training near field is 10 m south of about 82–84°S (every point south of 84°S, about half at 82–83°S, a few further out along the map's diagonals), and 80 m elsewhere south of 80°S. At the 8 tiled polar test sites the near field is the 5 m PGDA site map, a 10 m facet baseline against 20 m at the nearest training points; Under `TERRAIN_LAYERS` (the engine's default since `1865e8f`) the polar sites without a tile at their point (the six Artemis III regions there) get the 10 m map, the same as training (a copied engine test checks every site's stack). The facet scale and the horizon sharpness both differ where the resolutions differ.
- One mean synodic month is treated as periodic (the wrap above).
- Each sample is an instant, so illumination events shorter than an hour can be missed or over-weighted.
- Sun elevation is for the disc centre; partial discs enter through f, while cos i uses the centre direction.

## Training data and sampling

### Sampling design

Code: `src/lunar_thermal/sample_sites.py` (sampler version 2); tests: `tests/test_sampling.py`. Written with AI assistance (Claude Code). The module picks the training and development points, gives each its parameters and window dates, and writes the manifest the dataset builder reads. It is also the leakage guard for the 23 held-out sites. It reads the sites' coordinates from the vendored registry (`lss/registry/sites.yaml`, through `load_sites`), never from a hand-copied list, and computes nothing at them.

**Bands.** Points are shared between latitude bands in fixed proportions. The table is data (`Band` records; `BANDS_V2`, the default), and a different one can be loaded from JSON (`bands_from_json`, or `--bands` on the command line) without a code change. Counts per band are allocated rather than drawn (largest remainder), so a manifest's band shares match the table to within one point. Version 2 splits the v1 south polar band (90–80°S, 50%) at 86°S into a near-pole sub-band and the rest. The sub-band's bounds and both shares are provisional: they are set with the exclusion radius after review (see "Remaining area near the pole" below).

| Band | Latitudes | Share | Dev blocks | Held-out sites it stands for | Terrain stack recorded (seed 0, 6,000 points) |
|---|---|---|---|---|---|
| `south_near_pole` | 90–86°S | 5% (provisional) | 2 | the 7 sites at 86.8–89.8°S | 300: 10 m polar map near field to 5 km, 80 m and 240 m beyond |
| `south_polar` | 86–80°S | 45% (provisional) | 4 | the 10 sites at 83.6–86.0°S | 1,149: 10 m near field to 5 km, 80 m and 240 m beyond; 1,551: 80 m near field, 240 m far field |
| `south_subpolar` | 80–74°S | 10% | 4 | none; the transition from the polar maps | 492: 240 m polar map; 108 in the 80 m map's corners: 80 m near field, 240 m far field |
| `mid` | 74°S–74°N | 30% | 12 | the 6 Apollo sites, 9.0°S–26.1°N | 1,659: `LDEM_128` alone; 126: 240 m near field with an `LDEM_128` far field (where 400 km rays leave the 240 m map); 15: 240 m polar map alone |
| `north_polar` | 74–90°N | 10% | 4 | none | 600: `LDEM_128` alone |

Half the points go south of 80°S because 17 of the 23 sites are there. Their illumination (the Sun always near the horizon, long shadows from distant terrain) is the regime the surrogate most needs to learn and the one least like the equatorial forcing. The sub-band exists because the exclusion circles cover most of the area near the pole, where 7 of the sites are; without its own share, uniform sampling over 90–80°S put almost no points there (v1, seed 0: 17 of 3,000 south of 88°S). The 6 Apollo sites span the mid-latitude band, which covers near and far side. The two smaller bands have no held-out site: 74–80°S fills the gap between the polar and mid-latitude regimes, and 74–90°N gives a second high-latitude regime on different terrain and global-map horizons. Each point's actual terrain stack comes from the engine's resolver (`resolve`) over `TERRAIN_LAYERS`, the same layers the forcing uses (so the 10 m near field appears wherever it holds the point's 5 km cap; see "Forcing"), recorded in full: every layer, its role and the ray range it is used over, plus the engine's fidelity summary. The band's expected terrain in the table is descriptive only.

**Area-uniform within a band.** The area of a sphere between latitudes φ and φ + dφ is proportional to cos φ dφ = d(sin φ). So drawing sin(latitude) uniformly between the band's limits, and longitude uniformly, is uniform by area (`draw_area_uniform`). Drawing latitude itself uniformly would crowd points towards the poles. Dev points are drawn uniformly by area inside a disc instead (`draw_in_cap`: cos of the angular distance from the centre uniform, bearing uniform). The tests check both with a Kolmogorov–Smirnov test at significance 0.001 on 20,000 draws, and check that the same test rejects latitude drawn uniformly in degrees.

**Exclusion radius.** A candidate closer than the exclusion radius to any of the 23 sites is rejected and another drawn (rejection sampling). Distance is great-circle distance on the engine's 1737.4 km sphere (`MOON_RADIUS_M`), by the haversine formula. What is kept is uniform by area over the band minus the exclusion circles (and, for training points, minus the dev buffers below). Each point records its nearest site and the distance to it. The radius is an instrument: it starts at 50 km and is set after review of the horizon-similarity study below. That study uses ordinary points only; nothing is sampled at or around a site.

What 50 km removes, by exact quadrature (`excluded_area`; overlapping circles counted once):

| Region | Area excluded | Share of the region |
|---|---|---|
| `south_near_pole` band (90–86°S) | 31,500 km² | 68.2% |
| `south_polar` band (86–80°S) | 34,800 km² | 14.4% |
| 90–88°S | 10,600 km² | 91.9% |
| 88–86°S | 20,900 km² | 60.3% |
| 86–84°S | 22,300 km² | 38.6% |
| 84–82°S | 12,500 km² | 15.5% |
| 82–80°S | 0 | 0 |
| `mid` band | 47,100 km² (the six Apollo circles) | 0.13% |
| `south_subpolar`, `north_polar` | 0 | 0 |

The sampler agrees: in the seed-0 draw, 1,500 of 2,221 training candidates in the sub-band were rejected by the sites (67.5%, against 68.2%) and 908 of 6,431 in 86–80°S (14.1%, against 14.4%); a test checks both within 4 binomial standard errors.

Several held-out sites are almost the same place: PGDA Site20 and the Artemis III Mons Mouton candidate are 0.3 km apart, Site06 and Nobile Rim 1 4.1 km, Site23 and Malapert Massif 4.4 km, Site01 and Site04 10.1 km. The exclusion treats every site alike, so this changes nothing here; it matters when the held-out results are read, since those sites are not independent tests.

**Why shared far-field terrain is not leakage.** A horizon is traced out to 400 km, so a training point 50 km from a site sees much of the same distant terrain: the same crater rims and massifs on its horizon, at slightly different angles. That is not leakage. The surrogate learns a map from a forcing series (absorbed flux) and H to temperatures, and that map is the same physics at every location. Nothing about a site's identity or its temperatures enters training. What would leak is the same, or nearly the same, forcing in both sets: a point so close to a site that its horizon, and so its sunlight, is effectively the site's own. The exclusion radius is there to prevent that, and the horizon-similarity study measures how quickly that resemblance fades with distance. A limit stays: training points just outside the radius have forcing more like the sites' than a random place on the Moon would, which makes the held-out test somewhat easier than a test on unseen terrain would be.

**Leakage guard in the writer.** `write_manifest` re-checks every row before writing anything. It recomputes each point's distance to every registry site rather than trusting the stored value, refuses any row closer than its exclusion radius, recomputes every dev point's distance to every training point and refuses one closer than its dev buffer, refuses analysis-only rows (the similarity study's points) by type and by flag, refuses any split other than train and dev, refuses duplicate ids, and refuses a row whose terrain stack uses a 5 m PGDA site map (product 78, which lies on held-out sites; at 50 km no point comes close to one, but a much smaller radius could).

**Spatially blocked dev split.** Dev measures generalization to terrain the model has not trained on nearby, not interpolation between neighbouring training points. The design (`dev_block_layout`, `_draw_training`, `_draw_dev`):

- Each band has K dev blocks (`Band.dev_blocks`; 2 in the sub-band, 12 in the mid band, 4 elsewhere): discs of equal radius ρ, sized so their total area is 15% of the band's area outside the exclusion circles (K × cap area(ρ) = 0.15 × usable area). Centres are drawn from the band's own stream and accepted if the whole disc lies within the band's latitudes (a band reaching a pole allows a disc over the pole), the centre is outside every exclusion circle, and it is at least 2ρ + D from every block already placed in the band. So a band's blocks are separate, with a gap of at least D between them.
- The band's dev points (15% of its points, rounded half up) are split evenly between its blocks and drawn uniformly by area inside each disc, outside the exclusion circles.
- Training points are drawn uniformly over the band, and a candidate within ρ + D (plus 1 m for rounding) of any block centre, of any band, is rejected. A dev point lies within ρ of its centre, so by the triangle inequality every dev point is at least D from every training point, across bands too.
- D is a parameter (`SamplingConfig.dev_buffer_m`; `--dev-buffer-km`); its default is the exclusion radius, 50 km.
- The layout depends on the seed, the band table, the exclusion radius, the dev fraction and D, never on point counts. Training and dev points are interleaved within a band by a seeded permutation, so ids say nothing about the split. Each dev row records its block (`dev_block`) and D (`dev_buffer_m`); the blocks' centres and radii are in the config JSON.

Splits stay by point: a point's four windows, its H, its A0 and its horizon are all fields of its one row. Splitting by window would put the same place, the same horizon and the same H in both sets.

The cost is training area near the blocks. In the seed-0 draw (D = 50 km), the share of each band's area outside the exclusion circles that the dev discs and their buffers take from training:

| Band | Block radius ρ | Dev discs plus buffers, share of usable area | Training candidates rejected by the buffer | Least dev-to-training distance |
|---|---|---|---|---|
| `south_near_pole` | 18.7 km | 66.9% | 466 of 2,221 | 52.2 km |
| `south_polar` | 49.7 km | 58.5% (includes the sub-band's buffers reaching past 86°S) | 3,228 of 6,431 | 51.6 km |
| `south_subpolar` | 73.0 km | 36.1% | 281 of 791 | 52.1 km |
| `mid` | 381.4 km | 19.2% | 384 of 1,915 | 57.2 km |
| `north_polar` | 93.7 km | 33.4% | 252 of 762 | 59.8 km |

About 15 points of each of those percentages are the dev discs themselves; the rest is buffer. Near the pole the cost is large, because the bands are small compared with D: the sub-band is a cap 121 km in radius. At D = 50 km no training area is left south of 88°S (the 935 km² outside the exclusion circles all lies within the two near-pole blocks' buffers), and the draw's southernmost point is at 87.79°S. With the same layout rules, the training area left in 90–88°S and 86–88°S is 207 and 7,956 km² at D = 25 km, and 881 and 10,151 km² at D = 10 km (out of 935 and 13,760 km² outside the circles). D, the sub-band's number of blocks and the block placement are open, with the radius.

**Parameters.** Drawn once per point, because they describe the place:
- H uniform on [0.02, 0.12] m. Hayne et al. (2017) measure a global (±60°) mean and mode of 0.068 m with a standard deviation of about 0.7 cm, and Table A1 gives the full range as "0 to > 0.2 m". The training range is much wider than the measured spread around the mean. That is deliberate: H is unmeasured at the 17 polar sites (see "Parameter choices"), and the surrogate should not have to extrapolate in H.
- A0 uniform on [0.05, 0.25], around Table A1's 0.12. It spans dark mare (heat1d's validation suite uses 0.06 for the Apollo mare sites) to bright highland. A0 reaches the surrogate only through the absorbed flux.

**Windows start at local midnight.** Four windows per point, each one lunation (29.530589 d) long. Each start is drawn uniformly over whole seconds from 2025-01-01T00:00:00Z to 2045-12-31T23:59:59Z, then moved forward to the first local midnight at the point at or after it (`align_to_local_midnight`): the instant at which the Sun's hour angle at the point is 180°. The solver treats the window as periodic, so the end of the window wraps onto its start; at local midnight, at low latitudes, both sides of the wrap are deep night and nearly the same, where a random start could put the wrap at noon or at the terminator.

- The hour angle is the point's longitude minus the sub-solar longitude, the longitude of the Sun's direction from the Moon's centre in the engine's Moon-fixed frame (`MOON_ME_DE421`, light time and stellar aberration corrected, from the engine's SPICE kernels; `sun_hour_angle_deg`). From the Moon's centre rather than the point, the direction differs by at most 0.0007°. The search (`next_local_midnight_et`) starts from the mean rate (360° per synodic month) and refines by Newton steps; the true rate stays within 0.6% of the mean, so it converges in a few steps and never jumps to another midnight. The shift is rounded to the nearest second (at most 0.00007° of hour angle).
- If two of a point's starts land on the same midnight (two draws in one lunation, which would give two identical samples), all of that point's starts are drawn again from the band's stream. In the seed-0 draw that happened at 137 of 6,000 points.
- Results for the seed-0 draw (24,000 windows): the hour angle at every start is within 0.00007° of 180°, checked against the engine's topocentric Sun (a test checks it within 0.002°). The largest move from a drawn instant is 29.59 d. Starts run from 2025-01-05 to 2046-01-27, and the last window ends on 2046-02-26, inside the kernels' coverage (1899-12-31T23:59:18Z to 2050-12-31T23:58:50Z; the configuration is refused if a window could end outside it, allowing 31 days of shift).
- The window is one mean synodic month, and the solar day at a point is not exactly that long, so the end of the window is not exactly local midnight. At the 24,000 window ends the local solar time is within −3.9 and +3.8 local minutes of midnight (1st to 99th percentile; at most −3.9 and +3.8 minutes, about ±1.9 hours of clock time). So the wrap is at night at every latitude where the Sun sets.
- Near the poles, local midnight still fixes the Sun's azimuth (opposite the point's meridian) but not darkness: in polar summer the Sun can be up at midnight. The wrap there is a matter of the polar seasons, which one lunation does not capture (see the deferred full-year forcing).

The held-out sites' evaluation dates are fixed at the freeze, not here.

**Reproducibility.** One integer seed fixes everything. Each band has its own random streams for training locations, dev blocks, parameters, windows and the train/dev interleaving, and each dev block its own for dev locations, derived from the seed and a CRC-32 of the name and purpose through NumPy's `SeedSequence`. So the same seed and configuration give a byte-identical manifest, and changing one band's count leaves the others' points unchanged. Changing a band's latitudes or blocks moves its own blocks, and so can move training points of a neighbouring band within D of them. Every row records the seed and the sampler version (`SAMPLER_VERSION`, now "2"); the writer also saves the full configuration, the excluded site ids, the dev blocks and the schema as JSON next to the CSV.

**Manifest schema** (`MANIFEST_SCHEMA`; CSV, one row per point): `point_id`, `lat_deg`, `lon_deg` (planetocentric, east longitude in [−180, 180)), `band`, `split`, `H_m`, `albedo_A0`, `window_starts_utc` (ISO 8601, `;`-separated, each at local midnight), `nearest_site_id`, `nearest_site_distance_m`, `exclusion_radius_m`, `terrain_summary`, `terrain_layers` (JSON), `seed`, `sampler_version`, `analysis_only` (always false), and, new in version 2, `dev_block` (the dev point's block id; empty for training points) and `dev_buffer_m` (D). Version 2 only appends columns; every v1 column is unchanged and in its v1 position. `read_manifest` reads it back and checks the header, so it refuses a version 1 manifest.

#### Horizon-similarity study

Code: `scripts/horizon_similarity.py`, with its points from `sample_similarity_pairs` in `sample_sites.py`. Written with AI assistance (Claude Code). It measures how quickly two places stop resembling each other with distance, in horizon, forcing and temperature, as evidence for the exclusion radius. It measures; it does not set the radius.

**Points.** Ordinary points only: no site horizons, no rings, nothing placed relative to a site. In each band of `BANDS_V2`, 30 anchors, area-uniform in the band. Each anchor has one partner at each of 1, 2, 5, 10, 20, 35, 50, 75, 100, 150 and 200 km on a random bearing (1,800 points in all). Every anchor and partner is at least 50 km from every held-out site (the nearest is 50.05 km) and off the 5 m site tiles; a partner that fails gets a new bearing, and an anchor whose partner keeps failing is replaced. Partners may leave the anchor's band: 127 of the sub-band's 330 do, since the 90–86°S cap is only 121 km in radius. Background: pairs of a band's anchors more than 500 km apart, at most 200 per band (a seeded subset): 200 in `south_subpolar` and `mid`, 143 in `north_polar`, 29 in `south_polar`. The sub-band has none (it is 242 km across), so its curves are compared with the `south_polar` band's background.

**Per point.** The horizon from the engine (`cached_horizon`) over the training terrain (`TERRAIN_LAYERS`), observer height 0.1 m, default horizon settings (0.1° azimuth steps, 400 km). Forcing from `compute_forcing` with A0 = 0.12 and the point's own facet, for one window per anchor: one instant per band is drawn from the seed, and the anchor's window starts at the first local midnight at the anchor at or after it. The anchor's partners use the same window, so both points of a pair see the Sun at the same clock times; a background pair (A, B) uses A's window for both. Surface temperature from `solve_periodic` at the default grid with H = 0.068 m. All 1,800 horizons have zero missing samples, and every solve converged. One partner (`south_polar`, 35 km, at 79.995°S 92.26°E) has no forcing: it lies in the 80 m map's edge pixel, where `terrain_facet` refuses ("not inside 80 m polar map's interior"); that one pair is left out.

**Per pair**, six dissimilarities, each 0 for identical points: horizon RMS difference over azimuth (deg) and 1 − r (r the correlation of the two profiles); flux RMS difference divided by the pair's mean flux, and the difference in sunlit fraction (share of samples with absorbed flux > 0); surface-temperature RMS and maximum difference (K).

**Primary comparison: same local time.** The flux and temperature measures compare the two points at the same local time: the second point's series is re-started at its own local midnight (rolled by the hour-angle difference, treating the window as periodic, as the solver does). Training windows start at each point's own local midnight, so this is the comparison that matches the training data: what a training sample near a test point would actually present. Sunlit fraction is the same under either comparison (a roll doesn't change it), and the horizon measures have no time. Two supplementary sets, labelled as such, help read them:
- *same clock time*: the flux and temperature measures with both series over the same clock times, as computed. Two points at different longitudes are then at different local times, and the background is dominated by that: day against night in the mid band. This was the study's primary comparison when it was first reported (see the changelog);
- *flat facet*: the flux and temperature measures with both points on a level facet, at the same clock time, which removes the point's own 2-pixel slope and leaves the horizon's effect.

For each band and measure, the figures show the median and interquartile range against separation, with the background median and IQR (`docs/figures/horizon_similarity_<band>.png`). s50 and s90 are the separations at which the median first covers 50% and 90% of the way from 0 to the background median, interpolated linearly in separation (from 0 at 0 km). With 30 anchors the medians are noisy (the curves are not monotonic), so a first crossing can be early.

**Results.** s50 / s90, km (> 200: not reached by 200 km). Flux and temperature at the same local time (primary); the same-clock-time rows (italic) are supplementary:

| Measure | `south_near_pole`¹ | `south_polar` | `south_subpolar` | `mid` | `north_polar` |
|---|---|---|---|---|---|
| Horizon RMS | 4.2 / 11 | 3.5 / 25 | 3.1 / 18 | 4.2 / 132 | 1.2 / 10 |
| Horizon 1 − r | 19 / 34 | 8.3 / > 200 | 9.0 / 79 | 3.2 / 38 | 4.0 / 17 |
| Flux RMS / mean | 1.4 / 23 | 1.5 / 24 | 1.7 / 7.4 | 8.6 / > 200 | 0.9 / 4.0 |
| Sunlit fraction | 1.7 / 3.7 | 6.7 / 23 | 2.4 / 17 | 10 / > 200 | 0.9 / 4.5 |
| Surface T RMS | 1.3 / 8.7 | 1.8 / 24 | 2.2 / 29 | 6.4 / > 200 | 0.9 / 5.5 |
| Surface T max | 0.8 / 30 | 1.2 / 86 | 0.9 / 17 | 1.1 / 9.8 | 0.7 / 5.2 |
| *Flux RMS / mean, same clock time* | 1.7 / 92 | 2.3 / 33 | 4.9 / 195 | > 200 / > 200 | 2.4 / 17 |
| *Surface T RMS, same clock time* | 5.5 / 196 | 8.7 / > 200 | 69 / > 200 | > 200 / > 200 | 9.2 / > 200 |
| *Surface T max, same clock time* | 0.8 / 28 | 1.2 / 81 | 1.1 / 99 | > 200 / > 200 | 0.9 / 17 |

¹ against the `south_polar` band's background.

Medians at 1 km, 50 km and 200 km, and the background median (flux and temperature at the same local time unless labelled):

| Measure | `south_near_pole` | `south_polar` | `south_subpolar` | `mid` | `north_polar` |
|---|---|---|---|---|---|
| Horizon RMS, deg | 1.9 / 5.7 / 5.6 / 5.6 | 1.2 / 4.4 / 5.6 / 5.6 | 1.8 / 6.0 / 6.7 / 5.8 | 1.6 / 4.0 / 5.3 / 5.2 | 2.3 / 5.9 / 5.7 / 5.0 |
| Flux RMS / mean | 1.07 / 2.77 / 2.78 / 2.75 | 1.18 / 2.87 / 2.84 / 2.75 | 0.66 / 2.00 / 2.38 / 1.82 | 0.13 / 0.21 / 0.34 / 0.52 | 0.84 / 1.68 / 1.66 / 1.56 |
| Surface T RMS, K | 25 / 66 / 71 / 60 | 19 / 59 / 64 / 60 | 17 / 57 / 70 / 53 | 8.7 / 18 / 26 / 30 | 30 / 53 / 48 / 52 |
| *Flux RMS / mean, same clock time* | 1.06 / 2.76 / 2.96 / 3.24 | 1.18 / 2.84 / 2.96 / 3.24 | 0.66 / 1.89 / 2.49 / 2.71 | 0.13 / 0.24 / 0.40 / 2.03 | 0.83 / 1.64 / 2.14 / 2.45 |
| *Surface T RMS, same clock time, K* | 25 / 70 / 83 / 90 | 19 / 58 / 61 / 90 | 17 / 52 / 73 / 107 | 8.7 / 22 / 27 / 159 | 30 / 56 / 74 / 107 |
| *Flux RMS / mean, flat facet (same clock time)* | 0.60 / 2.34 / 2.76 / 2.97 | 0.27 / 1.84 / 2.37 / 2.97 | 0.18 / 0.81 / 1.60 / 2.63 | 0.010 / 0.065 / 0.23 / 2.06 | 0.34 / 0.84 / 1.43 / 2.54 |
| *Surface T RMS, flat facet (same clock time), K* | 14 / 41 / 61 / 81 | 6.9 / 39 / 53 / 81 | 7.7 / 31 / 52 / 100 | 2.6 / 9.7 / 22 / 160 | 17 / 37 / 51 / 109 |

**Reading the results.**
- *Polar and high-latitude bands* (where 17 of the 23 sites are). Horizons decorrelate within tens of kilometres: the horizon RMS difference reaches 90% of background by 10–25 km, and is at background by 50 km in the sub-band (5.7° against 5.6°) and at 79% of it in `south_polar` (4.4° against 5.6°). Flux and temperature differences reach 90% of background by about 4–30 km, and at 50 km they are at or above it. The exception is the maximum temperature difference in 86–80°S (s90 81–86 km), the noisiest measure.
- *Most of the difference near the poles comes at the smallest scales.* Even 1 km apart, points in the four high-latitude bands differ by a flux RMS of 0.7–1.2 times the mean flux and a temperature RMS of 17–30 K. Much of that is the point's own facet: on a flat facet (at the same clock time, which 1 km apart differs little from the same local time) those fall to 0.2–0.6 and 7–17 K. The engine's 2-pixel slope (20 m or 160 m baseline) varies from pixel to pixel, and with the Sun a few degrees up it decides whether the ground is lit. So nearly identical forcing at two separate points is rare in these bands even at short range.
- *Mid band.* Horizons decorrelate more slowly (horizon RMS s90 132 km), and the forcing and temperature curves do not reach background by 200 km. That background mixes latitudes from 74°S to 74°N, so it measures latitude more than terrain; over 200 km, latitude barely changes. The absolute differences are small: a temperature RMS of 9 K at 1 km and 18 K at 50 km. The six Apollo sites are this band's; the six circles cover 0.13% of it, so the radius costs almost nothing there whatever it is.
- *Same local time against same clock time.* For partners the two hardly differ (a partner is at most a few degrees of longitude from its anchor away from the poles). The backgrounds differ a lot (mid band: temperature RMS 30 K at the same local time, 159 K at the same clock time), because unrelated points compared at one clock time are at different local times. That is why the clock-time s50 / s90 are often larger, and in the mid band not reached: the clock-time background is higher, so the curves have further to go. The same-local-time curves are the ones that correspond to how training windows are placed, so they are primary. The flat-facet set is still at the same clock time, so its backgrounds sit with the clock-time ones.
- *Limits.* 30 anchors per band, so the medians are noisy. One window per anchor, so seasonal effects at the poles are not sampled. A pair's points can use different near-field maps (10 m against 80 m) across the 10 m map's edge (103 of 329 `south_polar` partner pairs), adding a difference unrelated to distance. The 90–86°S background is borrowed. The study compares training-like points with each other, not with the held-out sites, whose 5 m terrain differs from the training terrain.

The study does not choose the radius; it is evidence for that decision, after review.

**Remaining area near the pole.** Area outside the exclusion circles in each 2° strip (`excluded_area`), its share of the strip, and the area-proportional points each strip would get at the provisional shares (6,000 points: 300 in 90–86°S, 2,700 in 86–80°S; before the dev split):

| Strip | 5 km | 10 km | 20 km | 25 km | 35 km | 50 km |
|---|---|---|---|---|---|---|
| 90–88°S | 11,161 km² (97%), 73 | 10,202 (88%), 70 | 7,323 (63%), 58 | 5,861 (51%), 52 | 3,442 (30%), 40 | 935 (8%), 19 |
| 88–86°S | 34,439 (99%), 227 | 33,747 (97%), 230 | 30,606 (88%), 242 | 28,121 (81%), 248 | 22,485 (65%), 260 | 13,760 (40%), 281 |
| 86–84°S | 57,245 (99%), 640 | 56,141 (97%), 632 | 52,583 (91%), 605 | 50,454 (87%), 588 | 45,007 (78%), 545 | 35,429 (61%), 462 |
| 84–82°S | 80,547 (100%), 901 | 80,178 (99%), 902 | 78,694 (98%), 905 | 77,578 (96%), 904 | 74,573 (92%), 902 | 68,168 (84%), 888 |
| 82–80°S | 103,561 (100%), 1,159 | 103,561 (100%), 1,166 | 103,561 (100%), 1,191 | 103,561 (100%), 1,207 | 103,561 (100%), 1,253 | 103,561 (100%), 1,350 |

At 50 km, 90–88°S keeps 8% of its area and would get 19 of the sub-band's 300 points; the blocked dev split then removes the rest at D = 50 km (above). At 25 km it keeps 51% (52 points), at 20 km 63% (58).

**Cost.** Horizons: 2.45 h on the 24-core laptop (19:30–21:58 UTC on 2026-11-28, 4.9 s per horizon, the machine otherwise idle). Forcing and solves (4,744 runs, own and flat facet): 805 CPU-seconds, about 70 s on 12 processes.

### Dataset generation

Code: `src/lunar_thermal/build_dataset.py`; tests: `tests/test_build_dataset.py`; measurements: `scripts/dataset_scaling.py`, `scripts/instants_vs_averages.py`, `scripts/dataset_testrun.py`. The builder turns a manifest into training data. It computes no physics itself: every sample is one call to `compute_forcing` and one to `solve_periodic`, and the builder checks and stores what they return. Written with AI assistance (Claude Code).

**Per sample** (one point, one window): the forcing at observer height 0.1 m with the point's A0, from the window start in the manifest, with `compute_forcing`'s defaults: `TERRAIN_LAYERS` (the 10 m south polar map as near field where it holds the point's 5 km cap), 709 hourly instants over one mean synodic month, and the engine's own slope and aspect. Then `solve_periodic` with the point's H on the ground-truth settings (`GROUND_TRUTH_GRID`, `GROUND_TRUTH_SPINUP`): 40 layers per skin depth, growth 20, the bottom at 25 deep skin depths, `max_cycles` 2000, the solver's 0.01 K tolerance. Stored: the flux, the surface temperature, and the temperature at 0.02, 0.05, 0.10, 0.20, 0.50, 1.00 and 1.30 m.

**Column depth.** The column's bottom is set by the skin depth of the deep material (`make_grid`), evaluated at 50 H, where the density has reached its deep value, so it is the same for every H: 1.77 m with 93 nodes at 25 skin depths (the solver default, 10, gives 0.69 m, too shallow for 1.30 m; 20 gives 1.38 m). 25 puts the deepest output about 7 deep skin depths (0.47 m) above the bottom. The check (`column_depth_check`; `python -m lunar_thermal.build_dataset --check-column`) solves each case again with the column doubled (50 skin depths, 3.52 m). The doubled column spins up much more slowly, since its slow mode decays by more than 0.98 per cycle and the solver then doesn't extrapolate, so it runs with up to 40,000 cycles:

| Forcing | H (m) | Cycles, set / doubled | 1.30 m mean T | Largest change at 1.30 m |
|---|---|---|---|---|
| flat equator, A0 0.12 | 0.02 | 682 / 2640 | 256.71 K | 0.0035 K |
| flat equator, A0 0.12 | 0.12 | 780 / 2832 | 254.29 K | 0.0033 K |
| no sunlight | 0.02 | 184 / 1257 | 31.07 K | 0.0027 K |
| no sunlight | 0.12 | 254 / 1357 | 31.87 K | 0.0025 K |

All are within the 0.05 K criterion, and within the spin-up tolerance itself. Below 1.30 m the periodic wave is already damped by about e⁻¹⁹, and the bottom condition (the geothermal flux) holds the same gradient whatever the depth, so the remaining difference is spin-up tolerance, not column depth. With 2000 cycles a doubled column doesn't converge (projected drift 0.06–0.09 K), so doubling the depth for the dataset itself would mean more cycles, not just more nodes.

**Rejections.** A point is rejected whole, with all its windows, if any window gives one of these. Each rejection is a row in the rejection table, with its type, the first window that gave it, the number of windows that did, and the message, and the summary counts them by type and band:

- `horizon_gap`: the horizon has ray samples no terrain covered (`HorizonGapWarning`, or a nonzero `horizon_missing_samples`);
- `out_of_coverage`: the window is outside the SPICE kernels (`OutOfCoverage`);
- `horizon_unavailable`: no terrain covers the point (`HorizonUnavailable`, with the engine's reason);
- `forcing_value_error`: any other `ValueError` from `compute_forcing`, such as no facet within 0.0081° of the north pole;
- `solver_error`: `solve_periodic` raised `RuntimeError` (a Newton step failed). This one was added here; the solver has not raised it on any forcing so far.

An unconverged solve is not a rejection. It is stored with `converged = false`, its residual and its projected drift, and the training loader excludes it; the summary counts unconverged samples by band. The builder also refuses a manifest with any analysis-only row or any split other than train and dev, refuses a manifest without the config JSON that `write_manifest` writes beside it, and re-runs the writer's leakage checks (`check_rows`: each row's distance to every registry site recomputed against its exclusion radius, no 5 m site map) before computing anything.

**Stages.** The horizon stage computes every point's horizon in one process, where the engine's ray-casting kernel uses every core, and writes it to the engine's cache. The series stage then runs the forcing and the solve for each sample in a pool of spawned processes, each on one thread (`NUMBA_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1 before the workers start). The forcing reads the cached horizon. Separating them matters because the two parallelize differently: the horizon kernel is already parallel inside one call, and the series stage is many independent single-threaded jobs. Run together, 24 workers would each try to start 24 kernel threads.

**Storage.** Compressed `.npz` shards outside the repo, by default 250 points (1,000 samples at four windows) per shard. Each shard holds the time axis and depths once, the sample ids, H and the converged flag, and the flux, surface temperature and depth temperatures as float32, with a per-sample metadata table beside it (CSV, columns `SAMPLE_SCHEMA`) and a rejection table. When every shard is done, the tables are joined into `samples.csv` and `rejections.csv` with a `summary.json`. A `dataset_config.json` written once records everything that sets the output: manifest path and SHA-256, the sampler's config, the builder's settings, the regolith parameters other than H, the forcing settings, `ENGINE_SOURCE`, the git commit and whether the tree had uncommitted changes, and package versions. The format is in the module docstring (format version 1); it is the contract the training code reads.

**Resuming and reproducibility.** A shard is finished once its `done.json` exists. That file lists the shard's points and the SHA-256 of its other three files, and is written last, so an interrupted shard has none and is computed again from its start. A finished shard is never recomputed, and rerunning a finished build changes no file. A run in a folder whose config differs in any key but the creation time (a different manifest, settings, commit or package version) is refused. Every file is written under a temporary name and renamed. The forcing and the solver are deterministic and the rows are in manifest order, so the same manifest and settings give identical arrays and tables apart from the timing columns, with any number of processes (tested with 1 and 2).

**Scaling** (`scripts/dataset_scaling.py`, 2026-11-28; Intel Core Ultra 9 275HX, 24 cores: 8 performance and 16 efficiency, WSL2). A v1 manifest of 48 points × 4 windows (seed 20261128, all four bands, nearest site 50.9 km or more). Another session on the machine used about 1 core throughout. The script measured busy cores from `/proc/stat` before and during each run, and waited until under 1.5 were busy before each one.

*Horizon stage* (48 new horizons, 18:31:44–18:35:58 UTC, 22.3 cores busy during; one process):

| Near field | Horizons | Seconds per new horizon, mean (median, range) |
|---|---|---|
| 10 m polar map | 13 | 5.57 (5.37, 5.02–8.91; the 8.91 s is the first, which opens the 5 GB file) |
| 80 m polar map | 11 | 5.33 (5.23, 5.00–5.73) |
| 240 m polar map | 7 | 5.07 (4.68, 4.52–6.98) |
| `LDEM_128` | 17 | 5.15 (5.10, 4.62–5.88) |

*Series stage* (a fixed shuffle of the manifest, 8 samples per process with at least 24; each subset contains the smaller ones; ground-truth settings; no rejections, no unconverged solves):

| Processes | Samples | UTC | Wall (s) | Samples/s | Steady-state samples/s | s per sample (forcing + solve) | Same 24 samples (s) | Solve ms per cycle | Peak memory per worker |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 24 | 18:42:15–18:43:29 | 73.6 | 0.33 | 0.33 | 3.05 (0.047 + 3.01) | 3.05 | 6.4 | 231 MB |
| 4 | 32 | 18:43:34–18:44:07 | 33.4 | 0.96 | 1.02 | 3.92 (0.063 + 3.86) | 3.69 | 7.5 | 230 MB |
| 8 | 64 | 18:44:12–18:44:56 | 43.8 | 1.46 | 1.58 | 5.07 (0.080 + 4.99) | 4.43 | 8.9 | 230 MB |
| 12 | 96 | 18:45:01–18:45:48 | 46.8 | 2.05 | 2.22 | 5.40 (0.086 + 5.31) | 4.87 | 9.9 | 230 MB |
| 24 | 192 | 18:45:53–18:47:00 | 67.6 | 2.84 | 3.03 | 7.93 (0.130 + 7.80) | 7.17 | 14.4 | 228 MB |

"Steady state" is P divided by the mean seconds per sample: the rate a long run approaches, without start-up and the last stragglers. Throughput still rises at 24 processes, but each sample takes 2.4 times as long as alone (same 24 samples), because 16 of the cores are efficiency cores and the workers share caches and memory bandwidth. 24 processes is the best measured. The solve is 98% of a sample, and the forcing (cached horizon) 1.5%.

*Solve time against band and H* (the 192 samples at 24 processes): mean 10.4 s and median 688 cycles in the mid-latitude band, 8.2 s and 592 in 74–80°S, 7.0 s and 608 north of 74°N, 6.4 s and 538 south of 80°S. Cold columns converge in fewer cycles, and samples that are dark all window in as few as 20. Cycles don't depend on H (correlation −0.10), and nor does the column. Seconds per cycle depend mainly on contention.

*Full run* (6,000 points × 4 windows): about 11 device-hours. Horizons: 8.8 device-hours (8.0–11.2 from the per-layer ranges), from the per-layer means and the near-field mix of the seed-0 v1 manifest (1,511 on the 10 m map, 1,580 on 80 m, 649 on 240 m, 2,260 on `LDEM_128`). Series: 2.2 device-hours at 24 processes (5–95% bootstrap over the 192 samples: 2.10–2.29; 2.35 at the end-to-end rate). The horizon stage is four fifths of the cost, not the solver. The spread covers neither the v2 band table nor contention from other jobs.

**Instants against step averages** (`scripts/instants_vs_averages.py`, 2026-11-28). 25 points from one draw at least 50 km from every site (seed 20261129; nearest 50.9 km): 6 at 90–86°S and 14 at 86–80°S (12 lit in their window), all on the 10 m or 80 m near field, and 5 at 5°S–5°N. One window each. Three hourly forcings come from the same horizon: the 709 instants (the builder's default), and the 10-min and 60 s box averages. A box average samples the flux 6 or 60 times per step and takes the trapezoid mean over the step centred on each instant, so it keeps the instant's time stamp and the window's energy. Each was solved at the ground-truth settings with the point's H. As a reference, the 60 s flux was also solved at its own 60 s step and read at the hourly instants. The reference shows what an hourly forcing loses, so each hourly option is compared with it, as well as instants with the 60 s average. Values are the median over points / the largest over points, K:

| Points | Comparison | RMS | 95th pct of \|ΔT\| | max \|ΔT\| | Δ night min | Δ day max |
|---|---|---|---|---|---|---|
| 90–86°S (6) | instants − reference | 0.10 / 0.32 | 0.007 / 0.31 | 2.1 / 6.8 | 0.003 / 0.015 | 0.0003 / 0.009 |
| | 10-min avg − reference | 0.13 / 0.58 | 0.016 / 0.64 | 2.9 / 12.6 | 0.016 / 0.022 | 0.0005 / 0.17 |
| | 60 s avg − reference | 0.13 / 0.57 | 0.015 / 0.61 | 2.9 / 12.4 | 0.014 / 0.022 | 0.0005 / 0.17 |
| | instants − 60 s avg | 0.06 / 0.27 | 0.010 / 0.30 | 1.0 / 5.6 | 0.009 / 0.015 | 0.0003 / 0.18 |
| 86–80°S (14) | instants − reference | 0.08 / 0.16 | 0.004 / 0.019 | 1.8 / 4.0 | 0.001 / 0.003 | 0.0001 / 0.09 |
| | 10-min avg − reference | 0.09 / 0.28 | 0.007 / 0.019 | 1.8 / 6.6 | 0.002 / 0.018 | 0.0003 / 0.12 |
| | 60 s avg − reference | 0.08 / 0.28 | 0.006 / 0.019 | 1.5 / 6.5 | 0.002 / 0.018 | 0.0003 / 0.12 |
| | instants − 60 s avg | 0.06 / 0.15 | 0.005 / 0.013 | 1.2 / 3.0 | 0.001 / 0.017 | 0.0002 / 0.03 |
| 5°S–5°N (5) | instants − reference | 0.29 / 0.54 | 0.006 / 0.009 | 7.3 / 14.1 | 0.001 / 0.003 | 0.0000 / 0.0001 |
| | 10-min avg − reference | 0.25 / 0.39 | 0.010 / 0.012 | 5.9 / 10.3 | 0.026 / 0.029 | 0.0004 / 0.0004 |
| | 60 s avg − reference | 0.21 / 0.39 | 0.009 / 0.012 | 4.8 / 10.2 | 0.006 / 0.028 | 0.0004 / 0.0004 |
| | instants − 60 s avg | 0.07 / 0.36 | 0.006 / 0.008 | 1.7 / 9.3 | 0.005 / 0.025 | 0.0003 / 0.0004 |

Mean flux over the window: instants and the 60 s average differ by at most 0.014 W m⁻² (6×10⁻⁴ relative). Cost of the forcing per sample (cached horizon, one process, 18:50:39–18:51:31 UTC, after waiting for the machine to be quiet): 0.045 s for instants, 0.196 s for 10-min averages (+0.15 s), 1.84 s for 60 s averages (+1.79 s, about 59% of a whole sample alone).

What this shows. Hourly forcing misses up to several kelvin at single samples where the light switches on or off: sunrise, sunset, and shadow edges at the poles. That holds whichever way the hour is formed. At the worst equatorial point the 14 K error is at a sunrise in the window's first hour. Box-averaging the flux doesn't fix it. At polar points it is slightly worse than instants. Under the solver's linear interpolation between samples, an average spreads a sharp sunrise over two steps instead of one. Everywhere else the three agree to hundredths of a kelvin: 95th percentiles are 0.02 K or less outside 90–86°S. Night minimum and day maximum move by at most 0.03 K and 0.18 K. These errors at light transitions are far larger than the ground-truth grid's (about 0.05 K). Reducing them would take a finer step through the transitions, both in the forcing and in the solver, which was not measured here. The builder keeps hourly instants; the choice is for review R1.

**Test run** (`scripts/dataset_testrun.py`, 2026-11-28). A sampler version 2 manifest of 500 points × 2 windows: seed 20261130, the default band table (`BANDS_V2`, the north band to 90°N), exclusion radius 50 km and dev buffer 50 km. The nearest site is 50.2 km away; latitudes run from 88.42°S to 88.74°N, and window starts from 2025-01-17 to 2045-12-30. It was built at the ground-truth settings from commit `0538b19` (clean tree), with the horizon stage in one process and the series stage on 24 processes. Figures: `docs/figures/dataset_testrun_distributions.png`, `dataset_testrun_facet_layer.png`, `dataset_testrun_convergence.png`.

*Counts.* Every point gave both of its samples: no rejection of any type. All 500 horizons are gap-free, no window falls outside the kernels, and no point is within 0.0081° of the north pole. No solve failed to converge, and none reached the 2000-cycle cap.

| Band | Points, train / dev | Samples, train / dev | Rejected points | Unconverged |
|---|---|---|---|---|
| `south_near_pole` (90–86°S) | 21 / 4 | 42 / 8 | 0 | 0 |
| `south_polar` (86–80°S) | 191 / 34 | 382 / 68 | 0 | 0 |
| `south_subpolar` (80–74°S) | 42 / 8 | 84 / 16 | 0 | 0 |
| `mid` (74°S–74°N) | 127 / 23 | 254 / 46 | 0 | 0 |
| `north_polar` (74–90°N) | 42 / 8 | 84 / 16 | 0 | 0 |
| all | 423 / 77 | 846 / 154 | 0 | 0 |

*Convergence.* Spin-up took 24 to 878 cycles (median 590, 95th percentile 760), with 0 to 3 extrapolations and 2 substeps per step throughout. The final-cycle residual is at most 0.0014 K (median 0.0001 K), and the projected drift is at most 0.0100 K, the tolerance. Dark and cold columns converge fastest.

*Distributions by band*, median (5–95%) over samples. The two windows of a point share its slope, aspect, H and A0, so for those the sample is half as large as the count suggests.

| | `south_near_pole` | `south_polar` | `south_subpolar` | `mid` | `north_polar` |
|---|---|---|---|---|---|
| samples | 50 | 450 | 100 | 300 | 100 |
| slope (°) | 8.0 (1.6–21.6) | 8.5 (1.9–25.0) | 6.9 (1.4–26.3) | 5.3 (0.3–19.7) | 6.9 (1.5–17.2) |
| aspect: resultant length | 0.17 | 0.05 | 0.17 | 0.06 | 0.10 |
| H (m) | 0.075 (0.027–0.116) | 0.073 (0.026–0.114) | 0.056 (0.024–0.114) | 0.078 (0.022–0.114) | 0.059 (0.023–0.108) |
| A0 | 0.12 (0.06–0.24) | 0.15 (0.06–0.24) | 0.15 (0.06–0.24) | 0.14 (0.06–0.24) | 0.15 (0.06–0.24) |
| mean flux (W m⁻²) | 0.6 (0–46.9) | 20.4 (0–90.0) | 39.5 (0–134) | 275 (86–365) | 26.0 (0–81.1) |
| sunlit fraction | 0.05 (0–0.41) | 0.31 (0–0.47) | 0.39 (0–0.49) | 0.48 (0.40–0.50) | 0.34 (0–0.48) |
| surface minimum (K) | 38.6 (24.0–67.3) | 61.5 (24.0–76.2) | 69.6 (24.0–82.0) | 88.2 (75.8–97.5) | 64.4 (24.0–78.0) |
| surface maximum (K) | 118 (24.0–270) | 209 (24.0–288) | 230 (24.0–307) | 363 (274–388) | 214 (24.0–269) |
| surface mean (K) | 46.5 (24.0–118) | 104 (24.0–148) | 124 (24.0–165) | 195 (151–212) | 110 (24.0–151) |
| 1.30 m, window mean (K) | 53.9 (31.2–132) | 114 (31.5–169) | 137 (31.5–191) | 236 (170–257) | 121 (31.7–169) |
| spin-up cycles | 253 | 530 | 531 | 708 | 490 |
| samples with no sunlight | 22 | 58 | 7 | 0 | 7 |

Aspects show no preferred direction. The resultant length is 0 for evenly spread aspects and 1 for a single direction. Uniformly random aspects at n points give about 0.89/√n on average: 0.18 at 25 points, 0.06 at 225. None of the five is unusual for uniform aspects: in every band, the chance of a value at least as large is 24% or more. 94 samples (at 57 points, 37 of them dark in both windows) get no direct sunlight in their window. Their surface sits at 24.04 K throughout, the model's floor with geothermal heat alone. The model has no scattered light and no terrain re-radiation, so these values, like every polar night minimum here, are not predictions.

*Slope and flux by facet layer in 90–80°S* (`dataset_testrun_facet_layer.png`). The facet comes from the point's near-field layer, and the 10 m map is used wherever it holds the point's 5 km cap. So the boundary is a band of latitude, not a line. In this run, 10 m facets occur from 88.42°S to 80.86°S, and 80 m facets only north of 82.81°S. Between 82.8°S and 80.9°S both occur.

| Facet layer | Samples | Latitudes | Slope baseline | Slope, median (5–95%) | Mean flux, median (5–95%) |
|---|---|---|---|---|---|
| 10 m polar map | 264 | 88.42–80.86°S | 19.9 m | 8.5° (1.6–25.6) | 14.6 W m⁻² (0–82.2) |
| 80 m polar map | 236 | 82.81–80.00°S | 159 m | 8.4° (1.9–21.3) | 20.4 W m⁻² (0–89.3) |

Where both occur, the medians are close. At 84–82°S, 10 m facets have a median slope of 8.2° and a median flux of 23.6 W m⁻² (138 samples); 80 m facets have 7.3° and 11.1 W m⁻² (34). At 82–80°S the figures are 8.9° and 28.4 W m⁻² (26 samples) against 8.6° and 21.2 W m⁻² (202). The two baselines give the same median slope, but the 10 m map has a wider upper tail (95th percentile 25.6° against 21.3°). Mean flux follows latitude more than layer. This sample shows no step in median slope at the boundary; a difference in the tails is plausible but small samples limit it.

*Temperatures at depth.* Within a window, the temperature range is 104 K at 0.02 m (median; at most 189 K), 59 K at 0.05 m, 25 K at 0.10 m, 4.9 K at 0.20 m and 0.064 K at 0.50 m (at most 0.16 K). At 1.00 m and 1.30 m it is under 0.0014 K and 0.0003 K, a few float32 steps, so those two outputs are constant within a window. The 1.30 m temperature runs from 31.08 K (dark samples, 31.1–31.9 K) to 262.7 K across samples. It is set by the window's mean forcing, since each window is solved as periodic over one month. A real column's 1.30 m temperature also follows the seasons, which a one-month periodic solve doesn't represent.

*Timing* (Intel Core Ultra 9 275HX, 24 cores, WSL2). The script waited before each stage until under 1.5 cores were busy; nothing else ran during either stage, as far as the CPU counters show.

| Stage | UTC | Wall | Busy cores, before / during | Per item |
|---|---|---|---|---|
| horizons (one process) | 23:06:03–23:48:07 | 2,524 s | 0.55 / 23.3 | 5.05 s per new horizon: 10 m 5.39 (132), 80 m 5.39 (126), 240 m 4.54 (58), `LDEM_128` 4.73 (184) |
| series (24 processes) | 23:48:12–23:53:28 | 317 s | 0.04 / 23.7 | 3.16 samples/s (3.21 steady state), 7.47 s per sample (forcing 0.10 + solve 7.37), 13.2 ms per cycle, 232 MB per worker, parallel efficiency 0.98 |

Mean solve time by band: 4.2 s at 90–86°S, 6.1 s at 86–80°S, 7.9 s at 80–74°S, 10.0 s in the mid band and 5.9 s in the north band.

*Updated full-run estimate* (6,000 points × 4 windows): about 10.5 device-hours. Horizons take 8.4 device-hours (5–95% bootstrap 8.38–8.45), from this run's per-layer means and the layer mix of the seed-0 v2 manifest: 1,449 points on the 10 m map, 1,659 on 80 m, 633 on 240 m and 2,259 on `LDEM_128`. The series takes 2.1 device-hours at 24 processes (end to end; 2.08 at steady state, 2.03–2.12). This agrees with the scaling test's 11. The bootstrap spread covers only the sampling of these measurements, not contention from other jobs or another machine.

*Storage.* The two shards are 13.8 MB of arrays plus 0.85 MB of tables: 14.6 KB per sample, of which 13.8 KB is arrays. The full run (24,000 samples) would be about 0.35 GB.

**Limits.**

- Each sample is one mean synodic month treated as periodic, at hourly instants (see "Forcing"); at light transitions the hourly temperatures can be off by several kelvin against a 60 s solve (above).
- Slopes come from the near-field layer, so the facet scale changes within the south polar band: a 20 m baseline on the 10 m map south of about 82–84°S, and 160 m on the 80 m map beyond it. In the test run both occur between 82.8°S and 80.9°S, with the same median slope and a wider upper tail on the 10 m map (above).
- The full-run estimates are for this machine with no other job running: about 11 device-hours from the scaling test (v1 band table), 10.5 from the test run (v2).
- The test run had no rejections, so it says nothing about how often each rejection type will occur in the full run, beyond "rarely".

## Surrogate (FNO v1)

## Physics-informed surrogate (v2, exploratory)

## Baselines and cost comparison

## Evaluation and metrics

## Held-out evaluation

## Limitations
