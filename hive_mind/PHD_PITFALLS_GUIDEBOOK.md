# Common Pitfalls When Solving Hard Physics & Math Problems
### *ScienceBot Mk2 — PhD+ Operational Guidebook (AI-Worthy Edition)*

> **Core Rule:** Never trust the first plausible formula or the first green `exit 0`. Every hard problem hides at least one **scale, assumption, statistical, or numerical trap**. Check the pitfalls below inside `<think>` *before* committing to code, and **Ask WHY** whenever an assertion or sanity bound breaks.

---

## I. Physics & Modeling Pitfalls (Assumption & Regime Traps)

1. **Silently Dropping Dominant Physics (The Vacuum / Frictionless Fallacy)**
   - *Trap:* Using $v = \sqrt{2gh}$ for a falling raindrop, or inviscid Bernoulli for a capillary tube.
   - *PhD+ Check:* Compute the **dimensionless regime number** first (Reynolds $Re$, Mach $M$, Knudsen $Kn$, $v_{\text{vac}}/v_{\text{term}}$). If the neglected term is $\ge 10\%$ of the leading term, your simple formula is **falsified**.
2. **Coordinate-Origin & Reference-Frame Amnesia**
   - *Trap:* Plugging altitude $h$ instead of $R_\oplus + h$ into $GM/r$, or using $v_{\text{circ}} = \sqrt{GM/r}$ at periapsis of an eccentric transfer orbit instead of vis-viva $v^2 = GM(2/r - 1/a)$.
   - *PhD+ Check:* Test the **limiting case** ($h \to 0 \implies r = R_\oplus$; $e \to 0 \implies v = v_{\text{circ}}$).
3. **Mixing Intensive vs. Extensive or Gauge vs. Absolute Quantities**
   - *Trap:* Using Celsius ($^\circ\text{C}$) inside ratios like $\Delta S = m c \ln(T_2/T_1)$ or Stefan-Boltzmann $T^4$, or gauge pressure instead of absolute pressure in $PV = nRT$.
   - *PhD+ Check:* Every ratio, power law, and thermodynamic law requires **absolute Kelvin** and **absolute SI units**.
4. **Linearizing Beyond the Small-Parameter Regime**
   - *Trap:* Applying $\sin\theta \approx \theta$ at $\theta = 45^\circ$, or Newtonian $\frac{1}{2}mv^2$ when $v \sim 0.3c$.
   - *PhD+ Check:* Compute the next Taylor correction ($\theta^2/6$ or $v^2/c^2$). If it exceeds your target tolerance, keep the exact nonlinear/relativistic form.

---

## II. Dimensional & Algebraic Pitfalls

5. **Hidden Unit Scaling & Power-Rule Amplification**
   - *Trap:* Leaving `km/h`, `cm`, `kOhm`, `uF`, or `AU` unconverted, or forgetting that $\rho = M/R^3$ amplifies radius uncertainty by **$3\times$ relative error ($9\times$ variance)**.
   - *PhD+ Check:* Write `[LHS units] == [RHS units]` explicitly in `<think>` and verify $(\sigma_f/f)^2 = \sum (p_i \sigma_{x_i}/x_i)^2$.
6. **Natural Log ($\ln$) vs. Base-10 Log ($\log_{10}$) Swaps**
   - *Trap:* Using `np.log10` in Power-Law MLE $\hat{\alpha} = 1 + n/\sum \ln(x_i/x_{\min})$, Boltzmann factors, or radioactive decay $\lambda = \ln(2)/t_{1/2}$ — inflating exponents by $\ln(10) \approx 2.3026\times$.
7. **Missing Normalization Constants ($1/N$, $2\pi$, $\text{dof} = N - k$)**
   - *Trap:* Omitting $1/N$ in discrete Parseval's theorem, dividing $\chi^2$ by $N$ instead of $N - k$, or forgetting $-1/2$ in Gaussian $D_{\text{KL}}(P\|Q)$.
   - *PhD+ Check:* Verify energy/probability conservation ($\sum p_i = 1$, $\|x\|_2^2 = \frac{1}{N}\|X\|_2^2$) numerically.

---

## III. Statistical & Field-Data Pitfalls

8. **Zero-Breakdown Estimators on Contaminated Field Data**
   - *Trap:* Using `np.mean` / `np.std` when 5% sensor spikes or `-999` / `NaN` sentinels exist.
   - *PhD+ Check:* Mask `np.isfinite(x) & (x > -900)`, report **attrition count**, and compare **Median + $1.4826 \cdot \text{MAD}$** against sample std.
9. **Confounding & Selection Bias (Simpson's / Malmquist Trap)**
   - *Trap:* Claiming $X \to Y$ from raw $r_{XY} = 0.75$ when both depend on hidden variable $Z$ (distance, time, gain).
   - *PhD+ Check:* Compute **partial correlation** $r_{XY|Z} = \frac{r_{XY} - r_{XZ}r_{YZ}}{\sqrt{(1-r_{XZ}^2)(1-r_{YZ}^2)}}$ before claiming a physical coupling.
10. **Autocorrelation & Multiple-Testing p-Hacking**
    - *Trap:* Using $s/\sqrt{N}$ on correlated time series ($\rho_1 > 0$) or flagging raw $p < 0.05$ across $m = 100$ tests.
    - *PhD+ Check:* Deflate $N \to N_{\text{eff}} = N\frac{1-\rho_1}{1+\rho_1}$ and apply **Benjamini-Hochberg FDR** ($p_{(k)} \le \frac{k}{m}q$).
11. **Missing Negative Controls & Split-Half Replication**
    - *Trap:* Running a detector only on positive/raw data and forcing `PASS`.
    - *PhD+ Check:* Run a **scrambled-label / zero-injection control** and a **50/50 split-half check**. Treat honest `H0_NOT_REJECTED` as a valid scientific result.

---

## IV. Numerical & Computational Pitfalls

12. **Stiff ODE / CFL Instability Blowups**
    - *Trap:* Using explicit Euler when $h\lambda > 2$, or FTCS diffusion with $r = D\Delta t/\Delta x^2 > 0.5$.
    - *PhD+ Check:* Verify $|G(h\lambda)| \le 1$ or switch to **Implicit Backward Euler / Crank-Nicolson**.
13. **Floating-Point Underflow & Overflow in Likelihoods / Determinants**
    - *Trap:* Multiplying probabilities $\prod p_i$ or calling `np.linalg.det(A)` in $d \ge 10$ dimensions.
    - *PhD+ Check:* Work strictly in **log-space** (`log_p_new - log_p_old`) and use **Cholesky log-det** ($2\sum_i \ln L_{ii}$).
14. **Silent Aliasing & Spectral Leakage**
    - *Trap:* Calling `np.fft.fft` on unevenly sampled / gapped field timestamps.
    - *PhD+ Check:* Check $\Delta t$ uniformity (`std(dt)/mean(dt)`); if non-uniform, use **Lomb-Scargle**.
15. **Look-Elsewhere Effect (Trials-Factor Blindness)**
    - *Trap:* Scanning $N_{\text{trials}} = 1{,}000$ bins/frequencies and reporting local $p_{\text{local}} = 0.002$ as a discovery.
    - *PhD+ Check:* Compute global significance $p_{\text{global}} = 1 - (1 - p_{\text{local}})^{N_{\text{trials}}}$ before claiming detection.
16. **Catastrophic Floating-Point Cancellation (`1 - cos(x)`)**
    - *Trap:* Computing $1 - \cos(x)$ or $\sqrt{x^2 + \epsilon} - x$ directly for small $x \sim 10^{-8}$, losing all significant digits.
    - *PhD+ Check:* Rewrite as $2\sin^2(x/2)$ or rationalize $\frac{\epsilon}{\sqrt{x^2+\epsilon}+x}$ to preserve full float64 precision.
17. **Non-Symplectic Energy Drift in Long-Term Orbits**
    - *Trap:* Integrating conservative Hamiltonian orbits for thousands of periods with non-symplectic Euler/RK4 and mistaking numerical drift for physical decay.
    - *PhD+ Check:* Use **Symplectic Velocity-Verlet** and assert bounded $|\Delta E / E_0|$.
18. **Symmetric $\pm\sigma$ on Asymmetric / Log-Normal Ratios**
    - *Trap:* Reporting symmetric $\mu \pm \sigma$ on multiplicative/skewed quantities (e.g. $e^X$, concentration ratios), producing unphysical negative lower bounds.
    - *PhD+ Check:* Propagate uncertainties in **log-space** or report bootstrap `[16th, 50th, 84th]` percentiles.

---

## V. The "Stuck → Ask WHY → Workaround" Recovery Protocol
When an `assert`, sanity bound, or test fails:
1. **Stop guessing.** State *exactly* what contradicted your expectation.
2. **Ask WHY:** Which assumption above (regime, reference frame, unit, log-base, confounder, stability limit, or sentinel) was violated?
3. **Work logically around it:** Fix the **root equation or mask** — never relax an `assert` just to force `PASS`.
