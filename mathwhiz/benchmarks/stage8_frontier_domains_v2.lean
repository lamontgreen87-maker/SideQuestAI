import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.Convex.Function
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Analysis.Complex.Basic
import Mathlib.Data.Nat.Prime.Basic
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

-- domain: riemann_hypothesis | title: Finite Sum Cauchy-Schwarz Over Arbitary Weights | diff: 5
theorem domain2_finset_cauchy_schwarz {ι : Type*} (s : Finset ι) (f g : ι → ℝ) :
    (∑ i ∈ s, f i * g i) ^ 2 ≤ (∑ i ∈ s, f i ^ 2) * (∑ i ∈ s, g i ^ 2) := by sorry

-- domain: yang_mills | title: Cardinality Finite L2 Variance Lower Bound | diff: 5
theorem domain2_finset_card_cs {ι : Type*} (s : Finset ι) (f : ι → ℝ) :
    (∑ i ∈ s, f i) ^ 2 ≤ (s.card : ℝ) * ∑ i ∈ s, f i ^ 2 := by sorry

-- domain: riemann_hypothesis | title: Discrete Fourier Triangle Sum Bound | diff: 4
theorem domain2_finset_abs_triangle {ι : Type*} (s : Finset ι) (f : ι → ℝ) :
    |∑ i ∈ s, f i| ≤ ∑ i ∈ s, |f i| := by sorry

-- domain: number_theory | title: Gauss Arithmetic Series Induction Identity | diff: 4
theorem domain2_gauss_series_sum (n : ℕ) :
    2 * ∑ i ∈ Finset.range (n + 1), i = n * (n + 1) := by sorry

-- domain: navier_stokes | title: Midpoint Jensen Convexity Inequality | diff: 5
theorem domain2_convex_midpoint_jensen {f : ℝ → ℝ} (hf : ConvexOn ℝ Set.univ f) (x y : ℝ) :
    f ((1 / 2 : ℝ) * x + (1 / 2 : ℝ) * y) ≤ (1 / 2 : ℝ) * f x + (1 / 2 : ℝ) * f y := by sorry

-- domain: navier_stokes | title: Definite Integral Non-Negativity Conservation | diff: 4
theorem domain2_integral_nonneg (a b : ℝ) (hab : a ≤ b) (f : ℝ → ℝ) (hf : ∀ x, 0 ≤ f x) :
    0 ≤ ∫ x in a..b, f x := by sorry

-- domain: riemann_hypothesis | title: Logarithmic Reciprocal Lower Envelope | diff: 4
theorem domain2_log_lower_envelope (x : ℝ) (hx : 0 < x) :
    1 - 1 / x ≤ Real.log x := by sorry

-- domain: navier_stokes | title: Analytic Sine Linear Domination Bound | diff: 4
theorem domain2_sin_le_linear (x : ℝ) (hx : 0 ≤ x) :
    Real.sin x ≤ x := by sorry

-- domain: riemann_hypothesis | title: Complex Dirichlet Term Triangle Bound | diff: 4
theorem domain2_complex_triangle (z w : ℂ) :
    ‖z + w‖ ≤ ‖z‖ + ‖w‖ := by sorry

-- domain: riemann_hypothesis | title: Complex Fourier Parallelogram Energy Identity | diff: 5
theorem domain2_complex_parallelogram (z w : ℂ) :
    ‖z + w‖ ^ 2 + ‖z - w‖ ^ 2 = 2 * ‖z‖ ^ 2 + 2 * ‖w‖ ^ 2 := by sorry

-- domain: bsd | title: Euclid Prime Divisibility of Squares | diff: 4
theorem domain2_prime_dvd_sq {p a : ℕ} (hp : Nat.Prime p) (h : p ∣ a ^ 2) :
    p ∣ a := by sorry

-- domain: bsd | title: Prime Non-Divisor Coprimality Condition | diff: 4
theorem domain2_prime_coprime {p n : ℕ} (hp : Nat.Prime p) (hnd : ¬ p ∣ n) :
    Nat.Coprime p n := by sorry

-- domain: yang_mills | title: Gram Matrix Trace Quadratic Non-Negativity | diff: 5
theorem domain2_matrix_gram_trace {n : Type*} [Fintype n] [DecidableEq n] (A : Matrix n n ℝ) :
    0 ≤ Matrix.trace (Matrix.transpose A * A) := by sorry
