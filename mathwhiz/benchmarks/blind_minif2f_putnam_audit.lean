import Mathlib.Tactic

open BigOperators Real Nat Topology Rat Set Function Filter

-- tier: minif2f_easy | title: MiniF2F mathd_algebra_107 (Circle Complete Square)
theorem blind_mathd_algebra_107
  (x y : ℝ)
  (h₀ : x ^ 2 + 8 * x + y ^ 2 - 6 * y = 0) :
  (x + 4) ^ 2 + (y - 3) ^ 2 = 5 ^ 2 := by sorry

-- tier: minif2f_easy | title: MiniF2F mathd_algebra_113 (Quadratic Lower Bound)
theorem blind_mathd_algebra_113
  (x : ℝ) :
  x ^ 2 - 14 * x + 3 ≥ 7 ^ 2 - 14 * 7 + 3 := by sorry

-- tier: minif2f_easy | title: MiniF2F mathd_numbertheory_12 (Multiples of 20 Filter)
theorem blind_mathd_numbertheory_12 :
  Finset.card (Finset.filter (λ x => 20 ∣ x) (Finset.Icc 15 85)) = 4 := by sorry

-- tier: minif2f_easy | title: MiniF2F algebra_sqineq_at2malt1 (Quadratic Bound a*(2-a)<=1)
theorem blind_algebra_sqineq_at2malt1
  (a : ℝ) :
  a * (2 - a) ≤ 1 := by sorry

-- tier: minif2f_easy | title: MiniF2F amc12_2000_p6 (Bounded Primes pq-(p+q)!=194)
theorem blind_amc12_2000_p6
  (p q : ℕ)
  (h₀ : Nat.Prime p ∧ Nat.Prime q)
  (h₁ : 4 ≤ p ∧ p ≤ 18)
  (h₂ : 4 ≤ q ∧ q ≤ 18) :
  p * q - (p + q) ≠ 194 := by sorry

-- tier: minif2f_med | title: MiniF2F algebra_2varlineareq (Complex Linear System)
theorem blind_algebra_2varlineareq
  (f z : ℂ)
  (h₀ : f + 3 * z = 11)
  (h₁ : 3 * (f - 1) - 5 * z = -68) :
  f = -10 ∧ z = 7 := by sorry

-- tier: minif2f_med | title: MiniF2F amc12a_2003_p5 (Base-10 Digit Addition)
theorem blind_amc12a_2003_p5
  (A M C : ℕ)
  (h₀ : A ≤ 9 ∧ M ≤ 9 ∧ C ≤ 9)
  (h₁ : Nat.ofDigits 10 [0, 1, C, M, A] + Nat.ofDigits 10 [2, 1, C, M, A] = 123422) :
  A + M + C = 14 := by sorry

-- tier: minif2f_med | title: MiniF2F aime_1984_p7 (McCarthy-91 Style Recurrence)
theorem blind_aime_1984_p7
  (f : ℤ → ℤ)
  (h₀ : ∀ n, 1000 ≤ n → f n = n - 3)
  (h₁ : ∀ n, n < 1000 → f n = f (f (n + 5))) :
  f 84 = 997 := by sorry

-- tier: minif2f_med | title: MiniF2F induction_12dvd4expnp1p20 (Divisibility Induction 12 | 4^(n+1)+20)
theorem blind_induction_12dvd4expnp1p20
  (n : ℕ) :
  12 ∣ 4 ^ (n + 1) + 20 := by sorry

-- tier: minif2f_med | title: MiniF2F numbertheory_4x3m7y3neq2003 (Cubic Diophantine Mod 7 Obstruction)
theorem blind_numbertheory_4x3m7y3neq2003
  (x y : ℤ) :
  4 * x ^ 3 - 7 * y ^ 3 ≠ 2003 := by sorry

-- tier: minif2f_hard | title: MiniF2F algebra_amgm_sumasqdivbgeqsuma (4-Var Cyclic Rational AM-GM)
theorem blind_algebra_amgm_sumasqdivbgeqsuma
  (a b c d : ℝ)
  (h₀ : 0 < a ∧ 0 < b ∧ 0 < c ∧ 0 < d) :
  a ^ 2 / b + b ^ 2 / c + c ^ 2 / d + d ^ 2 / a ≥ a + b + c + d := by sorry

-- tier: minif2f_hard | title: MiniF2F imo_1959_p1 (IMO 1959 P1 gcd(21n+4, 14n+3)=1)
theorem blind_imo_1959_p1
  (n : ℕ)
  (h₀ : 0 < n) :
  Nat.gcd (21 * n + 4) (14 * n + 3) = 1 := by sorry

-- tier: minif2f_hard | title: MiniF2F imo_1964_p2 (IMO 1964 P2 Triangle Cubic Inequality)
theorem blind_imo_1964_p2
  (a b c : ℝ)
  (h₀ : 0 < a ∧ 0 < b ∧ 0 < c)
  (h₁ : c < a + b)
  (h₂ : b < a + c)
  (h₃ : a < b + c) :
  a ^ 2 * (b + c - a) + b ^ 2 * (c + a - b) + c ^ 2 * (a + b - c) ≤ 3 * a * b * c := by sorry

-- tier: minif2f_hard | title: MiniF2F numbertheory_2pownm1prime_nprime (Mersenne Exponent Primality)
theorem blind_numbertheory_2pownm1prime_nprime
  (n : ℕ)
  (h₀ : 0 < n)
  (h₁ : Nat.Prime (2 ^ n - 1)) :
  Nat.Prime n := by sorry

-- tier: putnam | title: Putnam 2001 A1 (Magma Involution (ab)a=b => a(ba)=b)
theorem blind_putnam_2001_a1
  (S : Type*)
  [Mul S]
  (hS : ∀ a b : S, (a * b) * a = b) :
  ∀ a b : S, a * (b * a) = b := by sorry

-- tier: putnam | title: Putnam 1964 B2 (Maximal Intersecting Set Family Half Size)
theorem blind_putnam_1964_b2
  (S : Type*) [Fintype S] [Nonempty S]
  (P : Finset (Set S))
  (hPP : ∀ T ∈ P, ∀ U ∈ P, T ∩ U ≠ ∅)
  (hPS : ¬∃ T : Set S, T ∉ P ∧ (∀ U ∈ P, T ∩ U ≠ ∅)) :
  P.card = 2 ^ (Fintype.card S - 1) := by sorry
