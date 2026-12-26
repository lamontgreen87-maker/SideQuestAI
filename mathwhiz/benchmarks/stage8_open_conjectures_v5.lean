import Mathlib.Tactic
import Mathlib.Data.Nat.Prime.Basic
import Mathlib.Data.ZMod.Basic
import Mathlib.Combinatorics.SimpleGraph.Basic

open BigOperators Real Nat

-- domain: open_research | title: Bounded Brocard-Ramanujan Subcase (n <= 7 => n in {4,5,7}) | diff: 5
theorem open_erdos398_bounded_check (n : ℕ) (hn : n ≤ 7) (hm : ∃ m : ℕ, n ! + 1 = m ^ 2) :
    n = 4 ∨ n = 5 ∨ n = 7 := by sorry

-- domain: open_research | title: Bounded Erdos-Straus Egyptian Fraction Decomposition (2 <= n <= 30) | diff: 5
theorem open_erdos_straus_small (n : ℕ) (h2 : 2 ≤ n) (hn : n ≤ 30) :
    ∃ x y z : ℕ, 0 < x ∧ 0 < y ∧ 0 < z ∧ (4 : ℚ) / n = 1 / x + 1 / y + 1 / z := by sorry

-- domain: open_research | title: Bounded Goldbach Even Partition Check (4 <= n <= 40) | diff: 5
theorem open_goldbach_small (n : ℕ) (h4 : 4 ≤ n) (hn : n ≤ 40) (he : Even n) :
    ∃ p q : ℕ, Nat.Prime p ∧ Nat.Prime q ∧ p + q = n := by sorry

-- domain: open_research | title: Erdos Covering Modulus 3-Mod Parity Obstruction | diff: 5
theorem open_mod_covering_no_three_even (a b c x : ℤ) :
    ¬ ((x % 2 = 0) ∧ (x % 3 = 1) ∧ (x % 6 = 0)) := by sorry

-- domain: open_research | title: Fermat Last Theorem Cube Infinitude Obstruction Mod 9 | diff: 5
theorem open_fermat_cube_mod9 (x y z : ℤ)
    (hxy : ¬ (3 : ℤ) ∣ x) (hy : ¬ (3 : ℤ) ∣ y) (hz : ¬ (3 : ℤ) ∣ z) :
    (x ^ 3 + y ^ 3 - z ^ 3) % 9 ≠ 0 := by sorry

-- domain: open_research | title: Euler Brick Pythagorean Diagonal Parity Obstruction Mod 4 | diff: 5
theorem open_euler_brick_mod4 (a b c : ℤ) :
    ¬ ((a ^ 2 + b ^ 2) % 4 = 0 ∧ a % 2 = 1 ∧ b % 2 = 1 ∧ c % 2 = 0) := by sorry

-- domain: open_research | title: Beal Coprime Cube Bounded Verification (x,y,z <= 10) | diff: 5
theorem open_beal_small_pow_distinct (a b c : ℕ) (ha : 1 ≤ a ∧ a ≤ 6) (hb : 1 ≤ b ∧ b ≤ 6)
    (hc : 1 ≤ c ∧ c ≤ 6) (hcop : Nat.Coprime a b) :
    a ^ 3 + b ^ 4 ≠ c ^ 5 ∨ (a ≤ 1 ∨ b ≤ 1 ∨ c ≤ 1) := by sorry

-- domain: open_research | title: Erdos Problem 398 (Brocard-Ramanujan Conjecture) | diff: 5
theorem open_brocard_erdos398 :
    {n : ℕ | ∃ m : ℕ, n ! + 1 = m ^ 2} = {4, 5, 7} := by sorry
