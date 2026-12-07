import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Code
import Mathlib.Data.Nat.Choose.Central

/-! # Bit budget for finite-control stage descriptions

DR-018 A4, HyperNova Lemma 18. An explicit upper bound on program descriptions is compared with the number of balanced partitions of the typed coins.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit.Code

theorem token_bound (C A : ℕ) (h : C+1 ≤ A) (two : 2 ≤ A) :
    Fintype.card (Token C) ≤ 7 * (A * (A^(A+1))^A) := by
  have card := (Fintype.card_congr (Token.proxyTypeEquiv C)).symm
  simp [U] at card
  rw [card]
  let M := (A^(A+1))^A
  have base : 1 ≤ A := by omega
  have big : A ≤ A^(A+1) := Nat.le_pow (by omega)
  have power : 1 ≤ A^(A+1) := base.trans big
  have small : (C+1)^(C+1) ≤ M := by
    dsimp [M]
    gcongr
    exact h.trans big
  have load : (C+1)^(C+1) ≤ A*M := small.trans (Nat.le_mul_of_pos_left _ (by omega))
  have push : (C+1) * (C+1)^(C+1) ≤ A*M := Nat.mul_le_mul h small
  have peek : (C+1) * ((C+1)^(C+1+1))^(C+1) ≤ A*M := by
    dsimp [M]
    gcongr
  have test : 2^(C+1) ≤ A*M := by
    apply le_trans _ (Nat.le_mul_of_pos_left M (by omega))
    dsimp [M]
    gcongr
    exact two.trans big
  have one : 1 ≤ A*M := by exact (power.trans (Nat.le_pow (by omega))).trans (Nat.le_mul_of_pos_left _ (by omega))
  change _ ≤ 7*(A*M)
  omega

def descriptionBits (b : ℕ) : ℕ :=
  (3+b+b*(2^b+1)*2^b)*2^b*2^b + b*9

theorem program_bound (C b : ℕ) (width : C+1 ≤ 2^b) (positive : 0 < b) :
    Fintype.card (Program C) ≤ 2^descriptionBits b := by
  let A := 2^b
  have hA : 2 ≤ A := Nat.le_pow positive
  have token := token_bound C A width hA
  have token' : Fintype.card (Token C) ≤ 2^(3+b+b*(A+1)*A) := by
    apply token.trans
    dsimp only [A]
    calc
      _ ≤ 2^3 * (2^b * ((2^b)^(2^b+1))^(2^b)) := Nat.mul_le_mul_right _ (by decide)
      _ = _ := by simp only [← pow_mul,← pow_add]; ring_nf
  have card := Fintype.card_congr (Program.fields (C := C))
  simp [ProgramFields,U] at card
  rw [card,show (C+1)*((C+1)*((C+1)*((C+1)*((C+1)^3*(C+1)^2)))) = (C+1)^9 by ring]
  change _ ≤ 2^((3+b+b*(A+1)*A)*A*A + b*9)
  let bits := 3+b+b*(A+1)*A
  calc
    _ ≤ ((2^bits)^A)^A * (2^b)^9 := by
      have _ : 1 ≤ 2^bits := Nat.one_le_pow _ _ (by decide)
      have _ : 1 ≤ (2^bits)^A := Nat.one_le_pow _ _ (by positivity)
      have _ := (Nat.le_succ C).trans width
      gcongr
    _ = _ := by simp only [← pow_mul,← pow_add]; rfl

theorem central_large (k : ℕ) (hk : 2 ≤ k) :
    2^(2^k) < (2^(k+1)).choose (2^k) := by
  let n := 2^k
  have bound := Nat.four_pow_lt_mul_centralBinom n (by
    exact Nat.pow_le_pow_right (by decide : 0 < 2) hk)
  rw [pow_succ',← Nat.centralBinom_eq_two_mul_choose]
  change 2^n < n.centralBinom
  by_contra! h
  have hn := Nat.mul_le_mul (Nat.lt_two_pow_self : n < 2^n).le h
  have eq : 2^n * 2^n = 4^n := by rw [← mul_pow]; rfl
  rw [eq] at hn
  exact bound.not_ge hn

theorem program_small (C b k : ℕ) (width : C+1 ≤ 2^b) (positive : 0 < b)
    (coins : 2 ≤ k) (bits : descriptionBits b < 2^k) :
    Fintype.card (Program C) < (2^(k+1)).choose (2^k) :=
  (program_bound C b width positive).trans_lt
    ((Nat.pow_lt_pow_right (by decide : 1 < 2) bits).trans (central_large k coins))

theorem program_128 (C : ℕ) (h : C < 2^30) :
    Fintype.card (Program C) < (2^(127+1)).choose (2^127) :=
  program_small C 30 127 h (by decide) (by decide) (by decide)

theorem program_256 (C : ℕ) (h : C < 2^61) :
    Fintype.card (Program C) < (2^(255+1)).choose (2^255) :=
  program_small C 61 255 h (by decide) (by decide) (by decide)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinClosureLimit.Code
