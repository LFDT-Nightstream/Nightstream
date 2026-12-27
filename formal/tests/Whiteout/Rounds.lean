import ProtogaLattice.Proofs.Compression.Lib.FactoredRound

/-! # Degrees, sums and evaluations of the application rounds -/

namespace Whiteout
open Polynomial ProtogaLattice.Compression.Lib
noncomputable section

abbrev Tail (K : Type) := Fin 7 → K
abbrev Pair (K : Type) := Fin 2 → K

variable {K : Type} [Field K]

def freshPoly (a c : K) (t : Tail K) : K[X] :=
  factoredRound a (c - a * (coeffPoly t).eval 1) (coeffPoly t)

def freshRow (a c : K) (t : Tail K) (r : K) : K :=
  (c + ∑ i : Fin 7, t i * (r ^ (i.val + 1) - a)) * ((1 - a) + (a + a - 1) * r)

theorem fresh_deg (a c : K) (t : Tail K) : (freshPoly a c t).natDegree ≤ 8 :=
  factoredRound_degree a _ t

theorem fresh_sum (a c : K) (t : Tail K) :
    (freshPoly a c t).eval 0 + (freshPoly a c t).eval 1 = c := by
  rw [freshPoly, factoredRound_sum, sub_add_cancel]

theorem fresh_eval (a c : K) (t : Tail K) (r : K) :
    freshRow a c t r = (freshPoly a c t).eval r := by
  simp only [freshRow, freshPoly, factoredRound, eval_mul, eval_add, eval_C, eval_X,
    coeffPoly_eval, pow_succ, mul_sub, ← mul_assoc, Finset.sum_sub_distrib,
    ← Finset.sum_mul, one_pow, mul_one]
  ring

def mainPoly (c : K) (t : Pair K) : K[X] :=
  C (t 0) + C (c - (t 0 + t 0) - t 1) * X + C (t 1) * X ^ 2

def mainRow (c : K) (t : Pair K) (r : K) : K :=
  c * r + t 0 * (1 - r - r) + t 1 * (r * r - r)

theorem main_deg (c : K) (t : Pair K) : (mainPoly c t).natDegree ≤ 2 := by
  apply (natDegree_add_le ..).trans
  apply max_le
  · apply (natDegree_add_le ..).trans
    exact max_le (by simp) ((natDegree_C_mul_le ..).trans (by simp))
  · exact (natDegree_C_mul_le ..).trans (by simp)

theorem main_sum (c : K) (t : Pair K) :
    (mainPoly c t).eval 0 + (mainPoly c t).eval 1 = c := by
  simp [mainPoly]
  ring

theorem main_eval (c : K) (t : Pair K) (r : K) :
    mainRow c t r = (mainPoly c t).eval r := by
  simp [mainPoly, mainRow]
  ring

structure Round (K : Type) [Field K] where
  message : K → K[X]
  update : K → K
  challenge : K

def Round.Valid (d : ℕ) (m : Round K) : Prop :=
  ∀ c, (m.message c).natDegree ≤ d ∧
    (m.message c).eval 0 + (m.message c).eval 1 = c ∧
    m.update c = (m.message c).eval m.challenge

def fresh (a r : K) (t : Tail K) : Round K :=
  ⟨fun c => freshPoly a c t, fun c => freshRow a c t r, r⟩

def main (r : K) (t : Pair K) : Round K :=
  ⟨fun c => mainPoly c t, fun c => mainRow c t r, r⟩

theorem fresh_valid (a r : K) (t : Tail K) : (fresh a r t).Valid 8 :=
  fun c => ⟨fresh_deg a c t, fresh_sum a c t, fresh_eval a c t r⟩

theorem main_valid (r : K) (t : Pair K) : (main r t).Valid 2 :=
  fun c => ⟨main_deg c t, main_sum c t, main_eval c t r⟩

def runRows (ms : List (Round K)) (c : K) := ms.foldl (fun acc m => m.update acc) c

def replay (d : ℕ) : List (Round K) → K → K → Prop
  | [], c, y => c = y
  | m :: ms, c, y =>
    ∃ coeff : Fin (d+1) → K, coeffPoly coeff = m.message c ∧
      (coeffPoly coeff).eval 0 + (coeffPoly coeff).eval 1 = c ∧
      replay d ms ((coeffPoly coeff).eval m.challenge) y

theorem replay_iff {d : ℕ} {ms : List (Round K)} (valid : ∀ m ∈ ms, m.Valid d) (c y : K) :
    replay d ms c y ↔ runRows ms c = y := by
  induction ms generalizing c with
  | nil => exact Iff.rfl
  | cons m ms ih =>
    obtain ⟨deg, check, update⟩ := valid m (List.mem_cons_self ..) c
    have rest := ih (fun m hm => valid m (List.mem_cons_of_mem _ hm))
    change replay d (m :: ms) c y ↔ runRows ms (m.update c) = y
    rw [replay, update, ← rest]
    constructor
    · rintro ⟨_, same, _, accepted⟩
      rwa [same] at accepted
    · intro h
      refine ⟨_, coeffPoly_coeff _ deg, ?_⟩
      rw [coeffPoly_coeff _ deg]
      exact ⟨check, h⟩

end
end Whiteout
