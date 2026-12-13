import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Combine
import ProtogaLattice.Proofs.History.Checkpoint.Replay.ThirdPath.Retry

/-! # Acceptance-weighted checkpoint retries with a finite timeout

Akita, ePrint 2026/1983, Appendix E.2, checkpoint stage for a fixed key and outside table. -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Protocols.IVC Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Good candidate Hit paths Params.nega64ChallengeSet

theorem timeout (r : ℝ) (lo : 0 ≤ r) (hi : r ≤ 1) (n : ℕ) :
    (1-r) * r^n ≤ 1 / (n+1) := by
  have lower (k : ℕ) : ((k:ℝ)+1)*r^k ≤ calls r (k+1) := by
    induction k with
    | zero => simp [calls]
    | succ k ih =>
      rw [calls,Nat.cast_succ]
      have step := mul_le_mul_of_nonneg_left ih lo
      have small := pow_le_one₀ lo hi (n := k+1)
      rw [pow_succ] at small ⊢
      linarith only [step,small]
  have paid := mul_le_mul_of_nonneg_right (lower n) (sub_nonneg.mpr hi)
  rw [calls_times_success] at paid
  rw [le_div_iff₀ (by positivity)]
  linarith only [paid,pow_nonneg lo (n+1)]

noncomputable local instance (priority := high) (u v : Openings) : Decidable (u = v) := Classical.propDecidable _

variable {seed : List UInt8} {s : Statement seed} {α : Type} (draw : α → Option (Certificate seed s))

def acceptsDraw (i : α) := (draw i).isSome

noncomputable def repeatBad (w : Openings) (i : α) : Bool :=
  (draw i).any fun y => decide (candidate y = w ∧ ¬Good seed s w)

noncomputable def fallback (x : Certificate seed s) (next : Option α) : Option (Opening (2^19)) :=
  match next.bind draw with
  | none => none
  | some y => if candidate x = candidate y then none else some (breakEvidence (collision x y))

noncomputable def run (n : ℕ) (i : α) (t : Tape α n) : Option (Opening (2^19)) × ℕ :=
  match draw i with
  | none => (none,0)
  | some x =>
    if Good seed s (candidate x) then (some (witness (candidate x)),0)
    else
      let found := search (acceptsDraw draw) n t
      (fallback draw x found.1,found.2)

theorem sound (cap : s.2.folds < 64) (n : ℕ) (i : α) (t : Tape α n)
    (e : Opening (2^19)) (ok : (run draw n i t).1 = some e) :
    recovered seed s (openingEncoding.encode e) := by
  cases h : draw i with
  | none => simp [run,h] at ok
  | some x =>
    simp only [run,h] at ok
    split at ok
    next good =>
      cases Option.some.inj ok
      exact recovered_candidate x cap good
    next =>
      dsimp only at ok
      unfold fallback at ok
      split at ok
      · contradiction
      next y _ =>
        split at ok
        · contradiction
        next ne =>
          cases Option.some.inj ok
          exact break_recovered seed s _ (binding x y ne)

theorem selected (n : ℕ) (t : Tape α n) (j : α)
    (found : (search (acceptsDraw draw) n t).1 = some j) : (draw j).isSome := by
  induction n with
  | zero => simp [search] at found
  | succ n ih =>
    obtain ⟨i,rest⟩ := t
    cases h : acceptsDraw draw i with
    | true =>
      simp only [search,h,ite_true,Option.some.injEq] at found
      subst j
      exact h
    | false => exact ih rest (by simpa only [search,h,Bool.false_eq_true,ite_false] using found)

variable [Fintype α] [Nonempty α]

noncomputable def fixedHit (w : Openings) : ℝ :=
  𝔼 i, if ∃ y, draw i = some y ∧ Hit y w then (1:ℝ) else 0

def Allowed : Prop := ∀ i y, draw i = some y → leaf y.pre y.c ∈ paths

omit [Nonempty α] in
theorem repeat_le (allowed : Allowed draw) (w : Openings) :
    badMass (acceptsDraw draw) (repeatBad draw w) ≤ fixedHit draw w := by
  apply expect_le_expect
  intro i _
  cases h : draw i with
  | none => simp [acceptsDraw,h]
  | some y =>
    simp only [acceptsDraw,repeatBad,h,Option.isSome_some,ite_true,miss,Option.any_some,
      decide_eq_true_eq]
    split
    next bad =>
      obtain ⟨rfl,invalid⟩ := bad
      exact le_of_eq (ite_eq_left ⟨y,rfl,detected y (allowed i y h) invalid⟩).symm
    next => split <;> norm_num

theorem probability :
    1-rejects (acceptsDraw draw) = 𝔼 i, if acceptsDraw draw i then (1:ℝ) else 0 := by
  unfold rejects
  have eq : (𝔼 i, ((1:ℝ) - (if acceptsDraw draw i then 0 else 1))) =
      𝔼 i, if acceptsDraw draw i then (1:ℝ) else 0 := by
    refine expect_congr rfl fun i _ => ?_
    split <;> norm_num
  simpa only [expect_sub_distrib,Fintype.expect_const] using eq

theorem paid (n : ℕ) :
    (𝔼 i, 𝔼 t : Tape α n, ((run draw n i t).2 : ℝ)) ≤ 1 := by
  let r := rejects (acceptsDraw draw)
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have bound : (𝔼 i, 𝔼 t : Tape α n, ((run draw n i t).2 : ℝ)) ≤ calls r n * (1-r) := by
    unfold r
    rw [probability,Finset.mul_expect]
    refine expect_le_expect fun i _ => ?_
    cases h : draw i with
    | none => simp [run,h,acceptsDraw]
    | some x =>
      by_cases good : Good seed s (candidate x)
      · simpa [run,h,acceptsDraw,good] using calls_nonneg lo n
      · simpa [run,h,acceptsDraw,good,r] using (cost (acceptsDraw draw) n).le
  rw [calls_times_success] at bound
  exact bound.trans (sub_le_self _ (pow_nonneg lo n))

noncomputable def lost (n : ℕ) (i : α) (t : Tape α n) : ℝ :=
  if acceptsDraw draw i && (run draw n i t).1.isNone then 1 else 0

omit [Nonempty α] [Fintype α] in
theorem lost_le (n : ℕ) (i : α) (t : Tape α n) (x : Certificate seed s) (first : draw i = some x) :
    lost draw n i t ≤ miss (repeatBad draw (candidate x)) (search (acceptsDraw draw) n t).1 := by
  cases found : (search (acceptsDraw draw) n t).1 with
  | none =>
    unfold lost
    split <;> norm_num [miss]
  | some j =>
    obtain ⟨y,hy⟩ := Option.isSome_iff_exists.mp (selected draw n t j found)
    by_cases good : Good seed s (candidate x)
    · simp [lost,run,first,good,miss,repeatBad,hy]
    · by_cases eq : candidate x = candidate y
      · have bad : repeatBad draw (candidate x) j = true := by
          simp [repeatBad,hy,eq.symm,good]
        rw [miss,ite_eq_left bad]
        unfold lost
        split <;> norm_num
      · simp [lost,run,first,good,fallback,found,hy,eq,Ne.symm eq,miss,repeatBad]

theorem weighted (n : ℕ) (ε : ℝ) (nonneg : 0 ≤ ε)
    (allowed : Allowed draw) (localBound : ∀ w, fixedHit draw w ≤ ε) :
    (𝔼 i, 𝔼 t : Tape α n, lost draw n i t) ≤ ε + 1 / (n+1) := by
  let r := rejects (acceptsDraw draw)
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have hi : r ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
  have bound : (𝔼 i, 𝔼 t : Tape α n, lost draw n i t) ≤ (1-r) * (r^n + ε * calls r n) := by
    rw [show 1-r = _ from probability draw,Finset.expect_mul]
    apply expect_le_expect
    intro i _
    cases h : draw i with
    | none => simp [lost,acceptsDraw,h]
    | some x =>
      rw [ite_eq_left (show acceptsDraw draw i = true by simp [acceptsDraw,h]),one_mul]
      apply le_trans (expect_le_expect fun t _ => lost_le draw n i t x h)
      rw [HistoryAdaptiveFork.ChosenFile.Retry.failure]
      exact add_le_add le_rfl (mul_le_mul_of_nonneg_right
        ((repeat_le draw allowed _).trans (localBound _)) (calls_nonneg lo n))
  have paid : calls r n * (1-r) ≤ 1 := (calls_times_success r n).trans_le (sub_le_self _ (pow_nonneg lo n))
  linarith only [bound,timeout r lo hi n,mul_le_mul_of_nonneg_left paid nonneg]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
