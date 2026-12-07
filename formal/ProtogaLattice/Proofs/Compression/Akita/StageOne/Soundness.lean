import ProtogaLattice.Spec.Compression.Akita.StageOne.Protocol
import ProtogaLattice.Proofs.Compression.Akita.Digits.Rounds
import Mathlib.Data.List.Rotate

/-!
# The digit table and the accepted root Stage 1 transcript

Akita d50f700 `verify_eq_factored_sumcheck_rounds` binds physical address bits in the
order given by `DigitRangeEqualityPoint::from_column_then_ring_challenges`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageOneSoundness

open CompressedArgument Compression.Lib AkitaStageOne
attribute [local instance] Circuit.fact_nonSquare_v1

theorem project (taus : List E) (rs : List Round) (width : rs.length = taus.length) :
    let ts := taus.zipWith (fun tau r => (tau,r.body,r.challenge)) rs
    ts.map Prod.fst = taus ∧ ts.map (fun s => s.2.2) = rs.map Round.challenge := by
  induction taus generalizing rs with
  | nil => simp_all
  | cons tau rest ih =>
    cases rs with
    | nil => simp at width
    | cons r rs =>
      have ⟨left,right⟩ := ih rs (by simpa using width)
      simp [List.zipWith,left,right]

theorem accepted_points (row : ℕ × ℕ) (t : AkitaRingSwitch.Checkpoint) (c : Checkpoint)
    (accepted : read row t = some c) :
    (steps t.tau0 c.rounds).map Prod.fst = equalityPoint t.tau0 ∧
    (steps t.tau0 c.rounds).map (fun s => s.2.2) = c.point :=
  project _ _ ((verified row t c accepted).1.trans (equalityPoint_length _).symm)

theorem classify (row : ℕ × ℕ) (t : AkitaRingSwitch.Checkpoint) (c : Checkpoint)
    (accepted : read row t = some c) (digits : ℕ → E) :
    let table := fun i => AkitaDigitRange.image (digits i)
    let taus := equalityPoint t.tau0
    mle taus (fun i => AkitaDigitRange.leaf (table i)) = 0 ∨
      AkitaFactored.Repair (AkitaDigitRounds.terminal table) (AkitaDigitRounds.honest table taus)
        (steps t.tau0 c.rounds) [] 0 ∨
      c.rangeImage ≠ mle c.point table := by
  let table := fun i => AkitaDigitRange.image (digits i)
  let taus := equalityPoint t.tau0
  obtain ⟨scheduled,challenges⟩ := accepted_points row t c accepted
  obtain ⟨_,_,_,endpoint⟩ := verified row t c accepted
  by_cases zero : mle taus (fun i => AkitaDigitRange.leaf (table i)) = 0
  · exact Or.inl zero
  refine Or.inr ?_
  have model := AkitaDigitRounds.models table taus
  have wrong : 0 ≠ AkitaFactored.truth (AkitaDigitRounds.terminal table) taus [] :=
    by rwa [AkitaDigitRounds.initial,ne_comm]
  have order : (steps t.tau0 c.rounds).map Prod.fst = taus := scheduled
  rcases AkitaFactored.trajectory _ _ (steps t.tau0 c.rounds) [] 0 (order ▸ model) (order ▸ wrong)
    with repaired | mismatch
  · rw [order] at repaired
    exact Or.inl repaired
  · refine Or.inr fun same => mismatch ?_
    rw [List.nil_append,challenges,endpoint,same]
    rfl

def reorder {n : ℕ} (tau : Fin n → E) (i : Fin n) : E :=
  (equalityPoint (List.ofFn tau))[i.val]'(by simpa only [equalityPoint_length,List.length_ofFn] using i.isLt)

theorem reorder_list {n : ℕ} (tau : Fin n → E) :
    List.ofFn (reorder tau) = equalityPoint (List.ofFn tau) := by
  apply List.ext_getElem
  · simp [equalityPoint_length]
  · intro i hi hj
    simp [reorder]

theorem rotation_density {n : ℕ} (P : List E → Prop) [DecidablePred P] :
    density (Finset.univ.filter fun tau : Fin n → E => P (equalityPoint (List.ofFn tau))) =
      density (Finset.univ.filter fun tau : Fin n → E => P (List.ofFn tau)) := by
  have rotated (x : Fin n → E) : equalityPoint (List.ofFn x) = (List.ofFn x).rotate (n-7) := by
    rw [List.rotate_eq_drop_append_take (by simp)]
    simp [equalityPoint]
  have injective : Function.Injective (reorder (n := n)) := by
    intro x y h
    have same := congrArg List.ofFn h
    rw [reorder_list,reorder_list,rotated,rotated,List.rotate_eq_rotate] at same
    exact List.ofFn_injective same
  let e := Equiv.ofBijective (reorder (n := n)) ⟨injective,Finite.surjective_of_injective injective⟩
  apply density_congr e
  intro tau
  simp only [Finset.mem_filter,Finset.mem_univ,true_and]
  change P _ ↔ P (List.ofFn (reorder tau))
  rw [reorder_list]

theorem rotated_initial_loss {n : ℕ} (digits : ℕ → E)
    (invalid : ∃ i < 2^n, ¬ AkitaDigitRange.Balanced (digits i)) :
    density (Finset.univ.filter fun tau : Fin n → E => mle (equalityPoint (List.ofFn tau))
      (fun i => AkitaDigitRange.leaf (AkitaDigitRange.image (digits i))) = 0) ≤ n / (Params.v1Modulus : ℝ)^2 :=
  (rotation_density (fun pt => mle pt (fun i => AkitaDigitRange.leaf (AkitaDigitRange.image (digits i))) = 0)).le.trans
    (AkitaDigitRange.initial_loss digits invalid)

end ProtogaLattice.Exec.IVC.Lane.AkitaStageOneSoundness
