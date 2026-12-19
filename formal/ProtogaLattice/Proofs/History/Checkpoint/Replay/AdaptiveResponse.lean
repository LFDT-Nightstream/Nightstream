import ProtogaLattice.Proofs.History.Checkpoint.Replay.FinalResponse

/-! # Replaying the address selected by the original execution -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Finset Fintype ChallengeWords
open RoK.AddressCharge
open RoK (OracleComp)
open scoped Classical BigOperators
attribute [local irreducible] fieldChallenges Params.nega64ChallengeSet

variable {K α : Type} (pick : (K → Word) → Option K) (m : ℕ)

noncomputable def again (J : K → Word) (k : K) (b : Word) : Bool :=
  decide (pick (Function.update J k b) = some k)

noncomputable def replay (J : K → Word) (t : Tape Word m) : Option (K → Word) × ℕ :=
  match pick J with
  | none => (none,0)
  | some k =>
    let result := search (again pick J k) m t
    (result.1.bind fun b =>
      if same (J k) b then none else some (Function.update J k b),result.2)

noncomputable def failure (J : K → Word) (t : Tape Word m) : ℝ :=
  if (pick J).isSome && (replay pick m J t).1.isNone then 1 else 0

theorem preserves (J : K → Word) (t : Tape Word m) (U : K → Word)
    (ok : (replay pick m J t).1 = some U) :
    ∃ k, pick J = some k ∧ pick U = some k ∧ ringValue (J k) ≠ ringValue (U k) ∧
      ∀ j, j ≠ k → U j = J j := by
  cases h : pick J with
  | none => simp [replay,h] at ok
  | some k =>
    have found (n : ℕ) (u : Tape Word n) (b : Word)
        (e : (search (again pick J k) n u).1 = some b) : again pick J k b = true := by
      induction n with
      | zero => simp [search] at e
      | succ n ih =>
        obtain ⟨x,xs⟩ := u
        cases hx : again pick J k x with
        | true =>
          simp only [search,hx,ite_true,Option.some.injEq] at e
          exact e ▸ hx
        | false => exact ih xs (by simpa only [search,hx,Bool.false_eq_true,ite_false] using e)
    cases e : (search (again pick J k) m t).1 with
    | none => simp [replay,h,e] at ok
    | some b =>
      have kept := found m t b e
      simp only [again,decide_eq_true_eq] at kept
      simp only [replay,h,e,Option.bind_some] at ok
      split at ok
      · contradiction
      next diff =>
        cases Option.some.inj ok
        simp only [same,decide_eq_true_eq] at diff
        refine ⟨k,rfl,kept,?_,fun j hj => Function.update_of_ne hj _ _⟩
        rw [Function.update_self]
        exact Ne.symm diff

variable (A : OracleComp K Word α) (final : K → Prop) (L : ℕ)

def Selected : Prop := ∀ J k, pick J = some k → k ∈ visited A J ∧ final k

def Limit : Prop := ∀ J, ((visited A J).filter final).card ≤ L

noncomputable def eligible (J : K → Word) : ℝ := ((visited A J).filter final).card

private theorem average [Fintype K] (selected : Selected pick A final)
    (stat : (Word → Bool) → Word → ℝ) (value : (K → Word) → ℝ)
    (bound : ℝ)
    (mean : ∀ accept, (𝔼 b, stat accept b) ≤ bound)
    (absent : ∀ accept b, accept b = false → stat accept b = 0)
    (off : ∀ J, pick J = none → value J = 0)
    (on : ∀ J k, pick J = some k → value J = stat (again pick J k) (J k)) :
    (𝔼 J, value J) ≤ 𝔼 J, eligible A final J * bound := by
  let price (J : K → Word) (k : K) := if final k then stat (again pick J k) (J k) else 0
  let fee (_ : K → Word) (k : K) := if final k then bound else 0
  have zero (J : K → Word) (k : K) (h : pick J ≠ some k) : price J k = 0 := by
    unfold price
    split
    · exact absent _ _ (by simp [again,h])
    · rfl
  calc
    _ = 𝔼 J, ∑ k ∈ visited A J, price J k := by
      refine expect_congr rfl fun J _ => ?_
      cases h : pick J with
      | none => rw [off J h]; exact (sum_eq_zero fun k _ => zero J k (by simp [h])).symm
      | some k =>
        obtain ⟨mem,yes⟩ := selected J k h
        rw [sum_eq_single_of_mem k mem fun j _ ne => zero J j (by simp [h,Ne.symm ne])]
        simpa only [price,yes,ite_true] using on J k h
    _ ≤ 𝔼 J, ∑ k ∈ visited A J, fee J k := by
      refine sum_bound A price fee fun J k => ?_
      have fixed (b : Word) : again pick (Function.update J k b) k = again pick J k := by
        funext x
        simp only [again,Function.update_idem]
      by_cases hk : final k
      · simp only [price,fee,hk,ite_true,fixed,Function.update_self,Fintype.expect_const]
        exact mean _
      · simp [price,fee,hk]
    _ = _ := by simp only [fee,eligible,← sum_filter,sum_const,nsmul_eq_mul]

variable [Fintype K] (selected : Selected pick A final) (limit : Limit A final L)
include selected

theorem failure_price :
    (𝔼 J, 𝔼 t : Tape Word m, failure pick m J t) ≤ 𝔼 J, eligible A final J * penalty m := by
  refine average pick A final selected (fun a => deficit a m) _ _
    (fun a => deficit_le a m) ?_ ?_ ?_
  · intro a b h
    simp [deficit,h]
  · intro J h
    simp [failure,h]
  · intro J k h
    have ok : again pick J k (J k) = true := by simp [again,h]
    simp only [deficit,ok,ite_true]
    refine expect_congr rfl fun t _ => ?_
    cases e : (search (again pick J k) m t).1 with
    | none => simp [failure,replay,h,e,miss]
    | some b =>
      cases hb : same (J k) b <;> simp [failure,replay,h,e,miss,hb]

theorem replay_price :
    (𝔼 J, 𝔼 t : Tape Word m, ((replay pick m J t).2:ℝ)) ≤ 𝔼 J, eligible A final J := by
  refine le_trans (average pick A final selected (fun a => work a m) _ 1
    (fun a => work_le a m) ?_ ?_ ?_) (by simp only [mul_one,le_refl])
  · intro a b h
    simp [work,h]
  · intro J h
    simp [replay,h]
  · intro J k h
    have ok : again pick J k (J k) = true := by simp [again,h]
    simp only [work,ok,ite_true,replay,h]

include limit

theorem failure_le :
    (𝔼 J, 𝔼 t : Tape Word m, failure pick m J t) ≤ L * penalty m := by
  refine (failure_price pick m A final selected).trans (Finset.expect_le univ_nonempty fun J _ => ?_)
  exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (limit J)) (by unfold penalty; positivity)

theorem work_bound :
    (𝔼 J, 𝔼 t : Tape Word m, ((replay pick m J t).2:ℝ)) ≤ L :=
  (replay_price pick m A final selected).trans
    (Finset.expect_le univ_nonempty fun J _ => Nat.cast_le.mpr (limit J))

omit selected limit [Fintype K] in
theorem final_limit {β : Type} (P : OracleComp K Word β) (V : β → OracleComp K Word α)
    (Q : ℕ) (queries : P.QueryBound Q)
    (one : ∀ J, ((visited (V (P.run J)) J).filter final).card ≤ 1) :
    Limit (P.bind V) final (Q+1) := by
  intro J
  have merge : visited (P.bind V) J = visited P J ∪ visited (V (P.run J)) J := by
    simp [visited,OracleComp.trace_bind]
  rw [merge,filter_union]
  exact (card_union_le _ _).trans
    (Nat.add_le_add ((card_filter_le _ _).trans (RoK.AddressCharge.card_le P J Q queries)) (one J))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.FinalResponse
