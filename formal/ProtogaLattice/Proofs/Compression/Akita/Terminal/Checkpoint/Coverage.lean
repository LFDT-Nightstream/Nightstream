import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Oracle

/-!
# Coverage and capacity loss for the first query of an authenticated terminal input
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCheckpointCoverage

open AkitaTerminalPool AkitaTerminalPoolFields AkitaTerminalPoolOrbit AkitaTerminalPoolUniform AkitaTerminalPoolGrinding
  AkitaTerminalForkTrials AkitaTerminalForkFamily AkitaTerminalObservedGroup AkitaTerminalCheckpointSearch
  AkitaTerminalPoolOracle RoK RoK.PermutationVisits Finset

noncomputable def capLoss (d : ℕ) : ℚ := ((1444+76*d : ℕ) : ℚ) / (2^512-1 : ℕ)

def reused {α U : Type*} : Test State α U
  | .inl x,_,h,p,_ => x ∉ h.map Prod.fst ∧ ¬ Clean h x (profile p x)
  | .inr _,_,_,_,_ => False

theorem capacity_prefix {α U : Type*} [Fintype U] (a : OracleRun α) (h : AkitaTerminalPoolOrbit.History)
    (Q : ℕ) (bounded : a.QueryBound Q) (room : (dom h).card+Q+38 ≤ 2^1088) :
    mass h (visits (reused (U := U)) a h) ≤ Q * capLoss ((dom h).card+Q) * mass h (fun _ (_ : U) => True) := by
  classical
  apply total _ _ (by unfold capLoss; positivity) ((dom h).card+Q) _ a h Q bounded le_rfl
  intro t next hs q _ size
  have zero : (0:ℚ) ≤ capLoss ((dom h).card+Q) * mass hs (fun _ (_ : U) => True) := by
    unfold capLoss mass PermutationCheckpoint.worlds
    positivity
  cases t with
  | inr y =>
    simpa only [reused,mass,PermutationCheckpoint.worlds,and_false,Nat.card_eq_fintype_card,
      Fintype.card_subtype,filter_false,card_empty,Nat.cast_zero,sum_const_zero] using zero
  | inl x =>
    by_cases fresh : x ∉ hs.map Prod.fst
    · have loss := AkitaTerminalPoolOrbit.history_loss hs x fresh (by omega)
      have larger : ((1444+76*(dom hs).card : ℕ) : ℚ)/(2^512-1 : ℕ) ≤ capLoss ((dom h).card+Q) := by
        unfold capLoss
        apply div_le_div_of_nonneg_right _ (by positivity)
        exact_mod_cast (show 1444+76*(dom hs).card ≤ 1444+76*((dom h).card+Q) by omega)
      simp only [reused,mass,PermutationCheckpoint.worlds,fresh,not_false_eq_true,true_and,and_true,mul_sum]
      exact sum_le_sum fun u _ => loss.trans (mul_le_mul_of_nonneg_right larger (Nat.cast_nonneg _))
    · simpa only [reused,fresh,false_and,mass,PermutationCheckpoint.worlds,and_false,Nat.card_eq_fintype_card,
        Fintype.card_subtype,filter_false,card_empty,Nat.cast_zero,sum_const_zero] using zero

def Prior {α : Type*} (a : OracleRun α) (report : α → Report) (h : AkitaTerminalPoolOrbit.History) (p : World) : Prop :=
  ∃ c, (checked a report).run (PermQuery.answer p) = some c ∧
    (c.1 ∈ h.map Prod.fst ∨ SelectedCheckpoint.First c.1 a p = some false)

theorem uncovered_causes {α : Type*} (a : OracleRun α) (report : α → Report) (h : AkitaTerminalPoolOrbit.History)
    (p : World) (old : Agrees p h) (n : ℕ) (tape : Tape n)
    (miss : Uncovered key (checked a report) h p) : Prior a report h p ∨ visits reused (checked a report) h p tape := by
  classical
  let program := checked a report
  cases submitted : program.run (PermQuery.answer p) with
  | none =>
    have ok := miss.1
    change (key (program.run _)).isSome=true at ok
    simp [submitted,key] at ok
  | some c =>
    by_cases prior : c.1 ∈ h.map Prod.fst ∨ SelectedCheckpoint.First c.1 a p = some false
    · exact Or.inl ⟨c,submitted,prior⟩
    have fresh : c.1 ∉ h.map Prod.fst := fun mem => prior (Or.inl mem)
    have coins := (authenticated a report p c).mp submitted
    have first : SelectedCheckpoint.First c.1 program p = some true := by
      rw [show program=checked a report from rfl,checked,SelectedCheckpoint.first_bind,coins.1]
      have appended : SelectedCheckpoint.First c.1 (readClaim (some c)) p = some true := by
        change (if c.1=c.1 then some true else _) = some true
        simp
      rw [appended]
      cases val : SelectedCheckpoint.First c.1 a p with
      | none => rfl
      | some b =>
        cases b with
        | false => exact (prior (Or.inr val)).elim
        | true => rfl
    obtain ⟨s,site⟩ := SelectedCheckpoint.first_found c.1 program h p fresh first
    have located := site
    rw [SelectedCheckpoint.inspect,ite_eq_right fresh] at located
    obtain ⟨before,free,_⟩ := SelectedCheckpoint.located c.1 program h p old fresh s located
    have atSite : AtSite key program h p c.1 s := by
      rw [AtSite,SelectedCheckpoint.replay_result,submitted]
      simp [key,site]
    have pass := good_reads p c.1 c.2 coins.2
    have dirty : ¬ Clean s.before c.1 (profile p c.1) :=
      fun clean => miss.2 ⟨c.1,s,atSite,⟨p,before,clean,pass⟩,rfl⟩
    exact Or.inr (SelectedCheckpoint.found_visit reused c.1 program h p tape s located ⟨free,dirty⟩)

theorem authenticated_loss {α : Type*} (a : OracleRun α) (report : α → Report) (base : Tuple)
    (n k : ℕ) (positive : 0 < k) (h : AkitaTerminalPoolOrbit.History) (Q : ℕ) (bounded : a.QueryBound Q)
    (room : (dom h).card+(Q+38)+38 ≤ 2^1088) :
    mass h (Lost key base n (checked a report) h) ≤ mass h (fun p (_ : Tape n) => Prior a report h p) +
      ((Q+38) * capLoss ((dom h).card+(Q+38)) + (Q+38) * loss n k) * mass h (fun _ (_ : Tape n) => True) := by
  let P := checked a report
  let past := fun p (_ : Tape n) => Prior a report h p
  have checks := budget a report Q bounded
  have decomposition := recovery_loss key base n k positive P h (Q+38) checks
  have counts : mass h (fun p (_ : Tape n) => Uncovered key P h p) ≤ mass h past + mass h (visits reused P h) :=
    (PermutationVisits.mono _ _ _ (fun p old t miss => uncovered_causes a report h p old n t miss)).trans (subadd ..)
  have capped := capacity_prefix (U := Tape n) P h (Q+38) checks room
  apply decomposition.trans
  apply (add_le_add_left (counts.trans (add_le_add_right capped _)) _).trans_eq
  push_cast
  ring

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCheckpointCoverage
