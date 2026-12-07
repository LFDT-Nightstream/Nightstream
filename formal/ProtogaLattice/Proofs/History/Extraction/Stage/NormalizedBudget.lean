import ProtogaLattice.Proofs.History.Extraction.Stage.Coins.Normalization
import ProtogaLattice.Proofs.History.Extraction.Stage.Reach.Budget
import ProtogaLattice.Proofs.History.Extraction.Stage.Tape.Budget

/-! # A priori profile for the terminal stage of a normalized extraction chain

HyperNova Lemma 18. The input bound covers every allowed sequence of bit-tape widths.
The output bound covers every advance from the registered initial records.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageNormalizedBudget

open Protocols.IVC StageCoinNormalization StageReachBudget

variable (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types)
    (extractCost : MachineProfile)

noncomputable def budget (τ : Type) [Fintype τ] (initial : Finset (Record a seed)) (depth : ℕ) :
    MachineProfile :=
  FiniteStageAdvance.boundedProfile (StageTapeBudget.width wire (extractCost.tape.eval 0) depth τ)
    (StageReachBudget.width a seed wire initial depth)

theorem failure_rate {T : Types} {P τ : Type} {st : Stage T P}
    (v : Reindexed st τ) (S : Scheme T) (R : Relations T) (accepts : Claim T P → Prop) :
    ((v.stage.failuresOf S R accepts).card : ℝ) / Fintype.card v.stage.Tape =
      ((st.failuresOf S R accepts).card : ℝ) / Fintype.card st.Tape := by
  classical
  have count := v.event_count (fun claim pending => accepts claim ∧ ¬ pending.Valid S R claim)
  have equal : (v.stage.failuresOf S R accepts).card = (st.failuresOf S R accepts).card := by
    convert count using 1 <;> congr 1 <;> ext t <;> simp [Stage.failuresOf]
  rw [equal,v.tape_count]

noncomputable def viewAt {T : Types} {S : Scheme T} {R : Relations T} {cap n : ℕ}
    {st : Stage T T.RunningWitness} {ch : Chain S R st n} {τ : Type} {view : Reindexed st τ}
    (norm : Normalized cap ch view) (i : Fin (n+1)) :
    Reindexed (FiniteStageChain.stageAt ch i) (tapeAlong τ (norm.widths.take i.val)) := by
  induction norm with
  | nil st view => simpa only [FiniteStageChain.stageAt, Normalized.widths, List.take_nil, tapeAlong, List.foldl_nil] using view
  | cons E view k small coins tail ih =>
    refine Fin.cases ?_ (fun j => ?_) i
    · exact view
    · exact ih j

theorem view_admitted {st : State a seed} {τ U : Type} [Fintype τ] (v : Reindexed st U)
    {n depth : ℕ} (path : StageTapeBudget.Path (extractCost.tape.eval 0) τ U n) (within : n ≤ depth)
    (initial : Finset (Record a seed))
    (output : ∀ t, (wire.stage.encode (record a seed st t)).length ≤ StageReachBudget.width a seed wire initial depth ∧
      (wire.fold.encode (st.nifs.claim t)).length ≤ StageReachBudget.width a seed wire initial depth) :
    let profile := budget a seed wire extractCost τ initial depth
    stageAdmitted profile wire v.stage ∧ foldAdmitted profile wire v.stage.nifs := by
  let _ : Fintype U := v.stage.fintype
  have input (t : v.stage.Tape) : ((wire.tape v.stage.Tape).encode t).length ≤
      StageTapeBudget.width wire (extractCost.tape.eval 0) depth τ := StageTapeBudget.encoded_le wire path within t
  exact ⟨FiniteStageAdvance.realizes_with_bounds _ _ _ _ _ input (fun t => (output (v.tape t)).1),
    FiniteStageAdvance.realizes_with_bounds _ _ _ _ _ input (fun t => (output (v.tape t)).2)⟩

theorem admitted_at {st : State a seed} {n : ℕ} (ch : Chain (a.scheme seed) (a.relation seed) st n)
    {τ : Type} [Fintype τ] (view : Reindexed st τ) (initial : Finset (Record a seed)) (depth : ℕ)
    (within : n ≤ depth) (supported : ∀ t, record a seed st t ∈ initial)
    (norm : Normalized (extractCost.tape.eval 0) ch view) (i : Fin (n+1)) :
    let v := (viewAt norm i).stage
    let profile := budget a seed wire extractCost τ initial depth
    stageAdmitted profile wire v ∧ foldAdmitted profile wire v.nifs := by
  let ws := norm.widths.take i.val
  have path : StageTapeBudget.Path (extractCost.tape.eval 0) τ (tapeAlong τ ws) (0+ws.length) :=
    (StageTapeBudget.Path.root (τ := τ)).extend ws (fun k hk => norm.widths_le k (List.mem_of_mem_take hk))
  apply view_admitted a seed wire extractCost _ path _ initial (chain_outputs a seed wire ch initial depth within supported i)
  have len := List.length_take_le' i.val norm.widths
  simpa only [Nat.zero_add] using len.trans (norm.widths_length.le.trans within)

theorem admitted {st : State a seed} {n : ℕ} (ch : Chain (a.scheme seed) (a.relation seed) st n)
    {τ : Type} [Fintype τ] (view : Reindexed st τ) (initial : Finset (Record a seed)) (depth : ℕ)
    (within : n ≤ depth) (supported : ∀ t, record a seed st t ∈ initial)
    (norm : Normalized (extractCost.tape.eval 0) ch view) :
    let profile := budget a seed wire extractCost τ initial depth
    stageAdmitted profile wire norm.lastView.stage ∧ foldAdmitted profile wire norm.lastView.stage.nifs := by
  have path : StageTapeBudget.Path (extractCost.tape.eval 0) τ (tapeAlong τ norm.widths) n := by
    simpa only [Nat.zero_add,norm.widths_length,tapeAlong] using
      (StageTapeBudget.Path.root (K := extractCost.tape.eval 0) (τ := τ)).extend norm.widths norm.widths_le
  have output := chain_outputs a seed wire ch initial depth within supported (Fin.last n)
  rw [FiniteStageChain.last_at ch] at output
  exact view_admitted a seed wire extractCost norm.lastView path within initial output

/-- Every efficient chain within the chosen depth has a normalized terminal stage whose
two machines use the preselected profile and whose failure rate agrees for each acceptance predicate. -/
theorem terminal {st : State a seed} {n : ℕ} (ch : Chain (a.scheme seed) (a.relation seed) st n)
    {τ : Type} [Fintype τ] (view : Reindexed st τ) (initial : Finset (Record a seed)) (depth : ℕ)
    (within : n ≤ depth) (supported : ∀ t, record a seed st t ∈ initial)
    (efficient : ch.Efficient (extractorEfficient extractCost wire)) :
    ∃ norm : Normalized (extractCost.tape.eval 0) ch view,
      let profile := budget a seed wire extractCost τ initial depth
      let last := norm.lastView.stage
      stageAdmitted profile wire last ∧ foldAdmitted profile wire last.nifs ∧ ∀ accepts,
        ((last.failuresOf (a.scheme seed) (a.relation seed) accepts).card : ℝ) / Fintype.card last.Tape =
          ((ch.last.failuresOf (a.scheme seed) (a.relation seed) accepts).card : ℝ) / Fintype.card ch.last.Tape := by
  let norm := ofEfficient extractCost wire ch efficient view
  obtain ⟨stage, fold⟩ := admitted a seed wire extractCost ch view initial depth within supported norm
  exact ⟨norm, stage, fold, failure_rate norm.lastView _ _⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageNormalizedBudget
