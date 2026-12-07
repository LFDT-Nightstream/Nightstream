import ProtogaLattice.Proofs.History.Checkpoint.Replay.FinalRowMatch

/-! # Descent through a terminal checkpoint retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointTerminalDescent
open LaneCost Protocols.IVC CheckpointDeciderLine CheckpointOriginalInitial CheckpointTerminalSigma
  CheckpointPermutation CheckpointRoundOrder AdaptiveFoldGame.HistoryFoldCollision CheckpointFullOutput
  CheckpointOriginalFoldTrace RoK.PermQuery Finset
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus equation sigmaSite readFold CheckpointOriginalVerifier.inspect

inductive Measure where
  | failure
  | remaining

noncomputable def finalStage (mode : Measure) (k : KeyInput) (f g : FoldClaim k.lane.types)
    (h : Hist Block) (q : Completion h) (A : Producer) (queries allowance total : ℕ) : ℝ :=
  let x := CheckpointOriginalChallenge.site k g q.val
  match (RoK.SelectedCheckpoint.inspect x A h).run (answer q.val) with
  | .found cp =>
    if (∀ e ∈ (CheckpointOriginalOwner.beforeCalls k g q.val).trace q.val, e ∈ cp.before) ∧ RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before ∧
        cp.before.length < Params.v1Modulus^16 then
      let matched := fun (r : Completion cp.before) v =>
        CheckpointFinalRowMatch.Matches k g v ((cp.next (r.val x)).run (answer r.val)) x r.val allowance total
      match mode with
      | .failure => 𝔼 r, if ∃ v, matched r v ∧ Report k f.witness v.witness then (0:ℝ) else 1
      | .remaining => (𝔼 r, if ∃ v, matched r v then (0:ℝ) else 1) + (rootLoss cp.before.length +
          (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
            (RoK.dom cp.before).card (queries+allowance) : ℚ))
    else 1
  | _ => 1

private theorem final_bound (k : KeyInput) (f g : FoldClaim k.lane.types) (h : Hist Block)
    (q : Completion h) (A : Producer) (queries allowance total : ℕ) (budget : A.QueryBound queries)
    (read : readFold k.seed (A.run (answer q.val)) = some ⟨k,g⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer q.val)) allowance total).run q.val = true)
    (saved : f.witness = g.witness) (zero : g.fresh.1 = 0) (live : (equation k g q.val).Nonzero) :
    finalStage .failure k f g h q A queries allowance total ≤ finalStage .remaining k f g h q A queries allowance total := by
  unfold finalStage
  dsimp only
  split
  next cp found =>
    split
    next clean =>
      rw [saved]
      exact CheckpointFinalRowMatch.recorded_report k g h A zero queries allowance total budget q read pass cp found clean.1
        clean.2.1 clean.2.2 live
    next => exact le_rfl
  exact le_rfl

noncomputable def retry (mode : Measure) (k : KeyInput) (f : FoldClaim k.lane.types) (A : Producer)
    (cp : RoK.SelectedCheckpoint.Site Block (List Bool)) (x : Block) (queries allowance total : ℕ)
    (q : Completion cp.before) : ℝ :=
  let bytes := (cp.next (q.val x)).run (answer q.val)
  if ret : ∃ g, CheckpointSelectedSigma.Matches k f g bytes x q.val allowance total then
    let g := ret.choose
    if Report k f.witness g.witness then 0
    else if (equation k g q.val).Nonzero then finalStage mode k f g cp.before q A queries allowance total
    else match mode with | .failure => 1 | .remaining => 0
  else match mode with | .failure => 1 | .remaining => 0

set_option maxRecDepth 8192 in
theorem original (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (zero : f.fresh.1 = 0) (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : RoK.SelectedCheckpoint.Site Block (List Bool))
    (found : (RoK.SelectedCheckpoint.inspect (sigmaSite k f p.val) A h).run (answer p.val) = .found cp)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) (side : Bool) (nonzero : candidateRow k f p.val side ≠ 0) :
    let x := sigmaSite k f p.val
    let score := fun mode => retry mode k f A cp x queries allowance total
    (𝔼 q, score .failure q) ≤ (𝔼 q, score .remaining q) +
      (𝔼 q : Completion cp.before, if ∃ g, CheckpointSelectedSigma.Matches k f g ((cp.next (q.val x)).run (answer q.val))
          x q.val allowance total then (0:ℝ) else 1) +
      (CheckpointPairRing.affineLoss cp.before.length + (RoK.permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12)
        (Fintype.card Block) (RoK.dom cp.before).card (queries+allowance) : ℚ)) := by
  intro x score
  have first := CheckpointSelectedSigma.selected_evidence k f h A zero queries allowance total budget p read pass ordered cp found unique room side nonzero
  have anchor := matching_return k f f _ allowance total p.val read pass rfl
  rw [add_assoc]
  apply le_trans _ (add_le_add_right first _)
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro q _
  dsimp only [score,retry]
  split
  next ret =>
    let g := ret.choose
    have m := ret.choose_spec
    have only (v) (mv : CheckpointSelectedSigma.Matches k f v ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total) : v = g := by
      have eq := mv.1.symm.trans m.1
      simpa using eq
    split
    next => split <;> norm_num
    next noReport =>
      split
      next live =>
        have saved := (matching_witness k f g f.witness zero allowance _ _ p.val anchor _ allowance total q.val m.1 m.2.1 m.2.2.2.symm).resolve_right noReport
        have eqFresh := congrArg (fun s => s.fresh) m.2.2.2
        have gz : g.fresh.1 = 0 := (show f.fresh.1 = g.fresh.1 from eqFresh).symm.trans zero
        unfold RoK.SelectedCheckpoint.inspect at found
        split at found
        · contradiction
        next fresh =>
          have same := ((RoK.SelectedCheckpoint.located _ A h p.val p.property fresh cp found).2.2 q.val q.property).1
          have result := final_bound k f g cp.before q A queries allowance total budget (same ▸ m.1) (same ▸ m.2.1) saved gz live
          split <;> linarith
      next dead =>
        rw [ite_eq_right]
        · norm_num
        · rintro ⟨v,mv,bad⟩
          rw [only v mv] at bad
          exact bad.elim noReport dead
  next absent =>
    rw [ite_eq_right]
    · norm_num
    · rintro ⟨v,mv,_⟩
      exact absent ⟨v,mv⟩

end ProtogaLattice.Exec.IVC.CheckpointTerminalDescent
