import ProtogaLattice.Proofs.History.Checkpoint.Replay.Selected.Sumcheck

/-! # The first sumcheck root on the original run -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalFirstRoot
open LaneCost Protocols.IVC AdaptiveFoldGame Kind14History CheckpointFullOutput CheckpointOriginalFoldTrace
  CheckpointFirstSumcheck CheckpointRoundOrder CheckpointPermutation CheckpointOriginalInitial
  HistoryFoldCollision RoK RoK.PermQuery CheckpointRoundPrefixMatch
open scoped BigOperators Classical
attribute [local irreducible] Params.v1Modulus readFold FirstRoot address
attribute [local instance] Circuit.fact_nonSquare_v1

inductive Event where
  | changedInputs
  | firstRoot
  | stalled
  deriving DecidableEq

noncomputable def atRound (event : Event) (k : KeyInput) (f : FoldClaim k.lane.types)
    (p : Equiv.Perm Block) (j : Fin 25) (cp : SelectedCheckpoint.Site Block (List Bool))
    (queries allowance total : ℕ) : ℝ × ℝ :=
  let x := address k f p j
  let hit := fun q : Completion cp.before => ∃ g,
    match event with
    | .changedInputs => CheckpointSelectedSumcheck.MatchingRound k f g ((cp.next (q.val x)).run (answer q.val))
        q.val j x allowance total ∧ ¬ RoundPrefix k f g p q.val j
    | .firstRoot => ReturnedRoot k ((cp.next (q.val x)).run (answer q.val)) q.val g j x allowance total ∧
        fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧ f.witness = g.witness
    | .stalled => CheckpointSelectedSumcheck.MatchingRound k f g
        ((cp.next (q.val x)).run (answer q.val)) q.val j x allowance total ∧
        ¬ ((¬ CorrectStart k g q.val ∧ ∃ i > j, FirstRoot k g q.val i) ∨ ReadingMismatch k g q.val)
  let capacity := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
    (dom cp.before).card (queries+allowance) : ℝ)
  (𝔼 q, if hit q then 1 else 0, match event with
    | .changedInputs => capacity
    | .firstRoot | .stalled => CheckpointRoundUniform.rootLoss cp.before.length + capacity)

noncomputable def original (event : Event) (z : Seed) (A : Producer) (h : Hist Block)
    (queries allowance total : ℕ) (p : Completion h) : ℝ × ℝ :=
  let bytes := A.run (answer p.val)
  match readFold z bytes with
  | none => (0,0)
  | some ⟨k,f⟩ =>
    if (CheckpointOriginalVerifier.inspect z bytes allowance total).run p.val = true ∧ (event = .stalled → ¬ CorrectStart k f p.val) then
      if root : ∃ j, FirstRoot k f p.val j then
        let j := Classical.choose root
        match (SelectedCheckpoint.inspect (address k f p.val j) A h).run (answer p.val) with
        | .found cp =>
          if ¬ Unordered h z A allowance p.val ∧ ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn z))} cp.before ∧
              cp.before.length < Params.v1Modulus^16 then atRound event k f p.val j cp queries allowance total
          else (1,1)
        | _ => (1,1)
      else (0,0)
    else (0,0)

theorem rate (event : Event) (z : Seed) (A : Producer) (h : Hist Block) (queries allowance total : ℕ)
    (budget : A.QueryBound queries) :
    let s := original event z A h queries allowance total
    (𝔼 p : Completion h, (s p).1) ≤ 𝔼 p : Completion h, (s p).2 := by
  intro s
  apply Finset.expect_le_expect
  intro p _
  dsimp only [s,original]
  split
  next => rfl
  next k f rd =>
    have seed := readFold_seed rd
    subst z
    split
    next pass =>
      split
      next root =>
        split
        next cp found =>
          split
          next good =>
            cases event with
            | changedInputs =>
              simpa only [atRound] using CheckpointSelectedSumcheck.selected_input_loss
                k f h A queries allowance total budget p (Classical.choose root) rd pass.1 good.1 cp found good.2.1
            | firstRoot =>
              simpa only [atRound] using CheckpointSelectedSumcheck.selected_root_loss
                k f h A queries allowance total budget p (Classical.choose root) rd pass.1 good.1 cp found good.2.1 good.2.2
            | stalled =>
              exact CheckpointSelectedSumcheck.progress_loss k f h A queries allowance total budget p
                (Classical.choose root) (Classical.choose_spec root) (pass.2 rfl) rd pass.1 good.1 cp found good.2.1 good.2.2
          next => rfl
        next => rfl
      next => rfl
    next => rfl

end ProtogaLattice.Exec.IVC.CheckpointOriginalFirstRoot
