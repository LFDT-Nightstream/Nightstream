import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Reached.Binding

/-! # Capped history extraction charged to checked binding reports at every reached fold -/

namespace ProtogaLattice.Exec.IVC.CheckpointHistoryBinding
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork
  CheckpointReachedPair CheckpointHistoryReplay CheckpointCappedHistory HistoryChainSoundness
  InitialHistoryRecord AdaptiveChildStage LaneCost Protocols.IVC Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (setup : KeyInput) (schedule : ℕ → Limits) (cutoff : ℕ → ℕ) (ringRetries : Limits → ℕ)
local notation "seed" => List.ofFn setup.seed

noncomputable abbrev total :=
  totalWith setup schedule cutoff (fun c stage S L => CheckpointReachedBinding.charge setup c stage L (ringRetries c) S)

theorem cumulative (d : ℕ) (stage : Stage setup) (S : ℕ) (budget : MixedBound stage S) :
    (𝔼 p : World, 𝔼 tape : Tapes schedule d, if occurs setup schedule cutoff (CheckpointCappedHistory.missed setup)
      d stage tape p then (1:ℝ) else 0) ≤ total setup schedule cutoff ringRetries d stage S :=
  cumulative_with setup schedule cutoff _ (fun c stage S L => CheckpointReachedBinding.reached setup c stage L (ringRetries c) S)
    d stage S budget

def ValidTerminal (A : CheckpointClearHistory.Producer setup) (bits : Tapes schedule 64) (p : World) : Prop :=
  let claim := CheckpointClearHistory.original setup A p
  let final := stateAt setup (finish setup schedule cutoff 64 (CheckpointClearHistory.start setup A) bits) p
  ∃ result, final.2.2 = .done result ∧ Reached setup.app seed claim (.done result) ∧
    result.Valid setup.lane.scheme (setup.app.relation seed) claim

theorem accepted_failure (A : CheckpointClearHistory.Producer setup) (S : ℕ) (budget : MixedBound A S) :
    let stage := CheckpointClearHistory.start setup A
    (𝔼 p : World, 𝔼 bits : Tapes schedule 64, if clearAccepts setup.app seed (CheckpointClearHistory.original setup A p) ∧
        ¬ValidTerminal setup schedule cutoff A bits p then (1:ℝ) else 0) ≤
      (𝔼 p : World, 𝔼 bits, if occurs setup schedule cutoff (CheckpointCappedHistory.rejected setup) 64 stage bits p then (1:ℝ) else 0) +
      total setup schedule cutoff ringRetries 64 stage S := by
  intro stage
  have each (p : World) (bits : Tapes schedule 64) :
      (if clearAccepts setup.app seed (CheckpointClearHistory.original setup A p) ∧ ¬ValidTerminal setup schedule cutoff A bits p
        then (1:ℝ) else 0) ≤
        (if occurs setup schedule cutoff (CheckpointCappedHistory.rejected setup) 64 stage bits p then 1 else 0) +
        (if occurs setup schedule cutoff (CheckpointCappedHistory.missed setup) 64 stage bits p then 1 else 0) := by
    split
    next yes =>
      obtain ⟨accept,bad⟩ := yes
      split
      next => split <;> norm_num
      next checked =>
        split
        next => norm_num
        next opened =>
          exfalso
          apply bad
          have inv := HistoryChainSoundness.initial ⟨setup,CheckpointClearHistory.original setup A p⟩
            (ClearVerifierDepth.accepted_steps setup.app seed _ accept) accept
          rw [←CheckpointClearHistory.start_value] at inv
          obtain ⟨res,done,reach,valid⟩ := terminal_at setup schedule cutoff 64 stage bits p inv checked opened
          have same := CheckpointCappedHistory.same_claim setup schedule cutoff 64 stage bits p
          have start := congrArg Prod.fst (eq_of_heq (Sigma.mk.inj (CheckpointClearHistory.start_value setup A p)).2)
          have claim : (stateAt setup (finish setup schedule cutoff 64 stage bits) p).2.1 = CheckpointClearHistory.original setup A p :=
            same.trans start
          exact ⟨res,done,claim ▸ reach,claim ▸ valid⟩
    next => split <;> split <;> norm_num
  have bound := expect_le_expect (s := univ) (fun p _ => expect_le_expect (s := univ) (fun b _ => each p b))
  simp_rw [expect_add_distrib] at bound
  exact bound.trans (add_le_add_right (cumulative setup schedule cutoff ringRetries 64 stage S (CheckpointClearHistory.start_budget setup A S budget)) _)

end ProtogaLattice.Exec.IVC.CheckpointHistoryBinding
