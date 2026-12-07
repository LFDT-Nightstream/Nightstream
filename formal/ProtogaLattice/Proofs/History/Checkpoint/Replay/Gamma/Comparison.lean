import ProtogaLattice.Proofs.History.Checkpoint.Replay.Gamma.Run

/-! # Comparing an ideal gamma entry with its public duplex value -/

namespace ProtogaLattice.Exec.IVC.CheckpointGammaComparison

open AdaptiveFoldGame CheckpointGamma CheckpointSupport CheckpointTableRetry
  HistoryAddressResume OracleSpec OracleComp Finset Fintype
open scoped BigOperators

variable (a : Application) (seed : List UInt8) (k : ↥(keys a seed))

noncomputable def agrees : OracleComp Spec Bool := do
  let bytes ← liftM (Spec.query (k.val,16))
  return decide (sampleE Params.v1Modulus 2 bytes = deployedTable a seed k)

theorem probe (H : Oracle) :
    (runLog (answer H) (agrees a seed k)).length = 1 ∧
    evalWithAnswerFn (answer H) (agrees a seed k) =
      decide (sampleE Params.v1Modulus 2 (H k.val 16) = deployedTable a seed k) := by
  simp [agrees,answer]
  rfl

theorem at_entry (base : Oracle) (t : ↥(keys a seed) → E) :
    evalWithAnswerFn (answer (oracle _ base (entry a seed) t)) (agrees a seed k) =
      decide (t k = deployedTable a seed k) := by
  rw [(probe a seed k _).2]
  simp only [oracle,dite_eq_left k.property,entry]
  rw [List.take_of_length_le (show (encodeFq2 (t k)).length ≤ 16 by rw [length_encodeFq2]),HistoryPathFeed.field_one]

theorem gap :
    let H := (a.lane seed).xof.toFS.oracle
    (runLog (answer H) (agrees a seed k)).length = 1 ∧
    evalWithAnswerFn (answer H) (agrees a seed k) = true ∧
    (𝔼 t, if evalWithAnswerFn (answer (oracle _ H (entry a seed) t)) (agrees a seed k)
      then (1:ℝ) else 0) = 1/(Params.v1Modulus:ℝ)^2 := by
  intro H
  refine ⟨(probe a seed k H).1,?_,?_⟩
  · have eq := at_entry a seed k H (deployedTable a seed)
    rw [show oracle _ H (entry a seed) (deployedTable a seed) = H from deployed a seed] at eq
    simpa using eq
  · simp only [at_entry,decide_eq_true_eq]
    let f (x : E) (_ : ↥(keys a seed) → E) : ℝ := if x = deployedTable a seed k then 1 else 0
    have avg := StateHashTable.fresh_expect k f (fun _ _ _ _ => rfl)
    simpa only [f,Fintype.expect_const,atom] using avg

end ProtogaLattice.Exec.IVC.CheckpointGammaComparison
