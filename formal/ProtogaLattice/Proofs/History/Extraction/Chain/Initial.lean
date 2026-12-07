import ProtogaLattice.Proofs.History.Extraction.Chain.InitialRecord
import ProtogaLattice.Proofs.History.Extraction.Chain.CompactRecursiveChain

/-! # Reverse fold chains starting from the clear claim on the adversary tape -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.InitialHistoryChain

open Protocols.IVC PhysicalRecursiveStage PhysicalBitProgram InitialHistoryRecord
open CompactRecursiveChain AdaptiveChildStage

noncomputable def initialState {τ : Type} [Fintype τ] [Nonempty τ]
    (enc : Encoding τ) (claim : τ → Input) : TapeState :=
  ⟨τ, inferInstance, inferInstance, enc, record ∘ claim⟩

/-- A producer of canonical setup and clear claim bytes suffices to initialize the chain.
The profile charges the initial fold check once and every admitted opening machine in order. -/
theorem from_clear_claim : ∃ (rootControl stepControl : ℕ) (rootTime stepTime : Polynomial ℕ),
    ∀ {τ : Type} [Fintype τ] [Nonempty τ] (enc : Encoding τ) (claim : τ → Input)
      (p : MachineProfile) (w : Polynomial ℕ)
      (_ : ∀ t, (source (claim t)).length ≤ w.eval (enc.encode t).length)
      (_ : TapeMachine p enc raw (source ∘ claim)) {n : ℕ}
      (ch : Chain (initialState enc claim) n),
      let base := AdaptiveUpdateStage.boundedProfile p w rootControl rootTime
      let width := (Polynomial.X + 1 + rootTime * Polynomial.C rootControl).comp w
      Nonempty (TapeMachine (ch.finalProfile base width stepControl stepTime)
        ch.finalState.enc raw (bits ∘ ch.finalState.record)) := by
  obtain ⟨root, rt, alphabet, start⟩ := InitialHistoryRecord.computes
  obtain ⟨sc, st, chain⟩ := compact_chain
  refine ⟨controlSize root.tm, sc, rt, st, ?_⟩
  intro τ inst inhabited enc claim p w sized producer n ch
  obtain ⟨machine⟩ := AdaptiveUpdateStage.compose_bounded alphabet start w sized producer
  apply (chain _ _ ch ?_ machine).1
  intro t
  rw [Polynomial.eval_comp]
  exact (PhysicalPolynomial.length_le (start (claim t))).trans
    (BytePipeline.monotone_eval (PhysicalPolynomial.size root rt) (sized t))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.InitialHistoryChain
