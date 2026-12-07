import ProtogaLattice.Claims.Security.Open.Security

/-! # Adaptive extraction and its evidence -/

namespace ProtogaLattice.Claims.Security

open ProtogaLattice.Protocols.IVC

open ProtogaLattice.Exec.IVC.AdaptiveFoldGame

/-- A uniform evidence reduction and the two computational hardness bounds imply history
recovery for the seed-dependent adversary with total loss depth·ε + δhash + δmsis. -/
theorem adaptive_history (depth : ℕ) (wire : Wire) (attack extract collide solve : MachineProfile)
    (ε δhash δmsis : ℚ)
    (reduce : OpenSecurity.adaptive_evidence_reduction depth wire attack extract collide solve ε)
    (hash : OpenSecurity.state_hash_advantage wire collide δhash)
    (msis : OpenSecurity.msis_advantage wire solve δmsis) :
    OpenSecurity.adaptive_ivc depth wire attack extract (depth * ε + δhash + δmsis) :=
  history_of_reduction depth wire attack extract collide solve ε δhash δmsis reduce hash msis

open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC.Lane

attribute [local instance] fact_nonSquare_v1

/-- Recovering accepted public statements on coupled tapes bounds the byte verifier's
false-history probability for each admitted prover and the same opening-query budget. -/
theorem compressed_transfer {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (budget : MachineProfile) (queries : ℕ) (ε : ℝ)
    (recover : OpeningRecovery h8 seed B spans S verify c budget queries ε) :
    OpenSecurity.compressed_opening_transfer h8 seed B spans S verify c budget queries ε :=
  transfer_of_opening_recovery h8 seed B spans S verify c budget queries ε recover

/-- Each winning rewind in the finite public-coin game yields canonical opening or break
bytes. The cost counts prover calls for the fixed seed, instance and prover strategy. -/
theorem interactive_recovery (seed : List UInt8) (s : Exec.IVC.InteractiveGame.Statement seed)
    (pr : Exec.IVC.InteractiveGame.Strategy) (cap : s.2.folds < 64) :
    Exec.IVC.InteractiveGame.CappedRecovery seed s pr :=
  Exec.IVC.InteractiveGame.capped_recovery seed s pr cap

/-- A finite machine projects the pending fold from a stage admitted with the framed encoding. -/
theorem stage_fold_projection {T : Types} (base : StageWire T) (metadata : Encoding (StageProjection.Header T))
    (p : MachineProfile) (st : Stage T T.RunningWitness)
    (admitted : stageAdmitted p (StageProjection.wire base metadata) st) :
    foldAdmitted (FoldProjectionMachine.profile p) (StageProjection.wire base metadata) st.nifs :=
  StageProjection.nifs_admitted base metadata p st admitted

/-- Every seed and both blocks of random coins have the same law in the history experiment
and its evidence reductions. The residual counts misses yielding neither form of evidence. -/
theorem evidence_tape_loss {a e : ℕ → ℕ} (n depth : ℕ) (wire : Wire) (A : Run a) (E : Run e)
    (hash sis : EvidenceOutput) :
    advantage n (missingHistory wire depth) A E ≤ advantage n (residualMiss wire depth hash sis) A E +
      evidenceChance n (jointOutput A E hash) (collisionWins wire) +
      evidenceChance n (jointOutput A E sis) (solutionWins wire) :=
  shared_tape_bound n depth wire A E hash sis

/-- Reaching a valid terminal extraction on the decoded statement excludes a residual miss.
Reachability ensures both hash inputs use counters in the v1 field range. -/
theorem terminal_evidence (wire : Wire) (depth : ℕ) (seed : List UInt8) (a : Application)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (attack : List Bool)
    (decoded : (wire.statement seed).decode attack = some ⟨a,c⟩)
    (within : c.steps < Params.v1Modulus) (result : Extraction (a.lane seed).types)
    (reached : Reached a seed c (.done result))
    (valid : result.Valid (a.scheme seed) (a.relation seed) c) :
    ¬ residualMiss wire depth reportEvidence reportEvidence seed attack (terminalBytes wire seed a result) :=
  terminal_covers wire depth seed a c attack decoded within result reached valid

theorem evidence_reduction_from_machines (depth : ℕ) (wire : Wire)
    (attack extract collide solve : MachineProfile) (ε : ℚ)
    (machines : ∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A →
      ∃ (e : ℕ → ℕ) (E : Run e), extract.Admits e E ∧
        collide.Admits (jointBits a e) (jointOutput A E reportEvidence) ∧
        solve.Admits (jointBits a e) (jointOutput A E reportEvidence) ∧
        advantage 32 (residualMiss wire depth reportEvidence reportEvidence) A E ≤ depth * ε) :
    OpenSecurity.adaptive_evidence_reduction depth wire attack extract collide solve ε :=
  reduction_of_terminal_machine depth wire attack extract collide solve ε machines

/-- For every attack profile, zero-step verification has a uniform deterministic extractor
with zero loss on the wire that gives the empty history its canonical empty encoding. -/
theorem adaptive_zero (base : Wire) (attack : MachineProfile) :
    OpenSecurity.adaptive_ivc 0 (ZeroDepth.wire base) attack ZeroDepth.profile 0 :=
  ZeroDepth.history base attack

theorem evidence_zero (base : Wire) (attack : MachineProfile) :
    OpenSecurity.adaptive_evidence_reduction 0 (ZeroDepth.wire base) attack
      ZeroDepth.profile ZeroDepth.profile ZeroDepth.profile 0 :=
  ZeroDepth.evidence base attack

end ProtogaLattice.Claims.Security
