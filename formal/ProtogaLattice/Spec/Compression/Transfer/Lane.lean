import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening
import ProtogaLattice.Proofs.IVC.Verifier.FinalKnowledge
import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game

/-!
# False-history experiment for a compressed v1 final proof

DR-028 §7 and DR-018. A byte verifier supplies the statements it accepted. The real event
uses the same step count, initial state and claimed final state as the ideal opening game.
-/

namespace ProtogaLattice.Exec.IVC.Lane

open Circuit AdaptiveFoldGame Protocols.IVC

attribute [local instance] fact_nonSquare_v1

def verifiedFalseHistory {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)
    (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)
    (verify : List Bool → Option (Runs (v1Runs h8 seed B spans))) (c : Fin k) (bs : List Bool) : Prop :=
  ∃ runs, verify bs = some runs ∧ ¬ ∃ ws,
    ws.length = (runs c).steps ∧ ((v1Runs h8 seed B spans) c).scheme.ValidRun (runs c).z0 ws ∧
      ws.foldl ((v1Runs h8 seed B spans) c).scheme.step (runs c).z0 = (runs c).zn

open Compression.Game

/-- For a fixed registered setup, transfer the chance that a budgeted prover submits accepted
compressed bytes with a false history to the ideal game. The supplied verifier returns the very
runs it verified. Instantiation requires agreement with the deployed byte verifier. -/
def CompressedOpeningTransfer {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)
    (seed : Fin 32 → UInt8) (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ) (ε : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
    ∃ st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)),
      chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans verify c
        (A (seedBits (List.ofFn seed)) r)) ≤ prob st (restore S.game queries []) (FalseHistory c) + ε


/-- A hypothetical verifier family accepts some submission at every 32-byte seed.
The transfer samples its seed uniformly before the attacker chooses a submission. -/
def SeededCompressedOpeningTransfer {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)
    (S : (seed : Fin 32 → UInt8) → CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : (seed : Fin 32 → UInt8) → List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (attackCost : MachineProfile) (queries : ℕ) (ε : ℝ) : Prop :=
  (∀ seed, ∃ raw runs, verify seed raw = some runs) ∧
  ∀ (bits : ℕ → ℕ) (A : Run bits), attackCost.Admits bits A →
    ∃ st : (seed : Fin 32 → UInt8) → Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)),
      (∑ seed : Fin 32 → UInt8,
        chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans (verify seed) c
          (A (seedBits (List.ofFn seed)) r))) / (Fintype.card (Fin 32 → UInt8) : ℝ) ≤
      (∑ seed : Fin 32 → UInt8,
        prob (st seed) (restore (S seed).game queries []) (FalseHistory c)) /
          (Fintype.card (Fin 32 → UInt8) : ℝ) + ε

end ProtogaLattice.Exec.IVC.Lane
