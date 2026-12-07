import ProtogaLattice.Claims.Security.Open.Security

/-! # Compressed reference-verifier histories under admitted opening transfer -/

namespace ProtogaLattice.Claims.CompressedHistory

open Finset Protocols Protocols.IVC Compression.Game Exec Exec.IVC Exec.IVC.Lane Exec.Circuit
attribute [local instance] fact_nonSquare_v1

variable {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

open Classical AdaptiveFoldGame in
/-- A budgeted submission to the reference verifier inherits the compressed-history bound
when transfer produces a strategy whose split stage satisfies the same closure predicate. -/
theorem compressed_history_of_admitted_transfer (seed : Fin 32 → UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (hB : ∀ i, V1LaneFits h8 (B i) (spans i))
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans)) (prem : S.Premises (1 / 2 ^ 120)) (c : Fin k)
    (reference verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    {Admitted : NifsAdversary (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).types → Prop}
    {StageAdmitted : AdmittedTransfer.OpeningStage h8 B spans seed c → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).types) → NifsExtractor A → Prop}
    {ε loss : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
      (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) Admitted Efficient ε)
    (hcl : Closed (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
      (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) Admitted StageAdmitted Efficient)
    (budget : MachineProfile) (Q : ℕ)
    (transfer : OpenSecurity.admitted_compressed_opening_transfer h8 B spans seed S reference verify c budget Q loss StageAdmitted)
    {bits : ℕ → ℕ} {A : Run bits} (within : budget.Admits bits A) :
    ∃ st, ∃ ch : Chain (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
        (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) (AdmittedTransfer.openingStage h8 B spans seed S c Q st) 63,
      ch.Efficient Efficient ∧
        chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans reference c (A (seedBits (List.ofFn seed)) r)) ≤
          63 * ε + Q * (1 / 2 ^ 120) + loss +
            ((univ.filter fun d : ch.last.Tape =>
              (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
                ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
              Fintype.card ch.last.Tape :=
  AdmittedTransfer.compressed_history_of_admitted_transfer h8 seed B spans hB S prem c reference verify hA hcl budget Q transfer within

end ProtogaLattice.Claims.CompressedHistory
