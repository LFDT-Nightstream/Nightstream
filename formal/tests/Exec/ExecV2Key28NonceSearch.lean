import ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
import tests.Meta.AxiomAudit

/-!
# Key28 bounded-nonce search properties and conditional completeness accounting

Registers `V2Key28BoundedNonceSearch`, exercises deterministic nonce discovery on the pinned
sampler vectors, and audits every theorem in `BoundedNonceSearch`.
-/

namespace ProtogaLattice.Tests.ExecV2Key28NonceSearch

open Exec Exec.Circuit Exec.Circuit.Key28 Exec.IVC Exec.IVC.Key28 Compression.Game
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus

#guard
  let seeds : List (List (Fin Q)) :=
    [List.replicate 5 0, [-1, 0, 2^63, 1, 42], [1, 2, 3, 4, 5], List.replicate 5 (-1)]
  let found := seeds.map fun s => (nonce (drawBytes s)).val
  found == [0, 1, 0, 0] && seeds.all fun s => pass (drawBytes s) (nonce (drawBytes s))

/-- Search returns the least passing nonce, or 0 if none passes.
For valid runs of at most 64 steps, per-search bounds on deviation from uniform draws bound
rejection by four times the frame count divided by 2^128 plus the total loss. -/
def V2Key28BoundedNonceSearch : Prop :=
  (∀ bs, pass bs (nonce bs) = true ↔ SearchSuccess bs) ∧
  (∀ bs, ¬ SearchSuccess bs → nonce bs = 0) ∧
  (∀ bs k, k < (nonce bs).val → pass bs (Fin.ofNat Q k) = false) ∧
  ∀ {Ω : Type} [Fintype Ω] {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B : Block Q 4) (spans : List Span), V2Key28LaneFits h8 B spans → B.FitsSpans spans →
    ∀ (d : ℕ), d ≤ 64 → ∀ (loss : SearchSite d → ℝ) (δ : ℝ), (∑ s, loss s) ≤ δ →
    let Y := v2Key28LaneIVC h8 seed B spans
    let writer : Writer Y := Circuit.Key28.write (v2Key28LaneBase h8 seed B spans)
    ∀ (initial : Ω → Y.types.State) (history : Ω → List Y.types.Witness),
    ValidHistory Y initial history d →
    (∀ s, chance (fun ω => DrawMiss (siteSeed Y writer initial history d s ω)) ≤
      uniformMiss + loss s) →
    FailureBound Y writer initial history (((4 * (d + 1) : ℕ) : ℝ) / ((2 ^ 128 : ℕ) : ℝ) + δ)

theorem v2Key28BoundedNonceSearch : V2Key28BoundedNonceSearch :=
  ⟨nonce_found_iff, nonce_eq_zero_of_not_found, nonce_minimal, @conditional_completeness_of_uniform_loss⟩

end ProtogaLattice.Tests.ExecV2Key28NonceSearch

#audit_axioms ProtogaLattice.Exec.IVC.Key28.accounting private_in ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
#audit_axioms ProtogaLattice.Exec.IVC.Key28.boundedStackOps_prefix private_in ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
#audit_axioms ProtogaLattice.Exec.IVC.Key28.chance_cover private_in ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
#audit_axioms ProtogaLattice.Exec.IVC.Key28.chooseNoncesWith_prefix
#audit_axioms ProtogaLattice.Exec.IVC.Key28.conditional_completeness_of_uniform_loss
#audit_axioms ProtogaLattice.Exec.IVC.Key28.found_from private_in ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
#audit_axioms ProtogaLattice.Exec.IVC.Key28.framePasses_of_search_success
#audit_axioms ProtogaLattice.Exec.IVC.Key28.no_candidate_iff private_in ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
#audit_axioms ProtogaLattice.Exec.IVC.Key28.nonce_eq_zero_of_not_found
#audit_axioms ProtogaLattice.Exec.IVC.Key28.nonce_found_iff
#audit_axioms ProtogaLattice.Exec.IVC.Key28.nonce_minimal
#audit_axioms ProtogaLattice.Exec.IVC.Key28.noncesFound_of_frame_success
#audit_axioms ProtogaLattice.Exec.IVC.Key28.searchMiss_iff_drawMiss private_in ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
#audit_axioms ProtogaLattice.Exec.IVC.Key28.selection_prefix private_in ProtogaLattice.Proofs.IVC.Scheme.BoundedNonceSearch
#audit_axioms ProtogaLattice.Tests.ExecV2Key28NonceSearch.v2Key28BoundedNonceSearch
