import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.Folding.TwoSlot.OpenedCoverage

/-! # The two-slot IVC scheme: what its fold verifier accepts and the schedule it enforces -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.TwoSlot
  ProtogaLattice.Exec.TwoSlot.Coverage

/-- `NIFS.V` of the two-slot scheme accepts with `U'` exactly when the fresh instance has the kind
of the circuit that ran last, the proof has the kind that the schedule selects, the selected
slot's depth is at most the cap, and the selected fold accepts on the selected slot at its
depth. `U'` advances the schedule and replaces that slot. -/
theorem verify_iff {X : Shape} (cap : ℕ)
    (folds : Folds X) (key : X.Key) (U : Running X.Acc)
    (u : Fresh X.Inst) (π : X.LightProof ⊕ X.RefreshProof)
    (U' : Running X.Acc) :
    verify cap folds key U u π = some U' ↔
      u.kind = U.schedule.previous ∧
        proofKind π = U.schedule.kind cap ∧
          U.schedule.activeDepth ≤ cap ∧
            ∃ acc,
              folds.apply key u.kind U.schedule.activeDepth U.active u.inst π = some acc ∧
                U.next cap acc = U' :=
  Protocols.TwoSlot.verify_eq_some_iff cap folds key U u π U'

/-- An accepted refresh fold finds its selected slot at depth exactly `cap`. -/
theorem refresh_at_cap {X : Shape} {cap : ℕ}
    {folds : Folds X} {key : X.Key} {U U' : Running X.Acc}
    {u : Fresh X.Inst} {π : X.RefreshProof}
    (h : verify cap folds key U u (Sum.inr π) = some U') :
    U.schedule.activeDepth = cap :=
  Protocols.TwoSlot.refresh_at_cap h

/-- An accepted light fold finds its selected slot at a depth below `cap`. -/
theorem light_below_cap {X : Shape} {cap : ℕ}
    {folds : Folds X} {key : X.Key} {U U' : Running X.Acc}
    {u : Fresh X.Inst} {π : X.LightProof}
    (h : verify cap folds key U u (Sum.inl π) = some U') :
    U.schedule.activeDepth < cap :=
  Protocols.TwoSlot.light_below_cap h

/-- `OpenSecurity.two_slot_schedule_enforced` holds for the two-slot scheme's verifier on frames,
`schemeVerifier`, at any view of the scheme's data, when every seed's configuration has the cap
`cap`. The verdict of `schemeVerifier` says that some terminal slot witnesses pass the final
check. -/
theorem scheme_schedule_enforced {X : Shape}
    {κ m : ℕ} (key : List UInt8 → Key κ m)
    (S : List UInt8 → Config X) (V : View X κ)
    (limit : ℕ → ℕ) (O : Opens X) (cap : ℕ)
    (fixed : ∀ (seed : List UInt8), (S seed).cap = cap) :
    OpenSecurity.two_slot_schedule_enforced
      (schemeVerifier key S V limit O) cap :=
  Exec.TwoSlot.Coverage.scheme_schedule_enforced key S V limit O cap fixed

/-- The verifier of `LaneTwoSlotIVC` at v1's ring that checks the claim's two terminal slot
witnesses accepts only claims on the deterministic schedule of its cap, however a fold's
challenge and a refresh proof's coins are read. -/
theorem lane_schedule_enforced {κ r M ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    [Fact (NonSquare Params.v1Modulus r)]
    (Y : Exec.IVC.LaneTwoSlotIVC Params.v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (lay : (kind : CircuitKind) → Y.Layout kind)
    (challenge :
      Running Y.shape.Acc →
        Fresh Y.shape.Inst → List UInt8 ⊕ List UInt8 → Word)
    (coins : List UInt8 → Block 10) :
    opened_schedule_enforced
      (laneOpened Y lay challenge coins) Y.cap :=
  Exec.TwoSlot.Coverage.laneOpened_enforced Y lay challenge coins

end ProtogaLattice.Claims.TwoAccumulator
