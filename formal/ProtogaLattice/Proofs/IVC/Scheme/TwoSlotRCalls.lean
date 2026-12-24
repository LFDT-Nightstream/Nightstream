import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotR
import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Chain

/-!
# Variant R: the deployed final verifier's calls do not grow with the run

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).

The deployed final verifier of variant R calls the permutation for at most one tail certificate
and one decider a kind. The bound `finalCalls` is a term of the compiled steps' sizes alone: it
names neither the claim nor its number of steps.

* `CompiledStep.run_tailCheckM`, `mem_trace_tailCheckM_tail`, `mem_trace_tailCheckM_last`,
  `queryBound_tailCheckM`: the check of one kind.
* `finalCalls`, `run_finalCheckM`, `mem_trace_finalCheckM`, `finalCheckM_queryBound`,
  `claimCheckM_queryBound`: **the deployed final verifier calls the permutation at most
  `finalCalls` times on every claim.**

The ideal final verifier's calls are `Protocols.IVC.idealCalls`, with
`Protocols.IVC.queryBound_idealCheckM`: `verifyCalls` more for each supplied certificate.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- The check of one kind accepts exactly when the compiled verifier accepts the tail
certificate, if there is one, and the decider accepts the accumulator it reads, if there is
one. -/
theorem run_tailCheckM (O : Block F r c → Block F r c) (tail : Option Z.Entry)
    (last : Option (AccInstance Z.acc.Digest K m κ ν × AccWitness K k ν)) :
    (Z.tailCheckM tail last).run O = true ↔
      (∀ C, tail = some C → (Z.verify C.1 C.2.1 C.2.2).run O = true) ∧
        ∀ a W, last = some (a, W) → (Z.decideM a W).run O = true := by
  unfold tailCheckM
  rcases tail with _ | C <;> rcases last with _ | ⟨a, W⟩ <;>
    simp [OracleComp.run_bind, OracleComp.run_pure']

/-- The calls of the check of one kind hold the calls of the compiled verifier on its tail
certificate. -/
theorem mem_trace_tailCheckM_tail (O : Block F r c → Block F r c) (C : Z.Entry)
    (last : Option (AccInstance Z.acc.Digest K m κ ν × AccWitness K k ν))
    {p : Block F r c × Block F r c} (hp : p ∈ (Z.verify C.1 C.2.1 C.2.2).trace O) :
    p ∈ (Z.tailCheckM (some C) last).trace O := by
  simp only [tailCheckM, OracleComp.trace_bind, List.mem_append]
  exact Or.inl hp

/-- The calls of the check of one kind hold the calls of its decider. -/
theorem mem_trace_tailCheckM_last (O : Block F r c → Block F r c) (tail : Option Z.Entry)
    (a : AccInstance Z.acc.Digest K m κ ν) (W : AccWitness K k ν)
    {p : Block F r c × Block F r c} (hp : p ∈ (Z.decideM a W).trace O) :
    p ∈ (Z.tailCheckM tail (some (a, W))).trace O := by
  simp only [tailCheckM, OracleComp.trace_bind, List.mem_append]
  exact Or.inr (Or.inl hp)

/-- The check of one kind calls the permutation at most `verifyCalls r + decideCalls r`
times. -/
theorem queryBound_tailCheckM (hr : 0 < r) (hw : 0 < Z.acc.width) (hmid : 0 < Z.midSize)
    (tail : Option Z.Entry)
    (last : Option (AccInstance Z.acc.Digest K m κ ν × AccWitness K k ν)) :
    (Z.tailCheckM (r := r) tail last).QueryBound (Z.verifyCalls r + Z.decideCalls r) := by
  unfold tailCheckM
  have htail : (match tail with
      | some C => Z.verify (r := r) C.1 C.2.1 C.2.2
      | none => .pure true).QueryBound (Z.verifyCalls r) := by
    cases tail with
    | none => exact .pure _ _
    | some C => exact Z.verify_queryBound hr hw hmid _ _ _
  have hlast : (match last with
      | some aW => Z.decideM (r := r) aW.1 aW.2
      | none => .pure true).QueryBound (Z.decideCalls r) := by
    cases last with
    | none => exact .pure _ _
    | some aW => exact queryBound_decideM _ _
  exact htail.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun b (_ : True) =>
    (hlast.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun d (_ : True) =>
      OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- **The calls of the deployed final verifier at rate `rt`**: for each kind, one tail
certificate and one decider. It depends on the compiled steps alone. -/
def finalCalls (rt : ℕ) : ℕ :=
  ((R.steps .light).verifyCalls rt + (R.steps .light).decideCalls rt) +
    ((R.steps .refresh).verifyCalls rt + (R.steps .refresh).decideCalls rt)

omit [NeZero q] in
/-- The calls of the deployed final verifier accept exactly when the check of each kind
accepts. -/
theorem run_finalCheckM (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (f : R.Final) :
    (R.finalCheckM f).run O = true ↔
      ∀ kind, ((R.steps kind).tailCheckM (f.tail kind) (f.last kind)).run O = true := by
  simp only [finalCheckM, OracleComp.run_bind, OracleComp.run_pure', Bool.and_eq_true]
  exact ⟨fun h kind => by cases kind <;> [exact h.1; exact h.2], fun h => ⟨h .light, h .refresh⟩⟩

omit [NeZero q] in
/-- The calls of the deployed final verifier hold the calls of the check of each kind. -/
theorem mem_trace_finalCheckM (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (f : R.Final)
    (kind : CircuitKind) {p : Block (ZMod q) rt cp × Block (ZMod q) rt cp}
    (hp : p ∈ ((R.steps kind).tailCheckM (f.tail kind) (f.last kind)).trace O) :
    p ∈ (R.finalCheckM f).trace O := by
  simp only [finalCheckM, OracleComp.trace_bind, List.mem_append]
  cases kind
  exacts [Or.inl hp, Or.inr (Or.inl hp)]

omit [NeZero q] in
/-- **The deployed final verifier calls the permutation at most `finalCalls rt` times**, on
every final proof. -/
theorem finalCheckM_queryBound (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) (f : R.Final) :
    (R.finalCheckM (rt := rt) f).QueryBound (R.finalCalls rt) :=
  ((R.steps .light).queryBound_tailCheckM hr (hw .light) (hmid .light) _ _).bind
    (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun _ (_ : True) =>
      (((R.steps .refresh).queryBound_tailCheckM hr (hw .refresh) (hmid .refresh) _ _).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun _ (_ : True) =>
          OracleComp.QueryBound.pure _ 0).mono (Nat.le_refl _)

variable [Fact (NonSquare q r)] [NeZero N]

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] in
/-- **The certificate checks of the deployed final verifier call the certificates' permutation
at most `finalCalls rt` times**, on every claim, of any number of steps. The fixed sponge's
calls of the same verifier are counted in `Proofs.IVC.Scheme.TwoSlotRVerifierCalls`. -/
theorem claimCheckM_queryBound (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.claimCheckM (rt := rt) claim).QueryBound (R.finalCalls rt) := by
  unfold claimCheckM
  cases claim.proof with
  | none => exact .pure _ _
  | some p => exact R.finalCheckM_queryBound hr hw hmid _

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
