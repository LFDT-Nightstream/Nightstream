import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotR
import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Chain

/-!
# Variant R: the final verifiers' calls do not grow with the run

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).

The deployed final verifier of variant R calls the permutation for at most one tail certificate
and one decider a kind. The bound `finalCalls` is a term of the compiled steps' sizes alone: it
names neither the claim nor its number of steps.

* `CompiledStep.run_tailCheckM`, `mem_trace_tailCheckM_tail`, `mem_trace_tailCheckM_last`,
  `queryBound_tailCheckM`: the check of one kind.
* `finalCalls`, `run_finalCheckM`, `mem_trace_finalCheckM`, `finalCheckM_queryBound`,
  `claimCheckM_queryBound`: **the deployed final verifier calls the permutation at most
  `finalCalls` times on every claim.**
* `idealCalls`, `run_idealCheckM`, `idealCheckM_queryBound`, `idealClaimCheckM_queryBound`: the
  ideal final verifier's calls, `verifyCalls` an exported certificate more.
* `withExports_proof`, `idealAccepts_withExports_iff`, `rAccepts_of_idealAccepts`: **a deployed
  claim with exported certificates is accepted by the ideal final verifier exactly when the
  deployed final verifier accepts the claim and the exports are few, accepted and open the
  export digests.**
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

/-- The calls of the ideal final verifier at rate `rt` with at most `bound` exported
certificates a kind: each kind's `verifyCalls` an exported certificate, and the deployed final
verifier's. -/
def idealCalls (rt bound : ℕ) : ℕ :=
  bound * (R.steps .light).verifyCalls rt + bound * (R.steps .refresh).verifyCalls rt +
    R.finalCalls rt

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

omit [NeZero q] in
/-- The calls of the ideal final verifier accept exactly when each kind has at most `bound`
exported certificates, the compiled verifier of its kind accepts each, and the deployed final
verifier's calls accept. -/
theorem run_idealCheckM (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (bound : ℕ)
    (f : R.IdealFinal) :
    (R.idealCheckM bound f).run O = true ↔
      (∀ kind, (f.exports kind).length ≤ bound) ∧
        (∀ kind, ∀ C ∈ f.exports kind, ((R.steps kind).verify C.1 C.2.1 C.2.2).run O = true) ∧
        (R.finalCheckM f.toFinal).run O = true := by
  by_cases hL : (f.exports .light).length ≤ bound ∧ (f.exports .refresh).length ≤ bound
  · simp only [idealCheckM, hL, and_self, ↓reduceIte, OracleComp.run_bind, OracleComp.run_pure',
      Bool.and_eq_true, run_verifyAll]
    constructor
    · rintro ⟨⟨hl, hr⟩, hf⟩
      exact ⟨fun kind => by cases kind <;> [exact hL.1; exact hL.2],
        fun kind => by cases kind <;> [exact hl; exact hr], hf⟩
    · rintro ⟨-, hv, hf⟩
      exact ⟨⟨hv .light, hv .refresh⟩, hf⟩
  · simp only [idealCheckM, hL, ↓reduceIte, OracleComp.run_pure', Bool.false_eq_true, false_iff]
    exact fun h => hL ⟨h.1 .light, h.1 .refresh⟩

omit [NeZero q] in
/-- **The ideal final verifier calls the permutation at most `idealCalls rt bound` times**, on
every final proof: more than `bound` exports of a kind cost no call. -/
theorem idealCheckM_queryBound (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) (bound : ℕ) (f : R.IdealFinal) :
    (R.idealCheckM (rt := rt) bound f).QueryBound (R.idealCalls rt bound) := by
  by_cases hL : (f.exports .light).length ≤ bound ∧ (f.exports .refresh).length ≤ bound
  · simp only [idealCheckM, hL, and_self, ↓reduceIte]
    refine ((((R.steps .light).queryBound_verifyAll hr (hw .light) (hmid .light) _).mono
      (Nat.mul_le_mul_right _ hL.1)).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      fun a (_ : True) =>
        (((R.steps .refresh).queryBound_verifyAll hr (hw .refresh) (hmid .refresh) _).mono
          (Nat.mul_le_mul_right _ hL.2)).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
          fun b (_ : True) => (R.finalCheckM_queryBound hr hw hmid f.toFinal).bind
            (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun d (_ : True) =>
              OracleComp.QueryBound.pure _ 0).mono ?_
    unfold idealCalls
    omega
  · simp only [idealCheckM, hL, ↓reduceIte]
    exact .pure _ _

variable [Fact (NonSquare q r)] [NeZero N]

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] in
/-- **Succinctness of the deployed final verifier as a call count**: on every claim, of any
number of steps, it calls the permutation at most `finalCalls rt` times. -/
theorem claimCheckM_queryBound (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.claimCheckM (rt := rt) claim).QueryBound (R.finalCalls rt) := by
  unfold claimCheckM
  cases claim.proof with
  | none => exact .pure _ _
  | some p => exact R.finalCheckM_queryBound hr hw hmid _

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] in
/-- The ideal final verifier calls the permutation at most `idealCalls rt bound` times on every
claim. -/
theorem idealClaimCheckM_queryBound (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) (bound : ℕ)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)) :
    (R.idealClaimCheckM (rt := rt) bound claim).QueryBound (R.idealCalls rt bound) := by
  unfold idealClaimCheckM
  cases claim.proof with
  | none => exact .pure _ _
  | some p => exact R.idealCheckM_queryBound hr hw hmid bound _

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] in
/-- The final proof of a deployed claim with exports: none, or the same instances and fold
proof with the exports beside the deployed certificate part. -/
theorem withExports_proof (E : ∀ kind, List (R.Cert kind))
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    (R.withExports E claim).proof = claim.proof.map fun p =>
      ⟨p.running, p.fresh, p.proof, (p.decider.1, p.decider.2.withExports R E)⟩ :=
  rfl

/-- **A deployed final proof with the exported certificates is an accepted ideal final proof
exactly when** the deployed final verifier accepts the claim and, for a claim with a proof,
each kind has at most `bound` exports, the compiled verifier of its kind accepts each on `O`,
and each kind's exports open its export digest in the last running instance. -/
theorem idealAccepts_withExports_iff (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (bound : ℕ) (E : ∀ kind, List (R.Cert kind))
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    R.IdealAccepts O bound (R.withExports E claim) ↔
      R.RAccepts O claim ∧ ∀ p, claim.proof = some p →
        (∀ kind, (E kind).length ≤ bound) ∧
          (∀ kind, ∀ C ∈ E kind, ((R.steps kind).verify C.1 C.2.1 C.2.2).run O = true) ∧
          ∀ kind, chainDigest (R.expHash kind) (E kind) = p.running.2.exp.get kind := by
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · simp [IdealAccepts, RAccepts, withExports, IVC.Scheme.Accepts, idealClaimCheckM, claimCheckM,
      OracleComp.run_pure']
  · simp only [IdealAccepts, RAccepts, withExports, IVC.Scheme.Accepts, idealClaimCheckM,
      claimCheckM, Option.map_some, Option.some.injEq, forall_eq', run_idealCheckM,
      Final.withExports]
    constructor
    · rintro ⟨hacc, ⟨hlen, hver, hfin⟩, ⟨hopen, hexp⟩, hq⟩
      exact ⟨⟨hacc, hfin, hopen, hq⟩, hlen, hver, hexp⟩
    · rintro ⟨⟨hacc, hfin, hopen, hq⟩, hlen, hver, hexp⟩
      exact ⟨hacc, ⟨hlen, hver, hfin⟩, ⟨hopen, hexp⟩, hq⟩

/-- The ideal final verifier accepts no claim whose deployed part the deployed final verifier
rejects. -/
theorem rAccepts_of_idealAccepts {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {bound : ℕ}
    {E : ∀ kind, List (R.Cert kind)}
    {claim : Claim R.types (Slots X.shape.AccWitness × R.Final)}
    (h : R.IdealAccepts O bound (R.withExports E claim)) : R.RAccepts O claim :=
  ((R.idealAccepts_withExports_iff O bound E claim).mp h).1

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
