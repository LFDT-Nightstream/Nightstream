import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRVerifierCalls
import ProtogaLattice.Implementation.Folding.Lane.Computation.RefreshStepSpec

/-!
# Variant R: the certificate part of the deployed final proof, counted by its type

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).

The certificate part of a deployed final proof is a `VariantR.Final`: each kind's pending public
inputs, at most one tail certificate a kind, and at most one hash accumulator with its witness
a kind. This module counts its elements of `ℤ_q` field by field of the types, and bounds the
count for every final proof that the deployed final verifier accepts by a term of the
instance's sizes alone.

* `CompiledStep.entryElems`, `certElems`, `entryElems_of_shaped`: **the elements of a
  certificate**, with the paths' lengths as the proof holds them, and the closed form when the
  paths have the trees' heights, which the compiled verifier checks.
* `encWord`, `length_encWord`, `encWord_injective`, `wordElems`: **an accumulator's witness is
  `(2^ν + 2^ℓz) · width` elements**, by an injective encoding.
* `Final.kindElems`, `Final.elems`, `kindElems`, `finalElems`, `shaped_of_finalCheckM`,
  `Final.elems_le`,
  `elems_le_of_rAccepts`: **the certificate part of an accepted deployed final proof holds at
  most `finalElems` elements of `ℤ_q`**, whatever the number of steps.

* `foldBytes`, `foldLen`, `foldProof_length`: an accepted last fold's proof has the length of
  its kind, `stackProofLen` or `laneRefreshProofLen`.
* `latticeElems`, `latticeBound`, `latticeElems_le`: the lattice part of an accepted final
  proof, as the lengths of the two-slot scheme's own encodings in 8-byte words.
* `proofElems`, `proofBound`, `proofElems_le_of_rAccepts`: **every accepted deployed final
  proof holds at most `proofBound` elements of `ℤ_q`**, a term of the instance's sizes alone.

What the counts are. `encWord` and `CompiledStep.encAcc` are injective encodings with the
counted lengths. `entryElems` and `Final.elems` are sums over the fields of the types with no
encoding behind them: an element of `K` counts `acc.width` elements, a digest its length, a
path step its `arity` sibling digests and not its index, which the verifier recomputes from the
transcript (`CompiledStep.Decides`), and an absent certificate or accumulator counts nothing.
The lattice part is counted through the two-slot scheme's encodings: `digestInput` for an
accumulator, `RqC.encodeVec` for a commitment and for a witness, a fold proof's own bytes, one
element for each of a kind and the two depths, 26 for the side state and 12 for the exported
statement.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- **The elements of `F` of a certificate**, field by field: the statement's public inputs,
fresh root and old accumulators, the new accumulator, the proof's `µ_i`, round messages and
`ν₀` as elements of `K`, and for each shift query the opened row and the sibling digests of
each step of its path, in the fresh tree and in each old accumulator's tree. -/
def entryElems (C : Z.Entry) : ℕ :=
  Z.fresh.width * κ + Z.fresh.digest + l₂ * Z.accLen + Z.accLen +
    (Z.fresh.width + lam * (Z.step.roundDegree + 1) + 1 + ν * 3) * Z.acc.width +
    (∑ j : Fin t, (Z.fresh.width +
      (C.2.2.freshOpen j).2.length * (Z.fresh.arity * Z.fresh.digest))) +
    ∑ j : Fin t, ∑ i : Fin l₂, (Z.acc.width +
      (C.2.2.oldOpen j i).2.length * (Z.acc.arity * Z.acc.digest))

/-- The elements of `F` of a certificate whose paths have the trees' heights: a term of the
compiled step's sizes alone. -/
def certElems : ℕ :=
  Z.fresh.width * κ + Z.fresh.digest + l₂ * Z.accLen + Z.accLen +
    (Z.fresh.width + lam * (Z.step.roundDegree + 1) + 1 + ν * 3) * Z.acc.width +
    t * (Z.fresh.width + Z.freshHeight * (Z.fresh.arity * Z.fresh.digest)) +
    t * (l₂ * (Z.acc.width + Z.accHeight * (Z.acc.arity * Z.acc.digest)))

/-- **A certificate whose paths have the trees' heights holds `certElems` elements.** -/
theorem entryElems_of_shaped {C : Z.Entry} (h : Proof.Shaped Z C.2.2) :
    Z.entryElems C = Z.certElems := by
  simp only [entryElems, certElems, h.1, h.2, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    smul_eq_mul]

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- **An accumulator's witness as elements of `ℤ_q`**, in the coordinates of a kind's compiled
step: the word on `{0,1}^ν` in the order of `binEquiv`, then the message. -/
def encWord (kind : CircuitKind) (W : R.Word) : List (ZMod q) :=
  (R.steps kind).encVec (fun i : Fin (2 ^ ν) => W.word ((binEquiv ν).symm i)) ++
    (R.steps kind).encVec W.msg

/-- The elements of `ℤ_q` of an accumulator's witness of a kind. -/
def wordElems (kind : CircuitKind) : ℕ :=
  (2 ^ ν + 2 ^ ℓz) * (R.steps kind).acc.width

omit [NeZero q] in
/-- **An accumulator's witness is `(2^ν + 2^ℓz) · width` elements of `ℤ_q`.** -/
theorem length_encWord (kind : CircuitKind) (W : R.Word) :
    (R.encWord kind W).length = R.wordElems kind := by
  rw [encWord, List.length_append, length_encVec, length_encVec, wordElems, Nat.add_mul]

omit [NeZero q] in
/-- **The encoding of an accumulator's witness is injective.** -/
theorem encWord_injective (kind : CircuitKind) : Function.Injective (R.encWord kind) := by
  rintro ⟨f, w⟩ ⟨f', w'⟩ h
  obtain ⟨hf, hw⟩ := List.append_inj h (by rw [length_encVec, length_encVec])
  have e1 : f = f' := funext fun b => by
    have := congrFun ((R.steps kind).encVec_injective hf) (binEquiv ν b)
    simpa only [Equiv.symm_apply_apply] using this
  have e2 : w = w' := (R.steps kind).encVec_injective hw
  rw [e1, e2]

/-- The elements of `ℤ_q` that a deployed final proof holds for one kind, field by field: `2w`
for each pending public input, `entryElems` of the tail certificate if there is one, and an
accumulator's `accLen` with its witness's `wordElems` if the decider reads one. -/
def Final.kindElems (f : R.Final) (kind : CircuitKind) : ℕ :=
  (f.pending kind).length * (X.w + X.w) +
    (match f.tail kind with
      | some C => (R.steps kind).entryElems C
      | none => 0) +
    match f.last kind with
      | some _ => (R.steps kind).accLen + R.wordElems kind
      | none => 0

/-- **The elements of `ℤ_q` of the certificate part of a deployed final proof**: `kindElems` of
the light and of the refresh kind. -/
def Final.elems (f : R.Final) : ℕ :=
  f.kindElems R .light + f.kindElems R .refresh

/-- The bound for one kind: `cap` pending public inputs, one certificate with paths of the
trees' heights, and one accumulator with its witness. -/
def kindElems (kind : CircuitKind) : ℕ :=
  X.cap * (X.w + X.w) + (R.steps kind).certElems + ((R.steps kind).accLen + R.wordElems kind)

/-- **The bound on the certificate part of a deployed final proof**: `kindElems` of both kinds.
A term of the instance's sizes alone. -/
def finalElems : ℕ :=
  R.kindElems .light + R.kindElems .refresh

omit [NeZero q] in
/-- A tail certificate that passes the final verifier's calls has paths of the trees'
heights. -/
theorem shaped_of_finalCheckM
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {f : R.Final}
    (h : (R.finalCheckM f).run O = true) {kind : CircuitKind} {C : R.Cert kind}
    (hC : f.tail kind = some C) : Proof.Shaped (R.steps kind) C.2.2 :=
  (((R.steps kind).verify_run O _ _ _).mp
    ((((R.steps kind).run_tailCheckM O _ _).mp ((R.run_finalCheckM O f).mp h kind)).1 C hC)).1

omit [NeZero q] in
/-- **The certificate part of a final proof that the deployed final verifier's checks pass
holds at most `finalElems` elements of `ℤ_q`**: for pending lists within the cap and
certificates that pass the final verifier's calls on any function `O`. -/
theorem Final.elems_le {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {f : R.Final}
    (hshort : f.Short R) (h : (R.finalCheckM f).run O = true) : f.elems R ≤ R.finalElems := by
  have hkind : ∀ kind, f.kindElems R kind ≤ R.kindElems kind := fun kind => by
    refine Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul_right _ (hshort kind)) ?_) ?_
    · cases hC : f.tail kind with
      | none => exact Nat.zero_le _
      | some C =>
        exact le_of_eq ((R.steps kind).entryElems_of_shaped (R.shaped_of_finalCheckM h hC))
    · cases f.last kind with
      | none => exact Nat.zero_le _
      | some _ => exact le_rfl
  exact Nat.add_le_add (hkind .light) (hkind .refresh)

variable [Fact (NonSquare q r)] [NeZero N]

/-- **The certificate part of every accepted deployed final proof holds at most `finalElems`
elements of `ℤ_q`**, for a claim of any number of steps. -/
theorem elems_le_of_rAccepts {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {claim : Claim R.types (Slots X.shape.AccWitness × R.Final)} (h : R.RAccepts O claim)
    {p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)} (hp : claim.proof = some p) :
    p.decider.2.elems R ≤ R.finalElems := by
  have hcheck : (R.finalCheckM p.decider.2).run O = true := by
    have := h.2.1
    rwa [claimCheckM, hp] at this
  exact Final.elems_le R (h.2.2.1 p hp).2 hcheck

/-! ## The whole final proof -/

omit [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The bytes of a fold proof of either kind. -/
def foldBytes : List UInt8 ⊕ List UInt8 → List UInt8
  | .inl bs => bs
  | .inr bs => bs

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The bytes of an accepted fold proof, by the kind of the proof and of the fresh instance:
`stackProofLen` for a light fold and `laneRefreshProofLen` for a refresh fold. -/
def foldLen (_ : X.VariantR K cp ν lam l₂ sp tq ρ) (proof kind : CircuitKind) : ℕ :=
  match proof with
  | .light => stackProofLen N ℓ₀ ℓ₁ (mergedKh X.b (X.cs kind).degree)
      (mergedKh X.b (X.cs kind).degree) (s + 2) t
  | .refresh => laneRefreshProofLen N κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs kind).degree) (s + 2) t X.K

/-- **A fold proof that the fold verifier accepts has the length of its kind.** -/
theorem foldProof_length {key : X.shape.Key} {n : ℕ} {U U' : Running X.shape.Acc × RState q}
    {u : Fresh X.shape.Inst} {π : (X.shape.LightProof ⊕ X.shape.RefreshProof) × RStmt q}
    (h : R.scheme.verify key n U u π = some U') :
    (foldBytes π.1).length = R.foldLen (proofKind π.1) u.kind := by
  obtain ⟨-, -, -, acc, hacc, -⟩ := (TwoSlot.verify_eq_some_iff ..).mp
    ((R.verify_eq_some_iff ..).mp h).1
  rcases π with ⟨bs | bs, S⟩
  · by_contra hne
    have hnone := laneFsVerify_eq_none_of_length (X.xof u.kind) (X.cs u.kind) X.b X.cap X.idx
      X.bits (X.statement key u.kind U.1.schedule.activeDepth U.1.active u.inst) (bs := bs) hne
    have hacc' : (laneFsVerify (X.xof u.kind) (X.cs u.kind) X.b X.cap X.idx X.bits
      (X.statement key u.kind U.1.schedule.activeDepth U.1.active u.inst) bs).map Prod.fst =
        some acc := hacc
    rw [hnone] at hacc'
    cases hacc'
  · by_contra hne
    have hnone := laneRefreshFsVerify_eq_none_of_length (X.rxof u.kind) (X.cs u.kind) 3 X.K X.b
      (X.cap + 1) X.idx X.bits
      (X.statement key u.kind U.1.schedule.activeDepth U.1.active u.inst) (bs := bs) hne
    have hacc' : (laneRefreshFsVerify (X.rxof u.kind) (X.cs u.kind) 3 X.K X.b (X.cap + 1) X.idx
      X.bits (X.statement key u.kind U.1.schedule.activeDepth U.1.active u.inst) bs).map
        Prod.fst = some acc := hacc
    rw [hnone] at hacc'
    cases hacc'

/-- **The elements of the lattice part of a deployed final proof**, as the lengths of the
two-slot scheme's encodings in 8-byte words: both accumulators (`digestInput`), the schedule's
kind and two depths, the fresh instance's kind, commitment (`RqC.encodeVec`) and `2w` public
elements, the fold proof's bytes, and both accumulators' witnesses (`RqC.encodeVec`). -/
def latticeElems (p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)) : ℕ :=
  (X.digestInput p.running.1.slots.light).length +
    (X.digestInput p.running.1.slots.refresh).length + 3 +
    (1 + (RqC.encodeVec p.fresh.inst.1).length / 8 + (X.w + X.w)) +
    ((foldBytes p.proof.1).length + 7) / 8 +
    ((RqC.encodeVec p.decider.1.light).length / 8 +
      (RqC.encodeVec p.decider.1.refresh).length / 8)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The longest accepted fold proof, over the kinds of the proof and of the fresh instance. -/
def foldBound : ℕ :=
  max (max (R.foldLen .light .light) (R.foldLen .light .refresh))
    (max (R.foldLen .refresh .light) (R.foldLen .refresh .refresh))

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The bound on the lattice part of a deployed final proof**: two accumulators of
`laneAccLen` elements, 3 for the schedule, a fresh instance of `1 + κN + 2w`, the longest fold
proof in 8-byte words, and two witnesses of `2^ℓ₁` ring elements of `N` coefficients. -/
def latticeBound : ℕ :=
  Circuit.laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t + Circuit.laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t + 3 +
    (1 + κ * N + (X.w + X.w)) + (R.foldBound + 7) / 8 + (2 ^ ℓ₁ * N + 2 ^ ℓ₁ * N)

/-- **The elements of `ℤ_q` of a deployed final proof**: the lattice part, 26 for the side state
of the running instance, 12 for the exported statement, and the certificate part. -/
def proofElems (p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)) : ℕ :=
  R.latticeElems p + (26 + 12) + p.decider.2.elems R

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The bound on a deployed final proof**, a term of the instance's sizes alone. -/
def proofBound : ℕ :=
  R.latticeBound + (26 + 12) + R.finalElems

/-- **Every accepted deployed final proof holds at most `proofBound` elements of `ℤ_q`**, for a
claim of any number of steps and on any function `O`. -/
theorem proofElems_le_of_rAccepts {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {claim : Claim R.types (Slots X.shape.AccWitness × R.Final)} (h : R.RAccepts O claim)
    {p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)} (hp : claim.proof = some p) :
    R.proofElems p ≤ R.proofBound := by
  refine Nat.add_le_add (Nat.add_le_add ?_ le_rfl) (R.elems_le_of_rAccepts h hp)
  have hacc := h.1
  simp only [IVC.Scheme.Accepts, hp] at hacc
  obtain ⟨-, -, U, hver, -⟩ := hacc
  have hfold : (foldBytes p.proof.1).length ≤ R.foldBound := by
    rw [R.foldProof_length hver, foldBound]
    cases proofKind p.proof.1 <;> cases p.fresh.kind <;> simp only [le_max_iff, le_refl, true_or,
      or_true]
  rw [latticeElems, latticeBound, X.length_digestInput, X.length_digestInput,
    RqC.length_encodeVec, RqC.length_encodeVec, RqC.length_encodeVec]
  have e1 : κ * (8 * N) / 8 = κ * N := by rw [Nat.mul_left_comm]; exact Nat.mul_div_cancel_left _ (by norm_num)
  have e2 : 2 ^ ℓ₁ * (8 * N) / 8 = 2 ^ ℓ₁ * N := by
    rw [Nat.mul_left_comm]; exact Nat.mul_div_cancel_left _ (by norm_num)
  rw [e1, e2]
  have := Nat.div_le_div_right (c := 8) (Nat.add_le_add_right hfold 7)
  omega

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
