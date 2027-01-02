import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClose
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFoldCalls

/-!
# The clear verifier of the direct close as one counted computation, and its proof's size

Decision record: `paper/decisions/DR-044-direct-close.md`.

`VariantR.DirectCloseAccepts` reads DR-008's fixed sponge as functions: the state hash, which
absorbs the digests of both lattice accumulators, each kind's pending chain and the digest of
one hash accumulator a kind. It reads the permutation `O` in one spot-check decider a kind.
This module writes all of it as one computation whose queries are the calls of the two
permutations, proves that acceptance is that computation's result, bounds its calls, and counts
the elements of `ℤ_q` of the final proof by its type.

* `DirectClose.accM`, `run_directAccM`, `queryBound_directAccM`: the digest of a kind's hash
  accumulator, if the final proof holds one.
* `DirectClose.Matches`, `directOpens_iff_matches`: what `DirectClose.Opens` asks, as a
  predicate of the digests.
* `directDigestsM`, `run_directDigestsM`, `queryBound_directDigestsM`: every digest that the
  clear verifier reads, in at most `digestCalls` calls of the fixed sponge.
* `directCloseVerifierWithM`, `directCloseVerifierM`, `directCloseAccepts_iff_verifierM`:
  **acceptance by the clear verifier of the direct close is the result of one counted
  computation.**
* `directCloseCalls`, `queryBound_directCloseVerifierWithM`, `queryBound_directCloseVerifierM`:
  **one verification makes at most `directCloseCalls` permutation calls**, on every claim.
* `DirectClose.kindElems`, `DirectClose.elems`, `directKindElems`, `directCloseElems`,
  `directProofElems`, `directProofBound`, `directProofElems_le_of_accepts`: **every accepted
  final proof of the direct close holds at most `directProofBound` elements of `ℤ_q`.**

Not counted. The calls are those of the two permutations. The verifier also evaluates each
uncertified step's circuit on its assignment, encodes each accumulator's message at the opened
positions and evaluates each accumulator's claim: these are field operations and are in the
result's proposition, not in the calls. The key `X.ppElems` is a constant of the parameter set,
counted by `Proofs.IVC.Scheme.TwoSlotRKeyCalls`. No fold verifier runs, so the terms
`foldCalls` of `spongeCalls` and `finalCalls` of the verifier with tail certificates are
absent.

What the size counts. `DirectClose.elems` is a sum over the fields of the type with no encoding
behind it, as `Final.elems` is: a public input is `2w` elements, an assignment `2^ℓz`, an
element of `K` counts `acc.width`, a path step its `arity` sibling digests and not its index,
and an absent accumulator counts nothing. The running instance is counted as the two-slot
scheme encodes it: `digestInput` for each lattice accumulator, 3 for the schedule and 26 for
the side state.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  {Ds : CircuitKind → SpotDecider (ZMod q) cp}

/-! ## The digests -/

/-- The digest of a kind's hash accumulator, if the final proof holds one, as a computation. -/
def DirectClose.accM (f : R.DirectClose Ds) (kind : CircuitKind) :
    SpongeComp q (Option (Fin 4 → Fin q)) :=
  match f.acc kind with
  | some aW => some <$> R.accHashM kind aW.1
  | none => .pure none

theorem run_directAccM (f : R.DirectClose Ds) (kind : CircuitKind) :
    (DirectClose.accM R f kind).run X.sponge.permute =
      (f.acc kind).map fun aW => R.accHash kind aW.1 := by
  unfold DirectClose.accM
  cases f.acc kind with
  | none => rfl
  | some aW => exact (OracleComp.run_map _ _ _).trans (congrArg some (R.run_accHashM kind aW.1))

theorem queryBound_directAccM (f : R.DirectClose Ds) (kind : CircuitKind) :
    (DirectClose.accM R f kind).QueryBound
      (RoK.Duplex.hashCalls 12 (R.steps kind).accLen 4) := by
  unfold DirectClose.accM
  cases f.acc kind with
  | none => exact .pure _ _
  | some aW => exact (R.queryBound_accHashM kind aW.1).map

/-- **What `DirectClose.Opens` asks, as a predicate of the computed digests** `D`: each kind's
pending digest is the state's, and a kind with an accumulator digest in the state has that
digest computed. It reads no sponge. -/
structure DirectClose.Matches (U : Running X.shape.Acc × RState q) (D : R.Digests) : Prop where
  pending : ∀ kind, D.pend kind = U.2.pend.get kind
  acc : ∀ kind d, U.2.hacc.get kind = some d → D.acc kind = some d

variable [Fact (NonSquare q r)] [NeZero N]

/-- **`DirectClose.Opens` is `DirectClose.Matches` at the digests of the final proof**: each
kind's pending digest and the digest of the accumulator that the final proof holds. -/
theorem directOpens_iff_matches (f : R.DirectClose Ds) (U : Running X.shape.Acc × RState q)
    (st : Fin X.w → Fin q) :
    f.Opens R.state U ↔
      DirectClose.Matches R U ⟨st,
        fun kind => chainDigest R.pendHash ((f.pending kind).map Prod.fst),
        fun kind => (f.acc kind).map fun aW => R.accHash kind aW.1⟩ := by
  constructor
  · intro h
    refine ⟨h.pending, fun kind d hd => ?_⟩
    obtain ⟨a, W, hacc, ha⟩ := h.acc kind d hd
    show (f.acc kind).map (fun aW => R.accHash kind aW.1) = some d
    rw [hacc, Option.map_some]
    exact congrArg some ha
  · intro h
    refine ⟨fun kind => ?_, fun kind d hd => ?_⟩
    · have hpend := h.pending kind
      dsimp only at hpend
      exact hpend
    · have hacc := h.acc kind d hd
      dsimp only at hacc
      obtain ⟨aW, haW, ha⟩ := Option.map_eq_some_iff.mp hacc
      exact ⟨aW.1, aW.2, haW, ha⟩

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **Every digest that the clear verifier of the direct close computes, as one computation on
the fixed sponge**: the state hash with both lattice accumulators' digests, the light and the
refresh kind's pending chains, and the digest of each kind's hash accumulator. -/
def directDigestsM (h : HashInput R.types) (f : R.DirectClose Ds) : SpongeComp q R.Digests :=
  (R.stateHashM h).bind fun st =>
    (R.pendChainM ((f.pending .light).map Prod.fst)).bind fun pl =>
      (R.pendChainM ((f.pending .refresh).map Prod.fst)).bind fun pr =>
        (DirectClose.accM R f .light).bind fun al =>
          (DirectClose.accM R f .refresh).bind fun ar =>
            .pure ⟨st, fun kind => match kind with | .light => pl | .refresh => pr,
              fun kind => match kind with | .light => al | .refresh => ar⟩

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **On the fixed sponge the computation returns the digests that `DirectCloseAccepts`
reads.** -/
theorem run_directDigestsM (h : HashInput R.types) (f : R.DirectClose Ds) :
    (R.directDigestsM h f).run X.sponge.permute =
      ⟨R.stateHash h, fun kind => chainDigest R.pendHash ((f.pending kind).map Prod.fst),
        fun kind => (f.acc kind).map fun aW => R.accHash kind aW.1⟩ := by
  simp only [directDigestsM, OracleComp.run_bind, OracleComp.run_pure', R.run_stateHashM,
    R.run_pendChainM, R.run_directAccM]
  congr 1 <;> funext kind <;> cases kind <;> rfl

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The digests of a final proof of the direct close within the cap take at most
`digestCalls` calls of the fixed sponge's permutation**, the bound of the verifier with tail
certificates: the two verifiers hash the same digests. -/
theorem queryBound_directDigestsM (h : HashInput R.types) {f : R.DirectClose Ds}
    (hf : DirectClose.Short (R := R) (Ds := Ds) f) :
    (R.directDigestsM h f).QueryBound R.digestCalls := by
  have triv : ∀ {α : Type} (A : SpongeComp q α), A.Ensures fun _ => True := fun A =>
    OracleComp.Ensures.of_forall (fun _ => trivial) A
  have pend : ∀ kind, (R.pendChainM ((f.pending kind).map Prod.fst)).QueryBound
      ((X.cap + 1) * RoK.Duplex.hashCalls 12 (1 + 4 + (X.w + X.w)) 4) := fun kind =>
    (R.queryBound_pendChainM _).mono (Nat.mul_le_mul_right _ (Nat.succ_le_succ (by
      rw [List.length_map]
      exact hf kind)))
  exact (R.queryBound_stateHashM h).bind (triv _) fun _ _ =>
    (pend .light).bind (triv _) fun _ _ =>
      (pend .refresh).bind (triv _) fun _ _ =>
        (R.queryBound_directAccM f .light).bind (triv _) fun _ _ =>
          (R.queryBound_directAccM f .refresh).bind (triv _) fun _ _ => .pure _ 0

/-! ## The whole verifier -/

/-- **The whole clear verifier of the direct close under the key `key` as one counted
computation.** Its queries are calls of the fixed sponge's permutation (`Sum.inl`) and of the
spot-check deciders' permutation (`Sum.inr`), and its result is the proposition that the
remaining checks hold, which read neither.

* A claim with no proof makes no call: it is accepted when it is of no step.
* A claim with a proof with more than `cap` pending steps of a kind is rejected with no call.
* Otherwise `directDigestsM` computes every digest, one spot-check decider a kind runs, and the
  result asks: the claim has a step, the last step's public input carries the state hash, both
  depths are within the cap, the deciders accept, the final proof matches the digests, every
  uncertified step satisfies its circuit, and the claim has fewer than `q` steps. -/
noncomputable def directCloseVerifierWithM (key : X.shape.Key) (claim : R.DirectCloseClaim Ds) :
    OracleComp (R.Query rt) (R.Query rt) Prop :=
  match claim.proof with
  | none => .pure (claim.steps = 0 ∧ claim.zn = claim.z0 ∧ claim.steps < q)
  | some p =>
    if (p.close.pending .light).length ≤ X.cap ∧ (p.close.pending .refresh).length ≤ X.cap then
      ((R.directDigestsM ⟨key, claim.steps, claim.z0, claim.zn, p.running⟩ p.close).embed
          Sum.inl (Sum.elim id fun _ => 0)).bind fun D =>
        ((directCheckM (r := rt) (fun _ => 0)
            ((claim, fun _ => []) : R.DirectCloseIdealClaim Ds)).embed
          Sum.inr (Sum.elim (fun _ => 0) id)).bind
          fun ok => .pure (0 < claim.steps ∧ outOf p.close.last.1 = D.state ∧
            p.running.1.schedule.within X.cap ∧ ok = true ∧
            DirectClose.Matches R p.running D ∧
            (∀ kind, ∀ e ∈ p.close.tail p.running.1.schedule.previous kind,
              (R.steps kind).step.system.Sat e.1 e.2) ∧ claim.steps < q)
    else .pure False

/-- **The whole clear verifier of the direct close as one counted computation**:
`directCloseVerifierWithM` under the scheme's key, a constant of the parameter set. -/
noncomputable def directCloseVerifierM (claim : R.DirectCloseClaim Ds) :
    OracleComp (R.Query rt) (R.Query rt) Prop :=
  R.directCloseVerifierWithM R.scheme.key claim

/-- **The clear verifier of the direct close accepts a claim on `O` exactly when the counted
verifier returns a true proposition**, with the fixed sponge answering its calls of the fixed
sponge and `O` its calls of the spot-check deciders' permutation. No fold verifier runs, so
nothing is asked of the sponge but that it is the scheme's. -/
theorem directCloseAccepts_iff_verifierM (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : R.DirectCloseClaim Ds) :
    R.DirectCloseAccepts Ds O claim ↔
      (R.directCloseVerifierM claim).run (Sum.map X.sponge.permute O) := by
  unfold directCloseVerifierM directCloseVerifierWithM DirectCloseAccepts
    DirectCloseClaim.Checks
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · simp only [directCheckM, OracleComp.run_pure', reduceCtorEq, false_implies, implies_true,
      and_true]
    tauto
  · have hshort : DirectClose.Short (R := R) (Ds := Ds) p.close ↔
        (p.close.pending .light).length ≤ X.cap ∧ (p.close.pending .refresh).length ≤ X.cap :=
      ⟨fun h => ⟨h .light, h .refresh⟩, fun h kind => by cases kind; exacts [h.1, h.2]⟩
    dsimp only
    by_cases hs : (p.close.pending .light).length ≤ X.cap ∧
        (p.close.pending .refresh).length ≤ X.cap
    · rw [ite_eq_left hs]
      simp only [OracleComp.run_bind, OracleComp.run_embed, OracleComp.run_pure',
        Option.some.injEq, forall_eq']
      rw [show (fun t => Sum.elim id (fun _ => 0) (Sum.map X.sponge.permute O (Sum.inl t))) =
          X.sponge.permute from rfl,
        show (fun t => Sum.elim (fun _ => 0) id (Sum.map X.sponge.permute O (Sum.inr t))) = O
          from rfl, R.run_directDigestsM, hshort,
        R.directOpens_iff_matches p.close p.running
          (R.stateHash ⟨R.scheme.key, n, z0, zn, p.running⟩)]
      have hhash : R.state.scheme.hash ⟨R.state.scheme.key, n, z0, zn, p.running⟩ =
          R.stateHash ⟨R.scheme.key, n, z0, zn, p.running⟩ := by
        rw [← R.scheme_hash]
        rfl
      rw [hhash]
      dsimp only
      constructor
      · rintro ⟨⟨hq, hn, hout, htop, hopen, hsat⟩, hrun, -⟩
        exact ⟨hn, hout, htop, hrun, hopen, hsat, hq⟩
      · rintro ⟨hn, hout, htop, hrun, hopen, hsat, hq⟩
        exact ⟨⟨hq, hn, hout, htop, hopen, hsat⟩, hrun, hs⟩
    · rw [ite_eq_right hs]
      refine iff_of_false (fun h => hs (hshort.mp (h.2.2 p rfl))) ?_
      simp only [OracleComp.run_pure', not_false_eq_true]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The permutation calls of one clear verification of the direct close**: the digests' calls
of the fixed sponge, and one spot-check decider a kind. A term of the instance's sizes
alone. -/
def directCloseCalls (Ds : CircuitKind → SpotDecider (ZMod q) cp) (rt : ℕ) : ℕ :=
  R.digestCalls +
    ((R.steps .light).spotCalls (Ds .light) rt + (R.steps .refresh).spotCalls (Ds .refresh) rt)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **One clear verification of the direct close under any key makes at most
`directCloseCalls` permutation calls**, of the fixed sponge and of the spot-check deciders'
permutation together, on every claim, of any number of steps, and on every answer of either
permutation. -/
theorem queryBound_directCloseVerifierWithM (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (key : X.shape.Key) (claim : R.DirectCloseClaim Ds) :
    (R.directCloseVerifierWithM (rt := rt) key claim).QueryBound
      (R.directCloseCalls Ds rt) := by
  have hcalls : R.directCloseCalls Ds rt =
      R.digestCalls + (directCalls R.steps Ds rt (fun _ => 0) + 0) := by
    simp only [directCloseCalls, directCalls, directKindCalls, Nat.zero_mul, Nat.zero_add,
      Nat.add_zero]
  rw [hcalls]
  unfold directCloseVerifierWithM
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · exact .pure _ _
  · dsimp only
    by_cases hs : (p.close.pending .light).length ≤ X.cap ∧
        (p.close.pending .refresh).length ≤ X.cap
    · rw [ite_eq_left hs]
      have hf : DirectClose.Short (R := R) (Ds := Ds) p.close := fun kind => by
        cases kind; exacts [hs.1, hs.2]
      exact ((R.queryBound_directDigestsM _ hf).embed _ _).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun D _ =>
          ((queryBound_directCheckM hr hw hmid (fun _ => 0) _).embed _ _).bind
            (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun ok _ => .pure _ 0
    · rw [ite_eq_right hs]
      exact .pure _ _

/-- **One clear verification of the direct close makes at most `directCloseCalls` permutation
calls** once it holds the key. -/
theorem queryBound_directCloseVerifierM (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (claim : R.DirectCloseClaim Ds) :
    (R.directCloseVerifierM (rt := rt) claim).QueryBound (R.directCloseCalls Ds rt) :=
  R.queryBound_directCloseVerifierWithM hr hw hmid R.scheme.key claim

/-! ## The size of the final proof -/

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The elements of `ℤ_q` that a final proof of the direct close holds for one kind, field by
field: a public input of `2w` and an assignment of `2^ℓz` for each pending step, and for an
accumulator its `accLen`, its message of `2^ℓz` elements of `K` and the sibling digests of each
step of each opened path. -/
def DirectClose.kindElems (f : R.DirectClose Ds) (kind : CircuitKind) : ℕ :=
  (f.pending kind).length * ((X.w + X.w) + 2 ^ ℓz) +
    match f.acc kind with
    | some aW => (R.steps kind).accLen + 2 ^ ℓz * (R.steps kind).acc.width +
        ∑ j, (aW.2.paths j).length * ((R.steps kind).acc.arity * (R.steps kind).acc.digest)
    | none => 0

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The elements of `ℤ_q` of a final proof of the direct close apart from the running
instance**: `kindElems` of both kinds, and the last step's public input and assignment. -/
def DirectClose.elems (f : R.DirectClose Ds) : ℕ :=
  DirectClose.kindElems R f .light + DirectClose.kindElems R f .refresh +
    ((X.w + X.w) + 2 ^ ℓz)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The bound for one kind: `cap` pending steps, and one accumulator with its message and one
path of the tree's height for each position. -/
def directKindElems (Ds : CircuitKind → SpotDecider (ZMod q) cp) (kind : CircuitKind) : ℕ :=
  X.cap * ((X.w + X.w) + 2 ^ ℓz) +
    ((R.steps kind).accLen + 2 ^ ℓz * (R.steps kind).acc.width +
      (Ds kind).queries *
        ((R.steps kind).accHeight * ((R.steps kind).acc.arity * (R.steps kind).acc.digest)))

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The bound on a final proof of the direct close apart from the running instance. -/
def directCloseElems (Ds : CircuitKind → SpotDecider (ZMod q) cp) : ℕ :=
  R.directKindElems Ds .light + R.directKindElems Ds .refresh + ((X.w + X.w) + 2 ^ ℓz)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The elements of `ℤ_q` of a final proof of the direct close**: both lattice accumulators
of the running instance as `digestInput` encodes them, 3 for the schedule, 26 for the side
state, and `DirectClose.elems`. It holds no fresh instance, no fold proof and no lattice
witness. -/
def directProofElems (p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)) : ℕ :=
  (X.digestInput p.running.1.slots.light).length +
    (X.digestInput p.running.1.slots.refresh).length + 3 + 26 + DirectClose.elems R p.close

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The bound on a final proof of the direct close**, a term of the instance's sizes
alone. -/
def directProofBound (Ds : CircuitKind → SpotDecider (ZMod q) cp) : ℕ :=
  Circuit.laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t + Circuit.laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t + 3 + 26 +
    R.directCloseElems Ds

/-- **Every accepted final proof of the direct close holds at most `directProofBound` elements
of `ℤ_q`**, for a claim of any number of steps and on any function `O`: the pending lists are
within the cap, and an accepted spot opening has paths of the tree's height. -/
theorem directProofElems_le_of_accepts {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {claim : R.DirectCloseClaim Ds} (h : R.DirectCloseAccepts Ds O claim)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (hp : claim.proof = some p) : R.directProofElems p ≤ R.directProofBound Ds := by
  obtain ⟨hspot, hshort⟩ := ((R.directCloseAccepts_iff O claim).mp h).2 p hp
  have hkind : ∀ kind, DirectClose.kindElems R p.close kind ≤ R.directKindElems Ds kind :=
    fun kind => by
      refine Nat.add_le_add (Nat.mul_le_mul_right _ (hshort kind)) ?_
      cases hacc : p.close.acc kind with
      | none => exact Nat.zero_le _
      | some aW =>
        have hlen := ((run_spotDecideM (R.steps kind) (Ds kind) O aW.1 aW.2).mp
          (hspot kind aW.1 aW.2 hacc)).1
        refine Nat.add_le_add_left (le_of_eq ?_) _
        simp only [hlen, Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  rw [directProofElems, directProofBound, X.length_digestInput, X.length_digestInput]
  exact Nat.add_le_add_left
    (Nat.add_le_add_right (Nat.add_le_add (hkind .light) (hkind .refresh)) _) _

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
