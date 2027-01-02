import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRCalls
import ProtogaLattice.Proofs.IVC.Scheme.Update.Size

/-!
# Variant R: the fixed-sponge calls of the whole deployed final verifier

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).

`claimCheckM_queryBound` (`Proofs.IVC.Scheme.TwoSlotRCalls`) bounds the calls that the deployed
final verifier makes to the certificates' permutation `O`. `RAccepts` also reads DR-008's fixed
sponge `X.sponge`, as functions: the state hash, which absorbs the digests of both lattice
accumulators, each kind's pending chain, the digest of one hash accumulator a kind, and the last
fold's verifier. This module writes every one of those reads but the fold verifier as one
computation whose queries are the sponge's permutation calls, proves that `RAccepts` reads the
sponge through that computation's result and the fold verifier alone, and bounds its calls.

* `Duplex.squeeze_ensures_length`, `Duplex.hash_ensures_length`: a hash squeezes as many
  elements as asked, on every path.
* `SpongeComp`, `digestElemsM`, `run_digestElemsM`, `length_digestInput`,
  `queryBound_digestElemsM`: the digest of a lattice accumulator.
* `stateElemsWith`, `stateElems_eq`, `stateHashM`, `run_stateHashM`, `stateCalls`,
  `queryBound_stateHashM`: the state hash of variant R with both digests.
* `pendM`, `pendChainM`, `run_pendChainM`, `queryBound_pendChainM`: a kind's pending chain.
* `accHashM`, `run_accHashM`, `queryBound_accHashM`: a hash accumulator's digest.
* `Final.read`, `Digests`, `Final.Matches`, `opens_iff_matches`: what `Final.Opens` asks, as a
  predicate of the digests.
* `digestsM`, `run_digestsM`, `digestCalls`, `queryBound_digestsM`: **every digest that the
  deployed final verifier reads, in at most `digestCalls` calls of the fixed sponge**, for a
  final proof whose pending lists are within the cap.
* `rAccepts_iff`, `AcceptsWith`, `rAccepts_iff_with`: **the deployed final verifier reads the
  fixed sponge through `digestsM` and the last fold's verifier alone.**

Not counted here. The last fold's verifier `X.scheme.verify` is a function of the sponge in
this module. `Proofs.IVC.Scheme.TwoSlotRFoldCalls` writes it as a computation, bounds its calls
by `stackStepCalls` and `refreshStepCalls`, and puts it with the digests in one computation. The
statement it absorbs holds the digest of one lattice accumulator. The key `X.ppElems` is a
constant of the parameter set. It is itself a Poseidon2 digest, of the seed, each kind's
constraint system and its layout words (`ppDigest`). `Proofs.IVC.Scheme.TwoSlotRKeyCalls`
counts its calls.
-/

namespace ProtogaLattice.RoK.Duplex

variable {F : Type} [Add F] [Zero F] {r c : ℕ}

omit [Add F] in
/-- A squeeze of `n` elements returns `n` elements, on every path. -/
theorem squeeze_ensures_length :
    ∀ (n : ℕ) (st : DState F r c), (squeeze st n).Ensures fun p => p.1.length = n
  | 0, _ => .pure rfl
  | n + 1, st => by
    rw [squeeze, OracleComp.bind_eq]
    exact (OracleComp.Ensures.of_forall (fun _ => trivial) _).bind fun p _ =>
      OracleComp.Ensures.map ((squeeze_ensures_length n p.2).mono fun ps h => by
        show (p.1 :: ps.1).length = n + 1
        rw [List.length_cons, h])

/-- A hash that squeezes `n` elements returns `n` elements, on every path. -/
theorem hash_ensures_length (root : Fin c → F) (xs : List F) (n : ℕ) :
    (hash root xs n : BlockComp F r c _).Ensures fun out => out.length = n := by
  unfold hash
  rw [OracleComp.bind_eq]
  exact (OracleComp.Ensures.of_forall (fun _ => trivial) _).bind fun st _ =>
    OracleComp.Ensures.map ((squeeze_ensures_length n st).mono fun _ h => h)

end ProtogaLattice.RoK.Duplex

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code

/-- A computation whose queries are the calls of DR-008's fixed sponge's permutation, at rate 12
and capacity 4. -/
abbrev SpongeComp (q : ℕ) : Type → Type :=
  BlockComp (Fin q) Duplex.rate Duplex.capacity

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]

section Lattice

variable (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- **The digest of a lattice accumulator as a computation**: the sponge on the accumulator's
elements at the digest's tag, with the 4 squeezed elements as the state hash absorbs them. -/
def digestElemsM (a : X.shape.Acc) : SpongeComp q (List (Fin q)) :=
  (fun out => Duplex.elemsOfBytes (Duplex.bytesOfElems out)) <$>
    RoK.Duplex.hash (Duplex.rootOf X.digestTag) (X.digestInput a) 4

omit [Fact q.Prime] in
/-- On the fixed sponge the computation returns the elements of `digest`. -/
theorem run_digestElemsM (a : X.shape.Acc) :
    (X.digestElemsM a).run X.sponge.permute = Duplex.elemsOfBytes (X.digest a) :=
  OracleComp.run_map _ _ _

omit [Fact q.Prime] in
/-- Elements written as 8-byte words read back as many elements. -/
theorem length_elems_bytes (out : List (Fin q)) :
    (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems out)).length = out.length := by
  rw [Duplex.elemsOfBytes, List.length_map, List.length_range, Circuit.length_bytesOfElems]
  omega

omit [Fact q.Prime] in
/-- **The digest's sponge absorbs `laneAccLen` elements** for every accumulator. -/
theorem length_digestInput (a : X.shape.Acc) :
    (X.digestInput a).length = Circuit.laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t := by
  rw [digestInput, Duplex.elemsOfBytes, List.length_map, List.length_range,
    LaneCost.accumulator_size, Circuit.laneAccLen,
    show κ * (8 * N) + (ℓ₀ + ℓ₁) * 16 + ℓ₂ * 16 + 16 + s * (N * 16) + 2 * (8 * N) + t * (8 * N) +
      8 * N + 8 * N = 8 * ((κ + 2 + t + 2) * N + 2 * (ℓ₀ + ℓ₁) + 2 * (ℓ₂ + 1 + s * N)) by ring]
  omega

omit [Fact q.Prime] in
/-- The digest of a lattice accumulator calls the sponge's permutation at most
`hashCalls 12 laneAccLen 4` times, and returns 4 elements on every path. -/
theorem queryBound_digestElemsM (a : X.shape.Acc) :
    (X.digestElemsM a).QueryBound
        (RoK.Duplex.hashCalls 12 (Circuit.laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4) ∧
      (X.digestElemsM a).Ensures fun d => d.length = 4 := by
  refine ⟨?_, OracleComp.Ensures.map ((RoK.Duplex.hash_ensures_length (r := Duplex.rate)
    (Duplex.rootOf X.digestTag) (X.digestInput a) 4).mono fun out h => ?_)⟩
  · have h := (RoK.Duplex.queryBound_hash (r := Duplex.rate) (Duplex.rootOf X.digestTag)
      (X.digestInput a) 4).map
      (f := fun out => Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems out))
    rwa [X.length_digestInput] at h
  · show (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems out)).length = 4
    rw [length_elems_bytes, h]

end Lattice

namespace VariantR

variable {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-! ## The pending chain and the accumulator digest -/

/-- The pending hash as a computation. -/
def pendM (o : Option ((Fin 4 → Fin q) × X.Pub)) : SpongeComp q (Fin 4 → Fin q) :=
  Duplex.digestOf <$> RoK.Duplex.hash (Duplex.rootOf R.pendTag) (R.pendInput o) 4

/-- **A kind's pending chain as a computation**: the hash of the empty list, then one hash for
each public input. -/
def pendChainM (l : List X.Pub) : SpongeComp q (Fin 4 → Fin q) :=
  (R.pendM none).bind fun d => l.foldlM (fun d x => R.pendM (some (d, x))) d

/-- On the fixed sponge the computation returns the list's pending digest. -/
theorem run_pendChainM (l : List X.Pub) :
    (R.pendChainM l).run X.sponge.permute = chainDigest R.pendHash l := by
  simp only [pendChainM, pendM, OracleComp.run_bind, OracleComp.run_foldlM, OracleComp.run_map]
  rfl

/-- A pending hash calls the sponge's permutation at most `hashCalls 12 (1 + 4 + 2w) 4`
times. -/
theorem queryBound_pendM (o : Option ((Fin 4 → Fin q) × X.Pub)) :
    (R.pendM o).QueryBound (RoK.Duplex.hashCalls 12 (1 + 4 + (X.w + X.w)) 4) := by
  have h := (RoK.Duplex.queryBound_hash (r := Duplex.rate) (Duplex.rootOf R.pendTag)
    (R.pendInput o) 4).map (f := Duplex.digestOf)
  rwa [R.length_pendInput] at h

/-- **A pending chain of `n` public inputs calls the sponge's permutation at most
`(n + 1) · hashCalls 12 (1 + 4 + 2w) 4` times.** -/
theorem queryBound_pendChainM (l : List X.Pub) :
    (R.pendChainM l).QueryBound
      ((l.length + 1) * RoK.Duplex.hashCalls 12 (1 + 4 + (X.w + X.w)) 4) := by
  have hfold : ∀ (l : List X.Pub) (d : Fin 4 → Fin q),
      (l.foldlM (fun d x => R.pendM (some (d, x))) d).QueryBound
        (l.length * RoK.Duplex.hashCalls 12 (1 + 4 + (X.w + X.w)) 4) := by
    intro l
    induction l with
    | nil => exact fun d => .pure _ _
    | cons x l ih =>
      intro d
      rw [List.foldlM_cons, OracleComp.bind_eq, List.length_cons, Nat.succ_mul, Nat.add_comm]
      exact (R.queryBound_pendM _).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
        fun d' _ => ih d'
  rw [Nat.succ_mul, Nat.add_comm]
  exact (R.queryBound_pendM none).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    fun d _ => hfold l d

/-- **The digest of a kind's hash accumulator as a computation.** -/
def accHashM (kind : CircuitKind) (a : R.Acc kind) : SpongeComp q (Fin 4 → Fin q) :=
  Duplex.digestOf <$> RoK.Duplex.hash (Duplex.rootOf (R.accTag kind)) (R.accInput kind a) 4

/-- On the fixed sponge the computation returns the accumulator's digest. -/
theorem run_accHashM (kind : CircuitKind) (a : R.Acc kind) :
    (R.accHashM kind a).run X.sponge.permute = R.accHash kind a :=
  OracleComp.run_map _ _ _

/-- The digest of a kind's hash accumulator calls the sponge's permutation at most
`hashCalls 12 accLen 4` times. -/
theorem queryBound_accHashM (kind : CircuitKind) (a : R.Acc kind) :
    (R.accHashM kind a).QueryBound (RoK.Duplex.hashCalls 12 (R.steps kind).accLen 4) := by
  have h := (RoK.Duplex.queryBound_hash (r := Duplex.rate) (Duplex.rootOf (R.accTag kind))
    (R.accInput kind a) 4).map (f := Duplex.digestOf)
  rwa [R.length_accInput] at h

/-! ## The state hash -/

/-- The state hash's input with the elements `dl` and `dr` in the places of the two lattice
accumulators' digests. -/
def stateElemsWith (h : HashInput R.types) (dl dr : List (Fin q)) : List (Fin q) :=
  List.ofFn h.key.light ++ List.ofFn h.key.refresh ++ [Fin.ofNat q h.iteration] ++
    List.ofFn h.z0 ++ List.ofFn h.current ++ dl ++ dr ++
    [kindElem h.running.1.schedule.previous, Fin.ofNat q h.running.1.schedule.depths.light,
      Fin.ofNat q h.running.1.schedule.depths.refresh] ++
    List.ofFn h.running.2.pend.light ++ List.ofFn h.running.2.pend.refresh ++
    haccElems h.running.2.hacc.light ++ haccElems h.running.2.hacc.refresh ++
    List.ofFn h.running.2.exp.light ++ List.ofFn h.running.2.exp.refresh

/-- The state hash's input is `stateElemsWith` at the two lattice accumulators' digests. -/
theorem stateElems_eq (h : HashInput R.types) :
    R.stateElems h = R.stateElemsWith h
      (Duplex.elemsOfBytes (X.digest h.running.1.slots.light))
      (Duplex.elemsOfBytes (X.digest h.running.1.slots.refresh)) :=
  rfl

/-- With 4 elements for each digest the state hash absorbs `35 + 2 zw + 26` elements. -/
theorem length_stateElemsWith (h : HashInput R.types) {dl dr : List (Fin q)}
    (hl : dl.length = 4) (hr : dr.length = 4) :
    (R.stateElemsWith h dl dr).length = 4 + 4 + 1 + X.zw + X.zw + 4 + 4 + 3 + 26 := by
  simp only [stateElemsWith, List.length_append, List.length_ofFn, length_haccElems,
    List.length_cons, List.length_nil, hl, hr]

/-- **The state hash of variant R as a computation**: the digests of both lattice accumulators,
then the sponge on the state's elements at the state's tag. -/
def stateHashM (h : HashInput R.types) : SpongeComp q (Fin X.w → Fin q) :=
  (X.digestElemsM h.running.1.slots.light).bind fun dl =>
    (X.digestElemsM h.running.1.slots.refresh).bind fun dr =>
      (fun (out : List (Fin q)) (j : Fin X.w) => out.getD j.val 0) <$>
        RoK.Duplex.hash (Duplex.rootOf R.stateTag) (R.stateElemsWith h dl dr) X.w

/-- On the fixed sponge the computation returns the state hash. -/
theorem run_stateHashM (h : HashInput R.types) :
    (R.stateHashM h).run X.sponge.permute = R.stateHash h := by
  rw [stateHashM, OracleComp.run_bind, OracleComp.run_bind, X.run_digestElemsM,
    X.run_digestElemsM, ← R.stateElems_eq]
  exact OracleComp.run_map _ _ _

/-- The fixed-sponge calls of the state hash of variant R: two digests of lattice accumulators
and the hash of the state's elements. -/
def stateCalls (_ : X.VariantR K cp ν lam l₂ sp tq ρ) : ℕ :=
  RoK.Duplex.hashCalls 12 (Circuit.laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4 +
    (RoK.Duplex.hashCalls 12 (Circuit.laneAccLen N κ ℓ₀ ℓ₁ s ℓ₂ t) 4 +
      RoK.Duplex.hashCalls 12 (4 + 4 + 1 + X.zw + X.zw + 4 + 4 + 3 + 26) X.w)

/-- **The state hash of variant R calls the sponge's permutation at most `stateCalls` times.** -/
theorem queryBound_stateHashM (h : HashInput R.types) :
    (R.stateHashM h).QueryBound R.stateCalls :=
  (X.queryBound_digestElemsM _).1.bind (X.queryBound_digestElemsM _).2 fun dl hl =>
    (X.queryBound_digestElemsM _).1.bind (X.queryBound_digestElemsM _).2 fun dr hr => by
      have h' := (RoK.Duplex.queryBound_hash (r := Duplex.rate) (Duplex.rootOf R.stateTag)
        (R.stateElemsWith h dl dr) X.w).map
        (f := fun (out : List (Fin q)) (j : Fin X.w) => out.getD j.val 0)
      rwa [R.length_stateElemsWith h hl hr] at h'

/-! ## Every digest of the final verifier -/

/-- The hash accumulator of a kind whose digest the final verifier compares with the state's:
the tail certificate's old one, or with no tail certificate the one that the decider reads. -/
def Final.read (f : R.Final) (kind : CircuitKind) : Option (R.Acc kind) :=
  match f.tail kind with
  | some C => some (R.certOld C)
  | none => (f.last kind).map Prod.fst

/-- **The digests that the deployed final verifier computes**: the state hash, each kind's
pending digest, and the digest of the hash accumulator that it reads for each kind, if any. -/
structure Digests (_ : X.VariantR K cp ν lam l₂ sp tq ρ) where
  state : Fin X.w → Fin q
  pend : CircuitKind → Fin 4 → Fin q
  acc : CircuitKind → Option (Fin 4 → Fin q)

/-- **What `Final.Opens` asks, as a predicate of the computed digests** `D`: each kind's pending
digest is the state's; a kind with an accumulator digest in the state has that digest computed;
a kind with a tail certificate has every public input of `tailInputs` among the certificate's
and its decider reads the certificate's new accumulator; and a kind with no tail certificate has
no public input in `tailInputs`. It reads no sponge. -/
structure Final.Matches (f : R.Final) (U : Running X.shape.Acc × RState q)
    (u : Fresh X.shape.Inst) (D : R.Digests) : Prop where
  pending : ∀ kind, D.pend kind = U.2.pend.get kind
  acc : ∀ kind d, U.2.hacc.get kind = some d → D.acc kind = some d
  tail : ∀ kind C, f.tail kind = some C →
    (∀ x ∈ R.tailInputs U u f kind, x ∈ R.certInputs C) ∧ ∃ W, f.last kind = some (R.certNew C, W)
  bare : ∀ kind, f.tail kind = none → R.tailInputs U u f kind = []

/-- **`Final.Opens` is `Final.Matches` at the digests of the final proof**: each kind's pending
digest and the digest of the accumulator that `Final.read` names. -/
theorem opens_iff_matches (f : R.Final) (U : Running X.shape.Acc × RState q)
    (u : Fresh X.shape.Inst) (st : Fin X.w → Fin q) :
    f.Opens R U u ↔
      f.Matches R U u ⟨st, fun kind => chainDigest R.pendHash (f.pending kind),
        fun kind => (f.read R kind).map (R.accHash kind)⟩ := by
  constructor
  · intro h
    refine ⟨h.pending, fun kind d hd => ?_, fun kind C hC => ⟨(h.tail kind C hC).1,
      (h.tail kind C hC).2.2⟩, fun kind hk => (h.bare kind hk).1⟩
    show ((f.read R kind).map (R.accHash kind)) = some d
    cases hk : f.tail kind with
    | some C => rw [Final.read, hk, Option.map_some, (h.tail kind C hk).2.1 d hd]
    | none =>
      obtain ⟨a, W, hlast, ha⟩ := (h.bare kind hk).2 d hd
      rw [Final.read, hk, hlast, Option.map_some, Option.map_some, ha]
  · intro h
    refine ⟨h.pending, fun kind C hC => ⟨(h.tail kind C hC).1, fun d hd => ?_,
      (h.tail kind C hC).2⟩, fun kind hk => ⟨h.bare kind hk, fun d hd => ?_⟩⟩
    · have hacc : ((f.read R kind).map (R.accHash kind)) = some d := h.acc kind d hd
      rw [Final.read, hC, Option.map_some] at hacc
      exact Option.some.inj hacc
    · have hacc : ((f.read R kind).map (R.accHash kind)) = some d := h.acc kind d hd
      rw [Final.read, hk] at hacc
      obtain ⟨a, ha, rfl⟩ := Option.map_eq_some_iff.mp hacc
      obtain ⟨aW, haW, rfl⟩ := Option.map_eq_some_iff.mp ha
      exact ⟨aW.1, aW.2, haW, rfl⟩

/-- The digest of the accumulator that the final verifier reads for a kind, if any, as a
computation. -/
def readM (f : R.Final) (kind : CircuitKind) : SpongeComp q (Option (Fin 4 → Fin q)) :=
  match f.read R kind with
  | some a => some <$> R.accHashM kind a
  | none => .pure none

theorem run_readM (f : R.Final) (kind : CircuitKind) :
    (R.readM f kind).run X.sponge.permute = (f.read R kind).map (R.accHash kind) := by
  unfold readM
  cases f.read R kind with
  | none => rfl
  | some a => exact (OracleComp.run_map _ _ _).trans (congrArg some (R.run_accHashM kind a))

theorem queryBound_readM (f : R.Final) (kind : CircuitKind) :
    (R.readM f kind).QueryBound (RoK.Duplex.hashCalls 12 (R.steps kind).accLen 4) := by
  unfold readM
  cases f.read R kind with
  | none => exact .pure _ _
  | some a => exact (R.queryBound_accHashM kind a).map

/-- **Every digest that the deployed final verifier computes, as one computation on the fixed
sponge**: the state hash with both lattice accumulators' digests, the light and the refresh
kind's pending chains, and the digest of the hash accumulator read for each kind. -/
def digestsM (h : HashInput R.types) (f : R.Final) : SpongeComp q R.Digests :=
  (R.stateHashM h).bind fun st =>
    (R.pendChainM (f.pending .light)).bind fun pl =>
      (R.pendChainM (f.pending .refresh)).bind fun pr =>
        (R.readM f .light).bind fun al =>
          (R.readM f .refresh).bind fun ar =>
            .pure ⟨st, fun kind => match kind with | .light => pl | .refresh => pr,
              fun kind => match kind with | .light => al | .refresh => ar⟩

/-- **On the fixed sponge the computation returns the digests that `RAccepts` reads**: the state
hash, each kind's pending digest and the digest of each kind's accumulator. -/
theorem run_digestsM (h : HashInput R.types) (f : R.Final) :
    (R.digestsM h f).run X.sponge.permute =
      ⟨R.stateHash h, fun kind => chainDigest R.pendHash (f.pending kind),
        fun kind => (f.read R kind).map (R.accHash kind)⟩ := by
  simp only [digestsM, OracleComp.run_bind, OracleComp.run_pure', R.run_stateHashM,
    R.run_pendChainM, R.run_readM]
  congr 1 <;> funext kind <;> cases kind <;> rfl

/-- **The fixed-sponge calls of the deployed final verifier's digests**: the state hash with two
lattice digests, a pending chain of at most `cap` public inputs for each kind, and one hash
accumulator's digest for each kind. A term of the instance's sizes alone. -/
def digestCalls : ℕ :=
  R.stateCalls +
    ((X.cap + 1) * RoK.Duplex.hashCalls 12 (1 + 4 + (X.w + X.w)) 4 +
      ((X.cap + 1) * RoK.Duplex.hashCalls 12 (1 + 4 + (X.w + X.w)) 4 +
        (RoK.Duplex.hashCalls 12 (R.steps .light).accLen 4 +
          (RoK.Duplex.hashCalls 12 (R.steps .refresh).accLen 4 + 0))))

/-- **The digests of a final proof within the cap take at most `digestCalls` calls of the fixed
sponge's permutation**, on every input and every answer of the permutation. -/
theorem queryBound_digestsM (h : HashInput R.types) {f : R.Final} (hf : f.Short R) :
    (R.digestsM h f).QueryBound R.digestCalls := by
  have triv : ∀ {α : Type} (A : SpongeComp q α), A.Ensures fun _ => True := fun A =>
    OracleComp.Ensures.of_forall (fun _ => trivial) A
  have pend : ∀ kind, (R.pendChainM (f.pending kind)).QueryBound
      ((X.cap + 1) * RoK.Duplex.hashCalls 12 (1 + 4 + (X.w + X.w)) 4) := fun kind =>
    (R.queryBound_pendChainM _).mono (Nat.mul_le_mul_right _ (Nat.succ_le_succ (hf kind)))
  exact (R.queryBound_stateHashM h).bind (triv _) fun _ _ =>
    (pend .light).bind (triv _) fun _ _ =>
      (pend .refresh).bind (triv _) fun _ _ =>
        (R.queryBound_readM f .light).bind (triv _) fun _ _ =>
          (R.queryBound_readM f .refresh).bind (triv _) fun _ _ => .pure _ 0

variable [Fact (NonSquare q r)] [NeZero N]

/-- **The deployed final verifier reads the fixed sponge through `digestsM` and the last fold's
verifier alone.** `RAccepts` holds on `O` of a claim with no proof exactly when the claim is of
no step, and of a claim with a proof exactly when, with `D` the result of `digestsM` on the
fixed sponge: the claim has a step, the fresh instance carries `D.state`, the last fold's
verifier accepts into a running instance that passes the lattice final check, the certificate
calls accept on `O`, the final proof matches `D` (`Final.Matches`), its pending lists are
within the cap, and the claim has fewer than `q` steps. -/
theorem rAccepts_iff (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    R.RAccepts O claim ↔
      match claim.proof with
      | none => claim.steps = 0 ∧ claim.zn = claim.z0 ∧ claim.steps < q
      | some p =>
        0 < claim.steps ∧
          R.scheme.out p.fresh = ((R.digestsM ⟨R.scheme.key, claim.steps, claim.z0, claim.zn,
            p.running⟩ p.decider.2).run X.sponge.permute).state ∧
          (∃ U, R.scheme.verify R.scheme.key (claim.steps - 1) p.running p.fresh p.proof =
            some U ∧ X.finalCheck claim.steps U.1 p.decider.1) ∧
          (R.finalCheckM p.decider.2).run O = true ∧
          p.decider.2.Matches R p.running p.fresh ((R.digestsM ⟨R.scheme.key, claim.steps,
            claim.z0, claim.zn, p.running⟩ p.decider.2).run X.sponge.permute) ∧
          p.decider.2.Short R ∧ claim.steps < q := by
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · simp only [RAccepts, IVC.Scheme.Accepts, claimCheckM, OracleComp.run_pure', reduceCtorEq,
      false_implies, implies_true, true_and]
    tauto
  · simp only [RAccepts, IVC.Scheme.Accepts, claimCheckM, Option.some.injEq, forall_eq',
      R.run_digestsM, R.scheme_hash, ← R.opens_iff_matches]
    tauto

/-- **The deployed final verifier on a claim with the proof `p`, given the digests `D`.** It
reads the fixed sponge in the last fold's verifier alone: the claim has a step, the fresh
instance carries `D.state`, the last fold's verifier accepts into a running instance that passes
the lattice final check, the certificate calls accept on `O`, the final proof matches `D`, its
pending lists are within the cap, and the claim has fewer than `q` steps. -/
def AcceptsWith (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final))
    (p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)) (D : R.Digests) : Prop :=
  0 < claim.steps ∧ R.scheme.out p.fresh = D.state ∧
    (∃ U, R.scheme.verify R.scheme.key (claim.steps - 1) p.running p.fresh p.proof = some U ∧
      X.finalCheck claim.steps U.1 p.decider.1) ∧
    (R.finalCheckM p.decider.2).run O = true ∧ p.decider.2.Matches R p.running p.fresh D ∧
    p.decider.2.Short R ∧ claim.steps < q

/-- **On a claim with a proof, the deployed final verifier is `AcceptsWith` at the digests that
`digestsM` returns on the fixed sponge.** -/
theorem rAccepts_iff_with (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    {claim : Claim R.types (Slots X.shape.AccWitness × R.Final)}
    {p : FinalProof R.types (Slots X.shape.AccWitness × R.Final)} (hp : claim.proof = some p) :
    R.RAccepts O claim ↔ R.AcceptsWith O claim p
      ((R.digestsM ⟨R.scheme.key, claim.steps, claim.z0, claim.zn, p.running⟩
        p.decider.2).run X.sponge.permute) := by
  have h := R.rAccepts_iff O claim
  rw [hp] at h
  exact h

end VariantR

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
