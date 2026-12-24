import ProtogaLattice.Spec.IVC.Scheme.TwoSlotIdealAbstract
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotHonestLog
import ProtogaLattice.Spec.Folding.TwoSlot.SchedulePending

/-!
# Variant R of the two-slot IVC: the state, the hashes, the transitions and the final verifiers

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". Paper: ePrint 2023/1646, Section 6.3, Construction 6.8, for the ideal final
verifier. Specification only: no circuit and no soundness statement.

Variant R keeps the lattice part of the two-slot scheme (`Spec.IVC.Scheme.TwoSlotV1`) and adds a
side state to the running instance. For each circuit kind the side state holds a digest of the
public inputs of that kind's fresh instances that no certificate holds yet, the digest of that
kind's hash accumulator once it has one, and a digest of the certificates exported so far. The
kind of the circuit that made the fresh instance next to fold is the schedule's `previous`,
which the running instance already holds. The fold verifier updates the side state, and the
state hash absorbs it.

One scheme serves the deployed and the ideal reading. `VariantR.exporting` says whether a
refresh fold puts its certificate into the export digest. The deployed final verifier
`RAccepts` reads no export. The ideal final verifier `IdealAccepts` opens the export digests
and checks every exported certificate on the permutation.

## The three digests

Each is 4 elements squeezed by DR-008's sponge `Duplex.hash` at its own tag, so two different
inputs with one digest are a `Duplex.HashCollision`.

| digest | tag's label | absorbed elements | count |
| --- | --- | --- | --- |
| pending (`pendHash`) | `ivc/pending` | a flag, the digest before, the public input; all zero for the empty list | `1 + 4 + 2w` |
| accumulator (`accHash`) | `ivc/accumulator` | the root and the claim `α, µ, τ, x, η` | `CompiledStep.accLen` |
| export (`expHash`) | `ivc/export` | a flag, the kind, the digest before, the statement, the new accumulator, the proof | `2 + 4 + CompiledStep.entryLen` on a proof whose paths have the trees' heights |

The digest of an empty list is the hash of the flag `0`, never a free constant. The flag is
needed: the sponge adds absorbed elements into its rate, so without it the empty input and an
input of zeros would have one hash.

* `Types.extend`, `HashInput.base`, `Scheme.Extension`, `Scheme.extend`: a scheme of
  Construction 2 with a side state in the running instance and a side part in the fold proof.
* `RState`, `VariantR`: the side state, and the parameters of variant R over a two-slot IVC.
* `CompiledStep.encIndex`, `encStep`, `encPath`, `encOpen`, `encAcc`, `encProof`, `encEntry`,
  `accLen`, `openLen`, `certProofLen`, `entryLen`: a certificate as field elements, with the lengths.
* `flagElem`, `digestOf`, `pendInput`, `pendTag`, `pendHash`, `accInput`, `accTag`, `accHash`,
  `expInput`, `expTag`, `expHash`: the three hashes.
* `haccElems`, `stateElems`, `stateTag`, `stateHash`: the state hash of variant R.
* `pub`, `outOf`, `certInputs`, `certOld`, `certNew`: a fresh instance's public input, its output
  state, and a certificate's public inputs, old accumulator and new accumulator.
* `next`, `extension`, `types`, `scheme`: **the fold verifier's update of the side state**, and
  variant R as a scheme of Construction 2.
* `Appends`, `RefreshChecks`, `Refreshes`, `Binds`: what a light and a refresh step bind.
* `InRange`, `SpongeCollision`: collisions between hash inputs in range.
* `Layout`, `Verified`, `StepSound`, `StepRanged`, `StepComplete`: what the scheme asks of each
  step circuit.
* `Final`, `tailInputs`, `Final.Opens`, `CompiledStep.tailCheckM`, `finalCheckM`, `claimCheckM`,
  `RAccepts`: **the deployed final verifier**.
* `IdealFinal`, `Final.withExports`, `withExports`, `idealCheckM`, `idealClaimCheckM`,
  `IdealFinal.Opens`, `IdealAccepts`: **the ideal final verifier**, and a deployed final proof
  with the exported certificates as an ideal one.
* `Certifier`, `startAcc`, `Certifier.Correct`, `Book`, `family`, `entryOf`, `Book.certify`,
  `ProverState`, `commit`, `first`, `fold`, `latticeFold`, `advance`, `run`, `tailSet`, `final`,
  `prove`, `proveIdeal`: **the honest prover**, with what it carries between steps.
-/

namespace ProtogaLattice.Protocols.IVC

variable {T : Types} {E Q : Type}

/-- The types of a scheme whose running instance also holds a side state of type `E` and whose
fold proof also holds a part of type `Q`. -/
abbrev Types.extend (T : Types) (E Q : Type) : Types where
  Key := T.Key
  Digest := T.Digest
  State := T.State
  Witness := T.Witness
  Running := T.Running × E
  Fresh := T.Fresh
  Proof := T.Proof × Q
  RunningWitness := T.RunningWitness
  FreshWitness := T.FreshWitness
  Break := T.Break

/-- A hash input of an extended scheme without the side state. -/
def HashInput.base (h : HashInput (T.extend E Q)) : HashInput T :=
  ⟨h.key, h.iteration, h.z0, h.current, h.running.1⟩

/-- A side state for a scheme: its initial value, its update at a fold from the running
instance, the side state, the fresh instance and the proof's side part, the state hash on
inputs with the side state, and equality of those inputs. The update is total: a fold is
accepted or not by the scheme it extends. -/
structure Scheme.Extension (T : Types) (E Q : Type) where
  init : E
  next : T.Running → E → T.Fresh → Q → E
  hash : HashInput (T.extend E Q) → T.Digest
  decEq : DecidableEq (HashInput (T.extend E Q))

/-- **A scheme with a side state.** `NIFS.V` is the scheme's on the instances and the proof's
first part, and the side state moves by `x.next`. The state hash is `x.hash`, which reads the
side state. -/
def Scheme.extend (S : Scheme T) (x : Scheme.Extension T E Q) : Scheme (T.extend E Q) where
  key := S.key
  verify key n U u π := (S.verify key n U.1 u π.1).map fun U' => (U', x.next U.1 U.2 u π.2)
  default := (S.default, x.init)
  step := S.step
  valid := S.valid
  hash := x.hash
  out := S.out
  decEq := x.decEq

end ProtogaLattice.Protocols.IVC

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- A child's index among `a` as `a` elements: `1` at the index and `0` elsewhere. -/
def encIndex {a : ℕ} (i : Fin a) : List F :=
  List.ofFn fun j : Fin a => if j = i then (1 : F) else 0

/-- A step of an authentication path as elements: the child's index, then the children's
digests. -/
def encStep (T : SpongeTree F c) (st : HashTree.Step T.Digest T.arity) : List F :=
  encIndex st.1 ++ (List.ofFn st.2).flatMap List.ofFn

/-- An authentication path as elements, step by step. -/
def encPath (T : SpongeTree F c) (path : List (HashTree.Step T.Digest T.arity)) : List F :=
  path.flatMap (encStep T)

/-- An opened row with its authentication path as elements. -/
def encOpen (T : SpongeTree F c) (o : T.Leaf × List (HashTree.Step T.Digest T.arity)) : List F :=
  List.ofFn o.1 ++ encPath T o.2

/-- An accumulator's instance as elements: the root, then the claim. -/
def encAcc (a : AccInstance Z.acc.Digest K m κ ν) : List F :=
  List.ofFn a.root ++ Z.encClaim a.claim

/-- A proof as elements: the fresh targets, the first sum-check's rounds, `ν₀`, the second
sum-check's rounds, the openings of the fresh tree and the openings of the old accumulators'
trees. -/
def encProof (π : Z.Proof) : List F :=
  Z.encVec π.μs ++ (List.ofFn π.first).flatMap Z.encVec ++ Z.encK π.ν₀ ++
    (List.ofFn π.second).flatMap Z.encVec ++ (List.ofFn π.freshOpen).flatMap (encOpen Z.fresh) ++
    (List.ofFn π.oldOpen).flatMap fun row => (List.ofFn row).flatMap (encOpen Z.acc)

/-- **A certificate as elements**: the statement, the new accumulator and the proof. -/
def encEntry (C : Z.Entry) : List F :=
  Z.encStatement C.1 ++ Z.encAcc C.2.1 ++ Z.encProof C.2.2

/-- The number of elements of an accumulator's instance. -/
def accLen : ℕ :=
  Z.acc.digest + (ν + 1 + m + κ + 1) * Z.acc.width

/-- The number of elements of an opened row of the tree `T` with a path of `h` steps. -/
def openLen (T : SpongeTree F c) (h : ℕ) : ℕ :=
  T.width + h * (T.arity + T.arity * T.digest)

/-- The number of elements of a proof whose paths have the trees' heights. -/
def certProofLen : ℕ :=
  Z.fresh.width * Z.acc.width + lam * ((Z.step.roundDegree + 1) * Z.acc.width) + Z.acc.width +
    ν * (3 * Z.acc.width) + t * openLen Z.fresh Z.freshHeight +
    t * (l₂ * openLen Z.acc Z.accHeight)

/-- The number of elements of a certificate whose proof's paths have the trees' heights. -/
def entryLen : ℕ :=
  Z.fresh.width * κ + Z.fresh.digest + l₂ * Z.accLen + Z.accLen + Z.certProofLen

section Check

variable [DecidableEq F]

/-- The calls of a final verifier for one kind: the compiled verifier on the tail certificate
if there is one, and the decider on the accumulator it reads if there is one. -/
noncomputable def tailCheckM (tail : Option Z.Entry)
    (last : Option (AccInstance Z.acc.Digest K m κ ν × AccWitness K k ν)) :
    BlockComp F r c Bool :=
  (match tail with
    | some C => Z.verify C.1 C.2.1 C.2.2
    | none => .pure true).bind fun b =>
    (match last with
      | some aW => Z.decideM aW.1 aW.2
      | none => .pure true).bind fun d => .pure (b && d)

end Check

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.Duplex

variable {q : ℕ} [NeZero q]

/-- The first 4 elements of a list as a digest, zero past its end. -/
def digestOf (l : List (Fin q)) : Fin 4 → Fin q :=
  fun j => l.getD j.val 0

/-- The element of a flag: `0` for false and `1` for true. -/
def flagElem (b : Bool) : Fin q :=
  Fin.ofNat q (if b then 1 else 0)

end ProtogaLattice.Exec.Duplex

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code
open scoped Matrix

/-- **The side state of variant R**: for each circuit kind the digest of the pending public
inputs, the digest of the hash accumulator if the kind has one, and the digest of the exported
certificates. -/
structure RState (q : ℕ) where
  pend : Slots (Fin 4 → Fin q)
  hacc : Slots (Option (Fin 4 → Fin q))
  exp : Slots (Fin 4 → Fin q)
  deriving DecidableEq

namespace LaneTwoSlotIVC

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]

/-- **The parameters of variant R** over a two-slot IVC: the compiled accumulation step of each
circuit kind, a first old place in a statement, and whether a refresh fold exports its
certificate. With `exporting` the scheme is the ideal one. Without it no fold changes the export
digests, and the scheme is the deployed one, whose refresh circuit runs the compiled verifier
itself. -/
structure VariantR (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (K : Type) [Field K]
    [Algebra (ZMod q) K] (cp ν lam l₂ sp tq ρ : ℕ) where
  steps : X.StepCompilers K cp ν lam l₂ sp tq ρ
  old : 0 < l₂
  exporting : Bool

/-- A step circuit's public input as the compiled step reads it: `2w` elements of `ℤ_q`, the
input state hash and then the output state hash. -/
abbrev Pub (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : Type :=
  Fin (X.w + X.w) → ZMod q

namespace VariantR

variable {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
  [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- A hash accumulator's instance of a kind. -/
abbrev Acc (kind : CircuitKind) : Type :=
  AccInstance (R.steps kind).acc.Digest K (ℓ₀ + ℓ₁) (X.w + X.w) ν

/-- A hash accumulator's witness: the word and the message. -/
abbrev Word (_ : X.VariantR K cp ν lam l₂ sp tq ρ) : Type :=
  AccWitness K (2 ^ ℓz) ν

/-- A certificate of a kind: a statement, a new accumulator and a proof of that kind's compiled
step. -/
abbrev Cert (kind : CircuitKind) : Type :=
  (R.steps kind).Entry

/-- The certificates that a fold proof carries, one a kind. A refresh fold reads the one of the
kind it refreshes, and a light fold reads none. -/
abbrev Certs : Type :=
  ∀ kind, R.Cert kind

/-- The blank certificate of each kind, which a light fold carries. -/
def blankCerts : R.Certs :=
  fun kind => (R.steps kind).blankEntry

/-- The public inputs that a certificate accumulates, in order. -/
def certInputs {kind : CircuitKind} (C : R.Cert kind) : List X.Pub :=
  List.ofFn C.1.xs

/-- The accumulator that a certificate folds: the statement's first old one. -/
def certOld {kind : CircuitKind} (C : R.Cert kind) : R.Acc kind :=
  C.1.olds ⟨0, R.old⟩

/-- The accumulator that a certificate writes. -/
def certNew {kind : CircuitKind} (C : R.Cert kind) : R.Acc kind :=
  C.2.1

/-! ## The three hashes -/

/-- The pending hash's input, `1 + 4 + 2w` elements: for the empty list all zero, and otherwise
the flag `1`, the digest of the list before and the appended public input. -/
def pendInput (_ : X.VariantR K cp ν lam l₂ sp tq ρ) :
    Option ((Fin 4 → Fin q) × X.Pub) → List (Fin q)
  | none => Duplex.flagElem false :: List.replicate (4 + (X.w + X.w)) 0
  | some (d, x) => Duplex.flagElem true :: (List.ofFn d ++ List.ofFn fun j => ofZ (x j))

/-- The pending hash's I/O pattern. -/
def pendPattern (w : ℕ) : List Op :=
  [Duplex.absorbPattern "ivc/pending" (1 + 4 + (w + w)), Duplex.squeezePattern "ivc/digest" kindF 4]

/-- The pending hash's tag, under DR-018's domain. -/
def pendTag (_ : X.VariantR K cp ν lam l₂ sp tq ρ) : Fin q × Fin q :=
  Duplex.tag (q := q) StackIVC.ivcDomainLabel X.params (pendPattern X.w)

/-- **The pending hash**: the digest of the empty list at `none`, and at `some (d, x)` the digest
of a list with digest `d` after the public input `x` is appended. The digest of a list is
`chainDigest R.pendHash`. -/
def pendHash (o : Option ((Fin 4 → Fin q) × X.Pub)) : Fin 4 → Fin q :=
  Duplex.digestOf (Duplex.hash X.sponge R.pendTag (R.pendInput o) 4)

/-- The accumulator hash's input for a kind: the root and the claim, `accLen` elements. -/
def accInput (kind : CircuitKind) (a : R.Acc kind) : List (Fin q) :=
  ((R.steps kind).encAcc a).map ofZ

/-- The accumulator hash's I/O pattern on `n` elements. -/
def accPattern (n : ℕ) : List Op :=
  [Duplex.absorbPattern "ivc/accumulator" n, Duplex.squeezePattern "ivc/digest" kindF 4]

/-- The accumulator hash's tag for a kind, under DR-018's domain. -/
def accTag (kind : CircuitKind) : Fin q × Fin q :=
  Duplex.tag (q := q) StackIVC.ivcDomainLabel X.params (accPattern (R.steps kind).accLen)

/-- **The accumulator hash** of a kind: the digest of a hash accumulator's instance. -/
def accHash (kind : CircuitKind) (a : R.Acc kind) : Fin 4 → Fin q :=
  Duplex.digestOf (Duplex.hash X.sponge (R.accTag kind) (R.accInput kind a) 4)

/-- The export hash's input for a kind: for the empty list the flag `0` and the kind, and
otherwise the flag `1`, the kind, the digest of the list before and the appended certificate. -/
def expInput (kind : CircuitKind) : Option ((Fin 4 → Fin q) × R.Cert kind) → List (Fin q)
  | none => [Duplex.flagElem false, kindElem kind]
  | some (d, C) =>
    Duplex.flagElem true :: kindElem kind :: (List.ofFn d ++ ((R.steps kind).encEntry C).map ofZ)

/-- The export hash's I/O pattern on `n` elements. -/
def expPattern (n : ℕ) : List Op :=
  [Duplex.absorbPattern "ivc/export" n, Duplex.squeezePattern "ivc/digest" kindF 4]

/-- The export hash's tag for a kind, under DR-018's domain, at the length of a certificate
whose proof's paths have the trees' heights. -/
def expTag (kind : CircuitKind) : Fin q × Fin q :=
  Duplex.tag (q := q) StackIVC.ivcDomainLabel X.params
    (expPattern (2 + 4 + (R.steps kind).entryLen))

/-- **The export hash** of a kind: the digest of the empty list at `none`, and at `some (d, C)`
the digest of a list with digest `d` after the certificate `C` is appended. It absorbs the kind,
the statement, the new accumulator and the proof. -/
def expHash (kind : CircuitKind) (o : Option ((Fin 4 → Fin q) × R.Cert kind)) : Fin 4 → Fin q :=
  Duplex.digestOf (Duplex.hash X.sponge (R.expTag kind) (R.expInput kind o) 4)

/-! ## The state hash -/

/-- An accumulator digest that may be absent as 5 elements: all zero when absent, and otherwise
the flag `1` and the digest. -/
def haccElems : Option (Fin 4 → Fin q) → List (Fin q)
  | none => Duplex.flagElem false :: List.replicate 4 0
  | some d => Duplex.flagElem true :: List.ofFn d

/-- The scheme's types: a running instance is the two-slot one with the side state, and a fold
proof is the two-slot one with a certificate for each kind. -/
abbrev types : Types :=
  X.types.extend (RState q) R.Certs

variable [Fact (NonSquare q r)] [NeZero N]

/-- **The state hash's input in variant R**: the two-slot scheme's elements, then each kind's
pending digest, each kind's accumulator digest with its flag, and each kind's export digest. -/
def stateElems (h : HashInput R.types) : List (Fin q) :=
  X.stateElems h.base ++ List.ofFn h.running.2.pend.light ++ List.ofFn h.running.2.pend.refresh ++
    haccElems h.running.2.hacc.light ++ haccElems h.running.2.hacc.refresh ++
    List.ofFn h.running.2.exp.light ++ List.ofFn h.running.2.exp.refresh

/-- The state hash's I/O pattern in variant R: the two-slot scheme's elements and the 26 of the
side state, then `w` elements. -/
def statePattern (zw w : ℕ) : List Op :=
  [Duplex.absorbPattern "ivc/state" (4 + 4 + 1 + (zw + zw) + (4 + 4) + 3 + 26),
    Duplex.squeezePattern "ivc/digest" kindF w]

/-- The state hash's tag in variant R, under DR-018's domain. -/
def stateTag (_ : X.VariantR K cp ν lam l₂ sp tq ρ) : Fin q × Fin q :=
  Duplex.tag (q := q) StackIVC.ivcDomainLabel X.params (statePattern X.zw X.w)

/-- **The state hash of variant R**: DR-008's sponge on `stateElems`, squeezing `w` elements. -/
def stateHash (h : HashInput R.types) : Fin X.w → Fin q :=
  fun j => (Duplex.hash X.sponge R.stateTag (R.stateElems h) X.w).getD j.val 0

/-! ## The transitions -/

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **The public input of a fresh instance**: its `2w` public state elements, the input state
hash and then the output state hash. -/
def pub (u : Fresh X.shape.Inst) : X.Pub :=
  fun j => toZ (u.inst.2 j)

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The output state hash of a public input: its last `w` elements. -/
def outOf (x : X.Pub) : Fin X.w → Fin q :=
  fun j => ofZ (x (Fin.natAdd X.w j))

/-- **The fold verifier's update of the side state**, at the running instance `U` with the side
state `e`, the fresh instance `u` and the proof's certificates `C`. With `k` the kind of `u`,
the schedule's `previous`: a light fold appends the public input of `u` to the pending digest of
`k`. A refresh fold sets the pending digest of `k` to the empty list's, the accumulator digest
of `k` to the digest of the new accumulator of the certificate of `k`, and when the scheme
exports appends that certificate to the export digest of `k`. Nothing else changes. -/
def next (U : Running X.shape.Acc) (e : RState q) (u : Fresh X.shape.Inst) (C : R.Certs) :
    RState q :=
  match U.schedule.kind X.cap with
  | .light =>
    ⟨e.pend.replace U.schedule.previous
        (R.pendHash (some (e.pend.get U.schedule.previous, pub u))), e.hacc, e.exp⟩
  | .refresh =>
    ⟨e.pend.replace U.schedule.previous (R.pendHash none),
      e.hacc.replace U.schedule.previous
        (some (R.accHash U.schedule.previous (R.certNew (C U.schedule.previous)))),
      if R.exporting then
        e.exp.replace U.schedule.previous (R.expHash U.schedule.previous
          (some (e.exp.get U.schedule.previous, C U.schedule.previous)))
      else e.exp⟩

/-- The side state before any fold: no pending public input, no accumulator and no export. -/
def init : RState q :=
  ⟨⟨R.pendHash none, R.pendHash none⟩, ⟨none, none⟩,
    ⟨R.expHash .light none, R.expHash .refresh none⟩⟩

/-- The side state of variant R as an extension of the two-slot scheme. -/
def extension : Scheme.Extension X.types (RState q) R.Certs where
  init := R.init
  next := R.next
  hash := R.stateHash
  decEq := hashInputDecEq (T := R.types)

/-- **Variant R as a scheme of Construction 2**: the two-slot scheme with the side state. -/
def scheme : Scheme R.types :=
  X.scheme.extend R.extension

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **What a light step binds**, from the running instance `U` and the fresh instance `u` it
folds to `U'`: the pending digest of the kind of `u` takes the public input of `u`, and the
rest of the side state does not change. -/
def Appends (U U' : Running X.shape.Acc × RState q) (u : Fresh X.shape.Inst) : Prop :=
  U'.2.pend = U.2.pend.replace U.1.schedule.previous
      (R.pendHash (some (U.2.pend.get U.1.schedule.previous, pub u))) ∧
    U'.2.hacc = U.2.hacc ∧ U'.2.exp = U.2.exp

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **What a refresh circuit checks of the certificate it names**, with `k` the kind of `u`: the
certificate's public inputs hash to the pending digest of `k` with the public input of `u`
appended, and if `k` has an accumulator digest the certificate's old accumulator has it. The
fold verifier does not check these. -/
def RefreshChecks (U : Running X.shape.Acc × RState q) (u : Fresh X.shape.Inst) (C : R.Certs) :
    Prop :=
  chainDigest R.pendHash (R.certInputs (C U.1.schedule.previous)) =
      R.pendHash (some (U.2.pend.get U.1.schedule.previous, pub u)) ∧
    ∀ d, U.2.hacc.get U.1.schedule.previous = some d →
      R.accHash U.1.schedule.previous (R.certOld (C U.1.schedule.previous)) = d

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **What a refresh step binds**, from `U` and `u` to `U'` with the certificates `C`:
`RefreshChecks`, and in `U'` the pending digest of the kind `k` of `u` is the empty list's, the
accumulator digest of `k` is the digest of the certificate's new accumulator, and when the
scheme exports the export digest of `k` takes the certificate. Nothing else changes. -/
def Refreshes (U U' : Running X.shape.Acc × RState q) (u : Fresh X.shape.Inst) (C : R.Certs) :
    Prop :=
  R.RefreshChecks U u C ∧
    U'.2.pend = U.2.pend.replace U.1.schedule.previous (R.pendHash none) ∧
    U'.2.hacc = U.2.hacc.replace U.1.schedule.previous
      (some (R.accHash U.1.schedule.previous (R.certNew (C U.1.schedule.previous)))) ∧
    U'.2.exp = if R.exporting then
      U.2.exp.replace U.1.schedule.previous (R.expHash U.1.schedule.previous
        (some (U.2.exp.get U.1.schedule.previous, C U.1.schedule.previous)))
      else U.2.exp

/-- **What the step circuit of a kind binds** at an input and output of the augmented function:
the augmented transition of variant R, and past the base step `Appends` for the light circuit
and `Refreshes` with the proof's certificates for the refresh circuit. -/
def Binds (kind : CircuitKind) (inp : Input R.types) (out : Output R.types) : Prop :=
  R.scheme.Transition inp out ∧
    (0 < inp.iteration →
      match kind with
      | .light => R.Appends inp.running out.runningNext inp.fresh
      | .refresh => R.Refreshes inp.running out.runningNext inp.fresh inp.proof.2)

/-! ## Collisions in range -/

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The iteration and both depths of a hash input are below `q`. -/
def InRange (h : HashInput R.types) : Prop :=
  X.InRange h.base

/-- **A collision of the state hash of variant R between inputs in range.** Both inputs are in
range and have one state hash, and one of two hashes collides on different inputs: the state
sponge at `stateTag` on `stateElems`, or for one slot the digest sponge of the lattice
accumulator. -/
def SpongeCollision (a b : HashInput R.types) : Prop :=
  R.InRange a ∧ R.InRange b ∧ R.stateHash a = R.stateHash b ∧
    (Duplex.HashCollision X.sponge R.stateTag X.w (R.stateElems a) (R.stateElems b) ∨
      ∃ slot, Duplex.HashCollision X.sponge X.digestTag 4
        (X.digestInput (a.running.1.slots.get slot)) (X.digestInput (b.running.1.slots.get slot)))

/-! ## What the scheme asks of each step circuit -/

omit [Fact (NonSquare q r)] [NeZero N] in
/-- How a circuit's assignment reads as an input and output of the augmented function of
variant R, and how they are written as one. The reading looks at the private columns alone. The
certificate that a refresh circuit names is the reading's proof's. -/
structure Layout (kind : CircuitKind) where
  read : (Fin (2 ^ ℓz) → Fin q) → Input R.types × Output R.types
  write : Input R.types → Output R.types → Fin (2 ^ ℓz) → Fin q
  read_priv : ∀ z z' : Fin (2 ^ ℓz) → Fin q, (∀ c, (X.cs kind).isPub c = false → z c = z' c) →
    read z = read z'

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The compiled verifier of its kind accepts a certificate on the permutation `O`. The deployed
refresh circuit checks this of the certificate it names, with `O` the fixed permutation. -/
def Verified (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (kind : CircuitKind)
    (C : R.Cert kind) : Prop :=
  (R.steps kind).AcceptsOn O C.1 C.2.1 C.2.2

/-- **A step circuit of variant R is sound for its layout**, with `Checked` what a refresh
circuit shows of the certificate it names: every assignment with the constant `1` in column `0`
that satisfies the circuit's CCS reads as an input and output that the circuit binds, with the
output's `x` as its output state, `h_i` as its input state and an iteration `i` such that
`i + 1 < q`; past the base step the schedule selects the circuit's kind, and a refresh circuit's
certificate is checked. The ideal circuit has `Checked` true, and the deployed one has
`Verified O`. -/
def StepSound (kind : CircuitKind) (lay : R.Layout kind) (Checked : ∀ k, R.Cert k → Prop) :
    Prop :=
  ∀ z : Fin (2 ^ ℓz) → Fin q, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) →
    (X.cs kind).satC z = true →
      R.Binds kind (lay.read z).1 (lay.read z).2 ∧
        (X.cs kind).outOf z = (lay.read z).2.x ∧
        (X.cs kind).inOf z = R.stateHash (lay.read z).1.prior ∧
        (lay.read z).1.iteration + 1 < q ∧
        (0 < (lay.read z).1.iteration →
          (lay.read z).1.running.1.schedule.kind X.cap = kind ∧
            (kind = .refresh → Checked (lay.read z).1.running.1.schedule.previous
              ((lay.read z).1.proof.2 (lay.read z).1.running.1.schedule.previous)))

omit [Fact (NonSquare q r)] [NeZero N] in
/-- A layout reads both depths of the input's running instance below `q`, on every
assignment. -/
def StepRanged (kind : CircuitKind) (lay : R.Layout kind) : Prop :=
  ∀ (z : Fin (2 ^ ℓz) → Fin q) (slot : CircuitKind),
    (lay.read z).1.running.1.schedule.depths.get slot < q

/-- **A step circuit of variant R is complete for its layout**: every input and output that the
circuit binds and serves, the base step or a step whose fold the schedule selects with the
circuit's kind, with an iteration `i` such that `i + 1 < q` and, for a refresh circuit past the
base step, a checked certificate, is written as an assignment with `1` in column `0` that
satisfies the CCS, holds `x` and `h_i` as its output and input states, and that the kind's lane
layout encodes. -/
def StepComplete (kind : CircuitKind) (lay : R.Layout kind) (Checked : ∀ k, R.Cert k → Prop) :
    Prop :=
  ∀ inp out, R.Binds kind inp out → inp.iteration + 1 < q →
    (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
    (kind = .refresh → 0 < inp.iteration →
      Checked inp.running.1.schedule.previous (inp.proof.2 inp.running.1.schedule.previous)) →
    (∀ j : Fin (2 ^ ℓz), j.val = 0 → lay.write inp out j = 1) ∧
      (X.cs kind).satC (lay.write inp out) = true ∧
      (X.cs kind).outOf (lay.write inp out) = out.x ∧
      (X.cs kind).inOf (lay.write inp out) = R.stateHash inp.prior ∧
      X.LaneEncodes kind (lay.write inp out)

/-! ## The deployed final verifier -/

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The certificate part of the deployed final proof**: each kind's pending public inputs,
each kind's tail certificate if it has one, and the accumulator that each kind's decider reads
with its witness, if any. Its size does not depend on the number of steps. -/
structure Final where
  pending : CircuitKind → List X.Pub
  tail : ∀ kind, Option (R.Cert kind)
  last : ∀ kind, Option (R.Acc kind × R.Word)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The public inputs of a kind that no refresh step certified at the end of a run: the pending
ones, and for the kind of the last fresh instance `u`, its public input, which is in no pending
digest. -/
def tailInputs (U : Running X.shape.Acc × RState q) (u : Fresh X.shape.Inst) (f : R.Final)
    (kind : CircuitKind) : List X.Pub :=
  f.pending kind ++ if kind = U.1.schedule.previous then [pub u] else []

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The checks of the final verifier that read no permutation**, at the last running instance
`U` and the last fresh instance `u`. Each kind's pending list opens its pending digest. A kind
with a tail certificate has every public input of `tailInputs` among the certificate's, so a
list shorter than the certificate is filled by repetition; the certificate's old accumulator has
the kind's accumulator digest when there is one; and the decider reads the certificate's new
accumulator. A kind with no tail certificate has no public input in `tailInputs`, and when it
has an accumulator digest the decider reads an accumulator with that digest. -/
structure Final.Opens (f : R.Final) (U : Running X.shape.Acc × RState q)
    (u : Fresh X.shape.Inst) : Prop where
  pending : ∀ kind, chainDigest R.pendHash (f.pending kind) = U.2.pend.get kind
  tail : ∀ kind C, f.tail kind = some C →
    (∀ x ∈ R.tailInputs U u f kind, x ∈ R.certInputs C) ∧
      (∀ d, U.2.hacc.get kind = some d → R.accHash kind (R.certOld C) = d) ∧
      ∃ W, f.last kind = some (R.certNew C, W)
  bare : ∀ kind, f.tail kind = none → R.tailInputs U u f kind = [] ∧
    ∀ d, U.2.hacc.get kind = some d → ∃ a W, f.last kind = some (a, W) ∧ R.accHash kind a = d

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The calls of the deployed final verifier**: for the light kind and then the refresh kind,
the compiled verifier on the tail certificate if there is one and the decider on the accumulator
it reads if there is one. -/
noncomputable def finalCheckM (f : R.Final) : BlockComp (ZMod q) rt cp Bool :=
  ((R.steps .light).tailCheckM (f.tail .light) (f.last .light)).bind fun a =>
    ((R.steps .refresh).tailCheckM (f.tail .refresh) (f.last .refresh)).bind fun b =>
      .pure (a && b)

/-- The calls of the deployed final verifier on a claim, and none for a claim with no proof. -/
noncomputable def claimCheckM (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    BlockComp (ZMod q) rt cp Bool :=
  match claim.proof with
  | none => .pure true
  | some p => R.finalCheckM p.decider.2

/-- **The deployed final verifier of variant R**, on the permutation `O`: the verifier of
Construction 2 with the two-slot final check on both lattice witnesses, at most one tail
certificate a kind checked by the compiled verifier, one decider a kind, the openings of the
pending and accumulator digests of the last running instance (`Final.Opens`), and a step count
below `q`. It reads no exported certificate, and neither the proof nor the calls grow with the
number of steps. -/
def RAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) : Prop :=
  R.scheme.Accepts (fun n U p => X.finalCheck n U.1 p.1) claim ∧
    (R.claimCheckM claim).run O = true ∧
    (∀ p, claim.proof = some p → p.decider.2.Opens R p.running p.fresh) ∧
    claim.steps < q

/-! ## The ideal final verifier -/

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The certificate part of the ideal final proof**: the deployed one, and for each kind the
certificates that the refresh steps exported, in order. -/
structure IdealFinal extends R.Final where
  exports : ∀ kind, List (R.Cert kind)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **A deployed final proof with the exported certificates is an ideal final proof.** -/
def Final.withExports (f : R.Final) (E : ∀ kind, List (R.Cert kind)) : R.IdealFinal :=
  ⟨f, E⟩

/-- A deployed claim with the exported certificates as an ideal claim: the same steps, states,
instances and fold proof. -/
def withExports (E : ∀ kind, List (R.Cert kind))
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    Claim R.types (Slots X.shape.AccWitness × R.IdealFinal) :=
  ⟨claim.steps, claim.z0, claim.zn, claim.proof.map fun p =>
    ⟨p.running, p.fresh, p.proof, (p.decider.1, p.decider.2.withExports R E)⟩⟩

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The calls of the ideal final verifier**: at most `bound` exported certificates a kind,
each checked by the compiled verifier of its kind, then the calls of the deployed final
verifier. More than `bound` exports of a kind are rejected before any call. -/
noncomputable def idealCheckM (bound : ℕ) (f : R.IdealFinal) : BlockComp (ZMod q) rt cp Bool :=
  if (f.exports .light).length ≤ bound ∧ (f.exports .refresh).length ≤ bound then
    ((R.steps .light).verifyAll (f.exports .light)).bind fun a =>
      ((R.steps .refresh).verifyAll (f.exports .refresh)).bind fun b =>
        (R.finalCheckM f.toFinal).bind fun d => .pure (a && b && d)
  else .pure false

/-- The calls of the ideal final verifier on a claim, and none for a claim with no proof. -/
noncomputable def idealClaimCheckM (bound : ℕ)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)) :
    BlockComp (ZMod q) rt cp Bool :=
  match claim.proof with
  | none => .pure true
  | some p => R.idealCheckM bound p.decider.2

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The checks of the ideal final verifier that read no permutation: those of the deployed one,
and each kind's exports open its export digest. No check compares two exported certificates. -/
structure IdealFinal.Opens (f : R.IdealFinal) (U : Running X.shape.Acc × RState q)
    (u : Fresh X.shape.Inst) : Prop where
  final : f.toFinal.Opens R U u
  exports : ∀ kind, chainDigest (R.expHash kind) (f.exports kind) = U.2.exp.get kind

/-- **The ideal final verifier of variant R**, the minimal one, on the permutation `O`: the
deployed final verifier, and the compiled verifier on each of at most `bound` exported
certificates a kind, which open the export digests of the last running instance. -/
def IdealAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (bound : ℕ)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)) : Prop :=
  R.scheme.Accepts (fun n U p => X.finalCheck n U.1 p.1) claim ∧
    (R.idealClaimCheckM bound claim).run O = true ∧
    (∀ p, claim.proof = some p → p.decider.2.Opens R p.running p.fresh) ∧
    claim.steps < q

/-! ## The honest prover -/

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The prover of one certificate of each kind: from the public inputs and witnesses of
`fresh.width` step instances and an accumulator with its witness, a certificate and the witness
of its new accumulator. -/
structure Certifier where
  certify : ∀ kind, (Fin (R.steps kind).fresh.width → X.Pub) →
    (Fin (R.steps kind).fresh.width → Fin (2 ^ ℓz) → ZMod q) → R.Acc kind → R.Word →
    R.Cert kind × R.Word

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The accumulator that a kind's first certificate folds, on the permutation `O`: the dummy
claim under the root of the zero word, with the zero witness. No digest of the state binds it. -/
noncomputable def startAcc (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (kind : CircuitKind) : R.Acc kind × R.Word :=
  (⟨treeCommit (ν := ν) (R.steps kind).acc O (R.steps kind).accHeight (R.steps kind).coords 0,
    dummyClaim (R.steps kind).step.system⟩, dummyWitness)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The certifier is correct** on the permutation `O` with the base code `C₀`: for a family
that satisfies the kind's system and an accumulator in the tree relation, the certificate's
statement holds the family's public inputs, the commitment to the base codewords of its
witnesses and the accumulator in every old place, the compiled verifier accepts it on `O`, and
its new accumulator is in the tree relation with the returned witness. -/
def Certifier.Correct (H : R.Certifier) (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)) : Prop :=
  ∀ kind xs ws a W, (R.steps kind).step.system.FamilySat xs ws →
    treeAccRelation (R.steps kind).acc O (R.steps kind).accHeight (R.steps kind).coords
      (C₀.extend K) (R.steps kind).step.system a W →
    (H.certify kind xs ws a W).1.1 =
        ⟨xs, freshCommit (R.steps kind).fresh O (R.steps kind).freshHeight C₀ ws, fun _ => a⟩ ∧
      R.Verified O kind (H.certify kind xs ws a W).1 ∧
      treeAccRelation (R.steps kind).acc O (R.steps kind).accHeight (R.steps kind).coords
        (C₀.extend K) (R.steps kind).step.system (H.certify kind xs ws a W).1.2.1
        (H.certify kind xs ws a W).2

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **What the honest prover carries for one kind between steps**: the public input and the
witness of every pending step instance of the kind, in order, which the next certificate of the
kind accumulates; the kind's hash accumulator with its witness, once a certificate wrote one;
and the certificates that the kind's refresh steps named, in order. -/
structure Book (kind : CircuitKind) where
  pending : List (X.Pub × (Fin (2 ^ ℓz) → ZMod q))
  acc : Option (R.Acc kind × R.Word)
  exports : List (R.Cert kind)

end VariantR

/-- A list as a family of `width` members: member `a` is the list's element `a`, and past the
list's end its last element. Of the empty list it is `d`. -/
def family {α : Type} (width : ℕ) (l : List α) (d : α) : Fin width → α :=
  fun a => l.getD (min a.val (l.length - 1)) d

namespace VariantR

variable {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
  [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- The public input and the witness of the step instance that a circuit of `kind` wrote with
the assignment `z`, as a certificate accumulates them. -/
def entryOf (_ : X.VariantR K cp ν lam l₂ sp tq ρ) (kind : CircuitKind)
    (z : Fin (2 ^ ℓz) → Fin q) : X.Pub × (Fin (2 ^ ℓz) → ZMod q) :=
  (fun j => toZ ((X.cs kind).pubOf z j), fun col => toZ (z col))

variable {R}

/-- **The honest certificate of a kind over the step instances `set`**, on the permutation `O`:
the certifier on the family of `set`, filled by repeating its last member, and on the book's
accumulator, or `startAcc` when the kind has none. The book after it has no pending instance,
the certificate's new accumulator with its witness, and the certificate as its last export. -/
noncomputable def Book.certify {kind : CircuitKind} (b : R.Book kind) (H : R.Certifier)
    (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (set : List (X.Pub × (Fin (2 ^ ℓz) → ZMod q))) : R.Cert kind × R.Book kind :=
  let found := H.certify kind (family _ (set.map Prod.fst) 0) (family _ (set.map Prod.snd) 0)
    (b.acc.getD (R.startAcc O kind)).1 (b.acc.getD (R.startAcc O kind)).2
  (found.1, ⟨[], some (R.certNew found.1, found.2), b.exports ++ [found.1]⟩)

variable (R) [Fact (NonSquare q r)] [NeZero N]

/-- **The honest prover's state after a step**: `z_i`, `U_i` with the side state and the lattice
witnesses, `u_i` with its witness, the assignment `z` of the circuit that wrote `u_i`, and each
kind's book. -/
structure ProverState where
  zi : X.shape.State
  running : Running X.shape.Acc × RState q
  witness : Slots X.shape.AccWitness
  fresh : Fresh X.shape.Inst
  w : X.shape.FreshWitness
  z : Fin (2 ^ ℓz) → Fin q
  book : ∀ kind, R.Book kind

/-- The fresh instance and witness that a circuit of `kind` writes with the assignment `z`: the
commitment to the lane encoding with the public state, and the encoding. -/
def commit (_ : X.VariantR K cp ν lam l₂ sp tq ρ) (kind : CircuitKind)
    (z : Fin (2 ^ ℓz) → Fin q) : Fresh X.shape.Inst × X.shape.FreshWitness :=
  (⟨kind, (X.key *ᵥ (X.lay kind).encodeLaneC z, (X.cs kind).pubOf z)⟩,
    (kind, (X.lay kind).encodeLaneC z))

variable (H : TwoSlot.Prover X.shape) (G : R.Certifier) (lay : ∀ kind, R.Layout kind)
  (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)

/-- Step `0` from `z_0`: no fold, `U_1` is the default with the initial side state, the light
circuit writes `u_1`, and every book is empty. `H` gives the lattice folds; its `write` is not
used. -/
def first (z0 : X.shape.State) (ω : X.shape.Witness) : R.ProverState :=
  let zn := X.F z0 ω
  let z := (lay .light).write
    ⟨X.ppElems, 0, z0, z0, R.scheme.default, H.blank, ω, (H.blankProof, R.blankCerts)⟩
    ⟨zn, R.scheme.default, R.stateHash ⟨X.ppElems, 1, z0, zn, R.scheme.default⟩⟩
  ⟨zn, R.scheme.default, ⟨H.init, H.init⟩, (R.commit .light z).1, (R.commit .light z).2, z,
    fun _ => ⟨[], none, []⟩⟩

/-- **The certificates and the books of the honest fold of `u_i` into `U_i`.** With `k` the
kind of `u_i`: a light fold carries the blank certificates and appends the public input and
witness of `u_i` to the book of `k`. A refresh fold certifies the pending instances of `k` with
`u_i` and carries that certificate. -/
noncomputable def fold (ps : R.ProverState) : R.Certs × ∀ kind, R.Book kind :=
  let k := ps.running.1.schedule.previous
  let e := R.entryOf k ps.z
  match ps.running.1.schedule.kind X.cap with
  | .light =>
    (R.blankCerts,
      Function.update ps.book k ⟨(ps.book k).pending ++ [e], (ps.book k).acc, (ps.book k).exports⟩)
  | .refresh =>
    (Function.update R.blankCerts k ((ps.book k).certify G O ((ps.book k).pending ++ [e])).1,
      Function.update ps.book k ((ps.book k).certify G O ((ps.book k).pending ++ [e])).2)

/-- The honest lattice fold of `u_i` into the selected slot of `U_i`: the proof, the two-slot
part of `U_{i+1}` and its witnesses. -/
def latticeFold (ps : R.ProverState) :
    (X.shape.LightProof ⊕ X.shape.RefreshProof) × Running X.shape.Acc × Slots X.shape.AccWitness :=
  H.fold X.config ⟨ps.zi, ps.running.1, ps.witness, ps.fresh, ps.w⟩

/-- **Step `i ≥ 1` of the honest prover**: fold `u_i` into `U_i` on the lattice, move the side
state and the books by `fold`, and the circuit that the schedule selects writes `u_{i+1}`. -/
noncomputable def advance (z0 : X.shape.State) (i : ℕ) (ps : R.ProverState) (ω : X.shape.Witness) :
    R.ProverState :=
  let f := R.latticeFold H ps
  let g := R.fold G O ps
  let zn := X.F ps.zi ω
  let kind := ps.running.1.schedule.kind X.cap
  let U' : Running X.shape.Acc × RState q :=
    (f.2.1, R.next ps.running.1 ps.running.2 ps.fresh g.1)
  let z := (lay kind).write ⟨X.ppElems, i, z0, ps.zi, ps.running, ps.fresh, ω, (f.1, g.1)⟩
    ⟨zn, U', R.stateHash ⟨X.ppElems, i + 1, z0, zn, U'⟩⟩
  ⟨zn, U', f.2.2, (R.commit kind z).1, (R.commit kind z).2, z, g.2⟩

/-- The steps `i, i + 1, …` on the witnesses in turn. -/
noncomputable def run (z0 : X.shape.State) :
    ℕ → R.ProverState → List X.shape.Witness → R.ProverState
  | _, ps, [] => ps
  | i, ps, ω :: ωs => run z0 (i + 1) (R.advance H G lay O z0 i ps ω) ωs

/-- The step instances of a kind that no refresh step certified when the run ends at `ps`: the
book's pending ones, and for the kind of the last fresh instance, that instance. -/
def tailSet (ps : R.ProverState) (kind : CircuitKind) :
    List (X.Pub × (Fin (2 ^ ℓz) → ZMod q)) :=
  (ps.book kind).pending ++
    if kind = ps.running.1.schedule.previous then [R.entryOf kind ps.z] else []

/-- **The certificate part of the honest final proof** at the last state `ps`: each kind's
pending public inputs; a tail certificate over `tailSet` for a kind that has such an instance;
and for the decider the tail certificate's new accumulator, or the book's. -/
noncomputable def final (ps : R.ProverState) : R.Final where
  pending kind := (ps.book kind).pending.map Prod.fst
  tail kind :=
    if R.tailSet ps kind = [] then none
    else some ((ps.book kind).certify G O (R.tailSet ps kind)).1
  last kind :=
    if R.tailSet ps kind = [] then (ps.book kind).acc
    else ((ps.book kind).certify G O (R.tailSet ps kind)).2.acc

/-- **The honest deployed final proof of a run**: none for no steps, and otherwise `U_n`, `u_n`,
the last lattice fold's proof with the blank certificates, the lattice witnesses of `U_{n+1}`
and `final`. -/
noncomputable def prove (z0 : X.shape.State) :
    List X.shape.Witness → Option (FinalProof R.types (Slots X.shape.AccWitness × R.Final))
  | [] => none
  | ω :: ωs =>
    let ps := R.run H G lay O z0 1 (R.first H lay z0 ω) ωs
    some ⟨ps.running, ps.fresh, ((R.latticeFold H ps).1, R.blankCerts),
      ((R.latticeFold H ps).2.2, R.final G O ps)⟩

/-- **The honest ideal final proof of a run**: the deployed one with each kind's exported
certificates from the books. -/
noncomputable def proveIdeal (z0 : X.shape.State) :
    List X.shape.Witness → Option (FinalProof R.types (Slots X.shape.AccWitness × R.IdealFinal))
  | [] => none
  | ω :: ωs =>
    let ps := R.run H G lay O z0 1 (R.first H lay z0 ω) ωs
    some ⟨ps.running, ps.fresh, ((R.latticeFold H ps).1, R.blankCerts),
      ((R.latticeFold H ps).2.2, (R.final G O ps).withExports R fun kind => (ps.book kind).exports)⟩

end VariantR

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
