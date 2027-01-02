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
kind's hash accumulator once it has one, and a digest of the statements of the certificates that
the kind's refresh steps certified. The kind of the circuit that made the fresh instance next to
fold is the schedule's `previous`, which the running instance already holds. The fold verifier
updates the side state, and the state hash absorbs it.

A refresh fold exports the statement of its certificate and nothing else of it: three digests
that the refresh circuit already holds (`RStmt`). So the export digests move at every refresh
fold in the deployed and in the ideal scheme alike, and the two have one state, one state hash
and one fold verifier (`state`). They differ in two places. The deployed refresh circuit also
shows that the compiled verifier accepts a certificate with the exported statement on the fixed
permutation (`Certified`), and the ideal one does not. The deployed final verifier `RAccepts`
reads no exported certificate. The ideal final verifier `IdealAccepts` is given each kind's
certificates in full, checks that their statements open the kind's export digest, and checks
every one on the permutation.

## The three digests

Each is 4 elements squeezed by DR-008's sponge `Duplex.hash` at its own tag, so two different
inputs with one digest are a `Duplex.HashCollision`. Each hash absorbs a fixed number of
elements.

| digest | tag's label | absorbed elements | count |
| --- | --- | --- | --- |
| pending (`pendHash`) | `ivc/pending` | a flag, the digest before, the public input; all zero for the empty list | `1 + 4 + 2w` |
| accumulator (`accHash`) | `ivc/accumulator` | the root and the claim `α, µ, τ, x, η` | `CompiledStep.accLen` |
| export (`expHash`) | `ivc/export` | a flag, the kind, the digest before, the statement's three digests; zero past the kind for the empty list | `2 + 4 + 12` |

The digest of an empty list is the hash of the flag `0`, never a free constant. The flag is
needed: the sponge adds absorbed elements into its rate, so without it the empty input and an
input of zeros would have one hash.

* `Types.extend`, `HashInput.base`, `Scheme.Extension`, `Scheme.extend`: a scheme of
  Construction 2 with a side state in the running instance and a side part in the fold proof.
* `RState`, `RStmt`, `VariantR`: the side state, the statement a refresh fold exports, and the
  parameters of variant R over a two-slot IVC.
* `CompiledStep.encAcc`, `accLen`: an accumulator's instance as field elements, with the length.
* `flagElem`, `digestOf`, `pendInput`, `pendTag`, `pendHash`, `accInput`, `accTag`, `accHash`,
  `expInput`, `expTag`, `expHash`: the three hashes.
* `haccElems`, `stateElems`, `stateTag`, `stateHash`: the state hash of variant R.
* `pub`, `outOf`, `certInputs`, `certOld`, `certNew`, `stmt`, `blankStmt`: a fresh instance's
  public input, its output state, a certificate's public inputs, old accumulator, new
  accumulator and statement, and the statement a light fold carries.
* `next`, `extension`, `types`, `scheme`: **the fold verifier's update of the side state**, and
  variant R as a scheme of Construction 2.
* `Appends`, `RefreshChecks`, `Refreshes`, `Binds`: what a light and a refresh step bind.
* `InRange`, `SpongeCollision`: collisions between hash inputs in range.
* `Layout`, `Verified`, `Certified`, `StepSound`, `StepRanged`, `StepComplete`: what the scheme
  asks of each step circuit, deployed or ideal.
* `Final`, `tailInputs`, `Final.Opens`, `Final.Short`, `CompiledStep.tailCheckM`, `finalCheckM`,
  `claimCheckM`, `RAccepts`: **the deployed final verifier**.
* `shape`, `state`, `assignment`, `ideal`: **variant R as the state and the ideal scheme of
  `Spec.IVC.Scheme.TwoSlotIdealAbstract`**, the second with a layout for each step circuit.
* `IdealFinal`, `Final.withExports`, `withExports`, `IdealAccepts`: **the ideal final
  verifier**, and a deployed final proof with the certificates as an ideal one.
* `IdealValid`, `IsHistory`, `IsApplicationRun`, `IsCollision`, `idealExtractionOf`: what the
  ideal scheme's extractor returns: a run on the schedule, which holds a valid run of the
  application of the claim's steps less the schedule's refresh steps, or a collision of a fixed
  sponge, and the extractor.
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

/-- An accumulator's instance as elements: the root, then the claim. -/
def encAcc (a : AccInstance Z.acc.Digest K m κ ν) : List F :=
  List.ofFn a.root ++ Z.encClaim a.claim

/-- The number of elements of an accumulator's instance. -/
def accLen : ℕ :=
  Z.acc.digest + (ν + 1 + m + κ + 1) * Z.acc.width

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
statements. -/
structure RState (q : ℕ) where
  pend : Slots (Fin 4 → Fin q)
  hacc : Slots (Option (Fin 4 → Fin q))
  exp : Slots (Fin 4 → Fin q)
  deriving DecidableEq

/-- **What a refresh fold exports of its certificate**, as three digests of 4 elements: the
pending digest that the certificate's public inputs open, the digest of the accumulator it folds
and the digest of the accumulator it writes. -/
abbrev RStmt (q : ℕ) : Type :=
  ExportStmt (Fin 4 → Fin q) (Fin 4 → Fin q)

namespace LaneTwoSlotIVC

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]

/-- **The parameters of variant R** over a two-slot IVC: the compiled accumulation step of each
circuit kind, and a first old place in a statement. The deployed and the ideal scheme have
these parameters and one state. -/
structure VariantR (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (K : Type) [Field K]
    [Algebra (ZMod q) K] (cp ν lam l₂ sp tq ρ : ℕ) where
  steps : X.StepCompilers K cp ν lam l₂ sp tq ρ
  old : 0 < l₂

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

/-- **The statement of a certificate**: the digest of its public inputs' chain, the digest of
its old accumulator and the digest of its new accumulator. It reads neither the proof, nor the
fresh root, nor an old accumulator past the first. -/
def stmt {kind : CircuitKind} (C : R.Cert kind) : RStmt q :=
  ⟨chainDigest R.pendHash (R.certInputs C), R.accHash kind (R.certOld C),
    R.accHash kind (R.certNew C)⟩

/-- The zero statement, which a light fold carries and no fold verifier reads. -/
def blankStmt (_ : X.VariantR K cp ν lam l₂ sp tq ρ) : RStmt q :=
  ⟨fun _ => 0, fun _ => 0, fun _ => 0⟩

/-- The export hash's input for a kind, `2 + 4 + 12` elements: the flag and the kind, and then
zeros for the empty list, or the digest of the list before and the three digests of the appended
statement. -/
def expInput (_ : X.VariantR K cp ν lam l₂ sp tq ρ) (kind : CircuitKind) :
    Option ((Fin 4 → Fin q) × RStmt q) → List (Fin q)
  | none => Duplex.flagElem false :: kindElem kind :: List.replicate (4 + 12) 0
  | some (d, S) =>
    Duplex.flagElem true :: kindElem kind ::
      (List.ofFn d ++ (List.ofFn S.pend ++ (List.ofFn S.old ++ List.ofFn S.new)))

/-- The export hash's I/O pattern. -/
def expPattern : List Op :=
  [Duplex.absorbPattern "ivc/export" (2 + 4 + 12), Duplex.squeezePattern "ivc/digest" kindF 4]

/-- The export hash's tag, under DR-018's domain. -/
def expTag (_ : X.VariantR K cp ν lam l₂ sp tq ρ) : Fin q × Fin q :=
  Duplex.tag (q := q) StackIVC.ivcDomainLabel X.params expPattern

/-- **The export hash** of a kind: the digest of the empty list at `none`, and at `some (d, S)`
the digest of a list with digest `d` after the statement `S` is appended. It absorbs the kind
and three digests, and no certificate. -/
def expHash (kind : CircuitKind) (o : Option ((Fin 4 → Fin q) × RStmt q)) : Fin 4 → Fin q :=
  Duplex.digestOf (Duplex.hash X.sponge R.expTag (R.expInput kind o) 4)

/-! ## The state hash -/

/-- An accumulator digest that may be absent as 5 elements: all zero when absent, and otherwise
the flag `1` and the digest. -/
def haccElems : Option (Fin 4 → Fin q) → List (Fin q)
  | none => Duplex.flagElem false :: List.replicate 4 0
  | some d => Duplex.flagElem true :: List.ofFn d

/-- The scheme's types: a running instance is the two-slot one with the side state, and a fold
proof is the two-slot one with the statement that a refresh fold exports. -/
abbrev types (_ : X.VariantR K cp ν lam l₂ sp tq ρ) : Types :=
  X.types.extend (RState q) (RStmt q)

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
state `e`, the fresh instance `u` and the proof's statement `S`. With `k` the kind of `u`, the
schedule's `previous`: a light fold appends the public input of `u` to the pending digest of
`k`. A refresh fold sets the pending digest of `k` to the empty list's, the accumulator digest
of `k` to the statement's new digest, and appends the statement to the export digest of `k`.
Nothing else changes. The deployed and the ideal scheme have this update. -/
def next (U : Running X.shape.Acc) (e : RState q) (u : Fresh X.shape.Inst) (S : RStmt q) :
    RState q :=
  match U.schedule.kind X.cap with
  | .light =>
    ⟨e.pend.replace U.schedule.previous
        (R.pendHash (some (e.pend.get U.schedule.previous, pub u))), e.hacc, e.exp⟩
  | .refresh =>
    ⟨e.pend.replace U.schedule.previous (R.pendHash none),
      e.hacc.replace U.schedule.previous (some S.new),
      e.exp.replace U.schedule.previous (R.expHash U.schedule.previous
        (some (e.exp.get U.schedule.previous, S)))⟩

/-- The side state before any fold: no pending public input, no accumulator and no export. -/
def init : RState q :=
  ⟨⟨R.pendHash none, R.pendHash none⟩, ⟨none, none⟩,
    ⟨R.expHash .light none, R.expHash .refresh none⟩⟩

/-- The side state of variant R as an extension of the two-slot scheme. -/
def extension : Scheme.Extension X.types (RState q) (RStmt q) where
  init := R.init
  next := R.next
  hash := R.stateHash
  decEq := hashInputDecEq (T := R.types)

/-- **Variant R as a scheme of Construction 2**: the two-slot scheme whose refresh steps run no
application (`schemeWithRest`), with the side state. -/
def scheme : Scheme R.types :=
  X.schemeWithRest.extend R.extension

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **A run of variant R on the schedule**: each light step's witness is valid for the
application's block and each refresh step's witness is a rest (`LaneTwoSlotIVC.ScheduledRun`). -/
def ScheduledRun (_ : X.VariantR K cp ν lam l₂ sp tq ρ) :
    Schedule → X.shape.State → List X.shape.Witness → Prop :=
  X.ScheduledRun

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **What a light step binds**, from the running instance `U` and the fresh instance `u` it
folds to `U'`: the pending digest of the kind of `u` takes the public input of `u`, and the
rest of the side state does not change. -/
def Appends (U U' : Running X.shape.Acc × RState q) (u : Fresh X.shape.Inst) : Prop :=
  U'.2.pend = U.2.pend.replace U.1.schedule.previous
      (R.pendHash (some (U.2.pend.get U.1.schedule.previous, pub u))) ∧
    U'.2.hacc = U.2.hacc ∧ U'.2.exp = U.2.exp

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **What a refresh circuit checks of the statement it exports**, with `k` the kind of `u`: the
statement's pending digest is the pending digest of `k` with the public input of `u` appended,
and if `k` has an accumulator digest it is the statement's old digest. With no accumulator
digest the old digest is free. The fold verifier does not check these. -/
def RefreshChecks (U : Running X.shape.Acc × RState q) (u : Fresh X.shape.Inst) (S : RStmt q) :
    Prop :=
  S.pend = R.pendHash (some (U.2.pend.get U.1.schedule.previous, pub u)) ∧
    ∀ d, U.2.hacc.get U.1.schedule.previous = some d → S.old = d

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **What a refresh step binds**, from `U` and `u` to `U'` with the exported statement `S`:
`RefreshChecks`, and in `U'` the pending digest of the kind `k` of `u` is the empty list's, the
accumulator digest of `k` is the statement's new digest, and the export digest of `k` takes the
statement. Nothing else changes. -/
def Refreshes (U U' : Running X.shape.Acc × RState q) (u : Fresh X.shape.Inst) (S : RStmt q) :
    Prop :=
  R.RefreshChecks U u S ∧
    U'.2.pend = U.2.pend.replace U.1.schedule.previous (R.pendHash none) ∧
    U'.2.hacc = U.2.hacc.replace U.1.schedule.previous (some S.new) ∧
    U'.2.exp = U.2.exp.replace U.1.schedule.previous (R.expHash U.1.schedule.previous
      (some (U.2.exp.get U.1.schedule.previous, S)))

/-- **What the step circuit of a kind binds** at an input and output of the augmented function:
the augmented transition of variant R, a witness valid for the circuit's kind (`kindValid`: the
application's block for the light circuit, a rest for the refresh circuit), and past the base
step `Appends` for the light circuit and `Refreshes` with the proof's statement for the refresh
circuit. It is the ideal step relation, and the part of the deployed one that names no
certificate. -/
def Binds (kind : CircuitKind) (inp : Input R.types) (out : Output R.types) : Prop :=
  R.scheme.Transition inp out ∧ X.kindValid kind inp.zi inp.witness ∧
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
statement that a refresh circuit exports is the reading's proof's. -/
structure Layout (kind : CircuitKind) where
  read : (Fin (2 ^ ℓz) → Fin q) → Input R.types × Output R.types
  write : Input R.types → Output R.types → Fin (2 ^ ℓz) → Fin q
  read_priv : ∀ z z' : Fin (2 ^ ℓz) → Fin q, (∀ c, (X.cs kind).isPub c = false → z c = z' c) →
    read z = read z'

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The compiled verifier of its kind accepts a certificate on the permutation `O`. -/
def Verified (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (kind : CircuitKind)
    (C : R.Cert kind) : Prop :=
  (R.steps kind).AcceptsOn O C.1 C.2.1 C.2.2

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **A statement is certified** on the permutation `O`: some certificate of the kind has the
statement and the compiled verifier accepts it on `O`. The deployed refresh circuit shows this
of the statement it exports, with `O` the fixed permutation; the certificate is in its witness
and in no digest. -/
def Certified (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (kind : CircuitKind)
    (S : RStmt q) : Prop :=
  ∃ C : R.Cert kind, R.stmt C = S ∧ R.Verified O kind C

/-- **A step circuit of variant R is sound for its layout**, with `Checked` what a refresh
circuit shows of the statement it exports: every assignment with the constant `1` in column `0`
that satisfies the circuit's CCS reads as an input and output that the circuit binds, with the
output's `x` as its output state, `h_i` as its input state and an iteration `i` such that
`i + 1 < q`; past the base step the schedule selects the circuit's kind, and a refresh circuit's
statement is checked. The ideal circuit has `Checked` true, and the deployed one has
`Certified O`. -/
def StepSound (kind : CircuitKind) (lay : R.Layout kind) (Checked : CircuitKind → RStmt q → Prop) :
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
              (lay.read z).1.proof.2))

omit [Fact (NonSquare q r)] [NeZero N] in
/-- A layout reads both depths of the input's running instance below `q`, on every
assignment. -/
def StepRanged (kind : CircuitKind) (lay : R.Layout kind) : Prop :=
  ∀ (z : Fin (2 ^ ℓz) → Fin q) (slot : CircuitKind),
    (lay.read z).1.running.1.schedule.depths.get slot < q

/-- **A step circuit of variant R is complete for its layout**: every input and output that the
circuit binds and serves, the base step or a step whose fold the schedule selects with the
circuit's kind, with an iteration `i` such that `i + 1 < q` and, for a refresh circuit past the
base step, a checked statement, is written as an assignment with `1` in column `0` that
satisfies the CCS, holds `x` and `h_i` as its output and input states, and that the kind's lane
layout encodes. -/
def StepComplete (kind : CircuitKind) (lay : R.Layout kind)
    (Checked : CircuitKind → RStmt q → Prop) : Prop :=
  ∀ inp out, R.Binds kind inp out → inp.iteration + 1 < q →
    (inp.iteration = 0 ∨ inp.running.1.schedule.kind X.cap = kind) →
    (kind = .refresh → 0 < inp.iteration →
      Checked inp.running.1.schedule.previous inp.proof.2) →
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
/-- **Each kind's pending list of a final proof holds at most `cap` public inputs.** A slot is
refreshed once its depth reaches the cap, so the honest prover's lists are within it
(`ProverState.Tracks`). Both final verifiers check it: without it a claim with a long pending
list makes the verifier hash without bound. -/
def Final.Short (f : R.Final) : Prop :=
  ∀ kind, (f.pending kind).length ≤ X.cap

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
pending and accumulator digests of the last running instance (`Final.Opens`) by pending lists
of at most `cap` public inputs a kind (`Final.Short`), and a step count below `q`. It reads no
exported certificate, and neither the proof nor the calls grow with the number of steps. -/
def RAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) : Prop :=
  R.scheme.Accepts (fun n U p => X.finalCheck n U.1 p.1) claim ∧
    (R.claimCheckM claim).run O = true ∧
    (∀ p, claim.proof = some p → p.decider.2.Opens R p.running p.fresh ∧ p.decider.2.Short R) ∧
    claim.steps < q

/-! ## The ideal scheme -/

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The certificates of variant R in the shape of the ideal scheme: digests of 4 elements, each
kind's accumulators and certificates on its compiled step, and step circuits' public inputs and
assignments over `ℤ_q`. -/
abbrev shape : IdealShape :=
  idealShape R.steps (Fin 4 → Fin q) (Fin 4 → Fin q) (Fin 4 → Fin q) R.old

/-- **The state of variant R**, deployed and ideal: the scheme with its three hashes, the side
state's digests, the schedule's `previous`, and a fresh instance's public input. -/
def state : IdealState R.types R.shape where
  scheme := R.scheme
  cap := X.cap
  schedule U := U.1.schedule
  kindValid := X.kindValid
  pendHash := R.pendHash
  accHash := R.accHash
  expHash := R.expHash
  pend U := U.2.pend.get
  hacc U := U.2.hacc.get
  exp U := U.2.exp.get
  previous U := U.1.schedule.previous
  pub := pub
  outOf := outOf
  out_pub _ := funext fun _ => (ofZ_toZ _).symm
  previous_schedule _ := rfl
  schedule_default := rfl

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The assignment of a step circuit of `kind` with the public input `x` and the witness `w` of
the kind's equation system: `1` in column `0`, `x` on the public columns and `w` elsewhere. -/
def assignment (_ : X.VariantR K cp ν lam l₂ sp tq ρ) (kind : CircuitKind) (x : X.Pub)
    (w : Fin (2 ^ ℓz) → ZMod q) : Fin (2 ^ ℓz) → Fin q :=
  (X.cs kind).assign (fun j => ofZ (x j)) fun c => ofZ (w c)

/-- **Variant R as the ideal scheme**, with a layout for each step circuit: a public input and
a witness of a kind's system read as that kind's layout reads their assignment, and the
exported statement is the one in the refresh layout's reading. -/
def ideal (lay : ∀ kind, R.Layout kind) : IdealScheme R.types R.shape where
  toIdealState := R.state
  read kind x w := (lay kind).read (R.assignment kind x w)
  exported x w := ((lay .refresh).read (R.assignment .refresh x w)).1.proof.2

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The certificate part of the ideal final proof**: the deployed one, and for each kind the
certificates of its refresh steps in full, in order. No step witness and no digest holds them. -/
abbrev IdealFinal : Type :=
  Protocols.IVC.IdealFinal R.shape

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **A deployed final proof with the certificates is an ideal final proof.** -/
def Final.withExports (f : R.Final) (E : ∀ kind, List (R.Cert kind)) : R.IdealFinal :=
  ⟨E, f.pending, f.tail, f.last⟩

/-- A deployed claim with the certificates as an ideal claim: the same steps, states, instances
and fold proof. -/
def withExports (E : ∀ kind, List (R.Cert kind))
    (claim : Claim R.types (Slots X.shape.AccWitness × R.Final)) :
    Claim R.types (Slots X.shape.AccWitness × R.IdealFinal) :=
  ⟨claim.steps, claim.z0, claim.zn, claim.proof.map fun p =>
    ⟨p.running, p.fresh, p.proof, (p.decider.1, p.decider.2.withExports R E)⟩⟩

/-- **The ideal final verifier of variant R**, the minimal one, on the permutation `O`:
`Protocols.IVC.IdealAccepts` at the state of variant R with the two-slot final check on both
lattice witnesses and the limit `q` on the step count, and pending lists of at most `cap`
public inputs a kind, as the deployed final verifier asks (`Final.Short`). It checks the
compiled verifier on each of at most `bound kind` supplied certificates of each kind, whose
statements open the kind's export digest in the last running instance, and on the tail
certificate, with one decider a kind. It reads no layout of a step circuit. -/
def IdealAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp) (bound : CircuitKind → ℕ)
    (claim : Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)) : Prop :=
  Protocols.IVC.IdealAccepts R.state (fun n U p => X.finalCheck n U.1 p) O bound q claim ∧
    ∀ p, claim.proof = some p → ∀ kind, (p.decider.2.pending kind).length ≤ X.cap

/-- **What the ideal scheme's extractor may return for a claim**: the witnesses of a run on the
schedule of the claim's length from `z_0` to `z_n`, or a collision of a fixed sponge hash on two
different lists of elements: a `SpongeCollision` of the state hash between inputs in range, or
a `Duplex.HashCollision` of the pending sponge, of a kind's accumulator sponge or of the export
sponge. `stuck` is not valid. -/
def IdealValid {P : Type} (c : Claim R.types P) : IdealExtraction R.types R.shape → Prop
  | .history ws =>
    ws.length = c.steps ∧ R.ScheduledRun base c.z0 ws ∧ ws.foldl R.scheme.step c.z0 = c.zn
  | .state a b => R.SpongeCollision a b
  | .pending a b => Duplex.HashCollision X.sponge R.pendTag 4 (R.pendInput a) (R.pendInput b)
  | .accumulator kind a b =>
    Duplex.HashCollision X.sponge (R.accTag kind) 4 (R.accInput kind a) (R.accInput kind b)
  | .exported kind a b =>
    Duplex.HashCollision X.sponge R.expTag 4 (R.expInput kind a) (R.expInput kind b)
  | .stuck => False

/-- **An extraction is the witnesses of a run on the schedule of the claim's length from `z_0`
to `z_n`.** Its light steps are a valid run of the application from `z_0` to `z_n`, of the
claim's `n` steps less the `restCount X.cap base n` refresh steps of the schedule
(`isHistory_application`). -/
def IsHistory {P : Type} (c : Claim R.types P) (e : IdealExtraction R.types R.shape) : Prop :=
  ∃ ws, e = .history ws ∧ ws.length = c.steps ∧ R.ScheduledRun base c.z0 ws ∧
    ws.foldl R.scheme.step c.z0 = c.zn

/-- **An extraction holds a valid run of the application of exactly the claim's steps less the
schedule's refresh steps.** It is the witnesses `ws` of the claim's `n` steps, and those of its
light steps (`applicationSteps`) are a valid run of the application from `z_0` to `z_n` of
`n − restCount X.cap base n` steps, where `restCount X.cap base n` is the number of refresh
steps that `Schedule.advance` places among the first `n` steps
(`paper/decisions/DR-046-application-free-refresh.md`). -/
def IsApplicationRun {P : Type} (c : Claim R.types P) (e : IdealExtraction R.types R.shape) :
    Prop :=
  ∃ ws, e = .history ws ∧ ws.length = c.steps ∧
    (X.applicationSteps ws).length = c.steps - restCount X.cap base c.steps ∧
    X.scheme.ValidRun c.z0 (X.applicationSteps ws) ∧
    (X.applicationSteps ws).foldl X.F c.z0 = c.zn

/-- An extraction is a collision of a fixed sponge hash: any valid extraction that is not a
history. -/
def IsCollision (e : IdealExtraction R.types R.shape) : Prop :=
  (∃ a b, e = .state a b ∧ R.SpongeCollision a b) ∨
    (∃ a b, e = .pending a b ∧
      Duplex.HashCollision X.sponge R.pendTag 4 (R.pendInput a) (R.pendInput b)) ∨
    (∃ kind a b, e = .accumulator kind a b ∧
      Duplex.HashCollision X.sponge (R.accTag kind) 4 (R.accInput kind a) (R.accInput kind b)) ∨
    ∃ kind a b, e = .exported kind a b ∧
      Duplex.HashCollision X.sponge R.expTag 4 (R.expInput kind a) (R.expInput kind b)

/-- **The extractor of the ideal scheme of variant R as a function of the trace and the claim
alone**: `Protocols.IVC.idealExtractionOf` on the layouts `lay`. It reads no permutation, makes
no query and reruns no prover. -/
def idealExtractionOf [DecidableEq K] (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp))
    (claim : Claim R.types (Slots X.shape.AccWitness × R.IdealFinal)) :
    IdealExtraction R.types R.shape :=
  Protocols.IVC.idealExtractionOf (R.ideal lay) C₀ ec tr claim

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
and the certificates of the kind's refresh steps, in order, whose statements the state's
export digest holds. -/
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
    ⟨X.ppElems, 0, z0, z0, R.scheme.default, H.blank, ω, (H.blankProof, R.blankStmt)⟩
    ⟨zn, R.scheme.default, R.stateHash ⟨X.ppElems, 1, z0, zn, R.scheme.default⟩⟩
  ⟨zn, R.scheme.default, ⟨H.init, H.init⟩, (R.commit .light z).1, (R.commit .light z).2, z,
    fun _ => ⟨[], none, []⟩⟩

/-- **The exported statement and the books of the honest fold of `u_i` into `U_i`.** With `k`
the kind of `u_i`: a light fold carries the blank statement and appends the public input and
witness of `u_i` to the book of `k`. A refresh fold certifies the pending instances of `k` with
`u_i`, carries that certificate's statement and keeps the certificate in the book. -/
noncomputable def fold (ps : R.ProverState) : RStmt q × ∀ kind, R.Book kind :=
  let k := ps.running.1.schedule.previous
  let e := R.entryOf k ps.z
  match ps.running.1.schedule.kind X.cap with
  | .light =>
    (R.blankStmt,
      Function.update ps.book k ⟨(ps.book k).pending ++ [e], (ps.book k).acc, (ps.book k).exports⟩)
  | .refresh =>
    (R.stmt ((ps.book k).certify G O ((ps.book k).pending ++ [e])).1,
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
the last lattice fold's proof with the blank statement, the lattice witnesses of `U_{n+1}`
and `final`. -/
noncomputable def prove (z0 : X.shape.State) :
    List X.shape.Witness → Option (FinalProof R.types (Slots X.shape.AccWitness × R.Final))
  | [] => none
  | ω :: ωs =>
    let ps := R.run H G lay O z0 1 (R.first H lay z0 ω) ωs
    some ⟨ps.running, ps.fresh, ((R.latticeFold H ps).1, R.blankStmt),
      ((R.latticeFold H ps).2.2, R.final G O ps)⟩

/-- **The honest ideal final proof of a run**: the deployed one with each kind's certificates
from the books. -/
noncomputable def proveIdeal (z0 : X.shape.State) :
    List X.shape.Witness → Option (FinalProof R.types (Slots X.shape.AccWitness × R.IdealFinal))
  | [] => none
  | ω :: ωs =>
    let ps := R.run H G lay O z0 1 (R.first H lay z0 ω) ωs
    some ⟨ps.running, ps.fresh, ((R.latticeFold H ps).1, R.blankStmt),
      ((R.latticeFold H ps).2.2, (R.final G O ps).withExports R fun kind => (ps.book kind).exports)⟩

end VariantR

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
