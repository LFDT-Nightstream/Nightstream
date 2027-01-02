import ProtogaLattice.Spec.IVC.Scheme.TwoSlot
import ProtogaLattice.Spec.IVC.Scheme.V1
import ProtogaLattice.Spec.Parameters.TwoSlot
import ProtogaLattice.Implementation.Folding.Lane.Computation.RefreshStep

/-!
# The two-slot IVC over the light and the refresh step on the lane cube

Decision records: `paper/decisions/DR-020-refresh.md`, sections 2, 3 and 5, and
`paper/decisions/DR-030-hybrid-encoding.md`, unit H4. The two-slot scheme of
`Spec.IVC.Scheme.TwoSlot` with the lane accumulator in both slots, as `Spec.IVC.Scheme.V1`'s
`LaneIVC` is Construction 2 with it in one slot. A slot folds the instances of one circuit, so each
circuit kind has its own CCS, lane layout and `pp`. Both slots commit under one key.

* `LaneStepCircuit`: one step circuit: its CCS's matrices and terms, its lane layout and the
  layout's words in `pp`.
* `LaneTwoSlotIVC`: the sponge and parameter words, the commitment key's seed, the circuit of each
  kind, the state width `w` that both CCSs share, the digit base `b`, the cap on a slot's depth,
  the refresh's `K` children, the coefficient slots `idx`, the readings' points `bits`, and the
  application.
* `cs`, `dk`, `lay`, `key`, `pp`, `ppElems`, `xof`, `rxof`, `digest`: each kind's CCS at width `w`,
  decider key, layout and `pgl/pp`, the commitment key, the light and the refresh step's hashes on
  a kind's CCS, and the accumulator digest, which is the same for both.
* `stateElems`, `stateHash`: `h_i = H(pp_light, pp_refresh, i, z_0, z_i, digest(light slot),
  digest(refresh slot), previous kind, light depth, refresh depth)`. A slot enters through its
  digest alone.
* `folds`, `config`, `scheme`: the light fold is `laneFsVerify` at the selected slot's depth as the
  fold index, below the cap; the refresh fold is `laneRefreshFsVerify` at radix `3` with `K`
  children. Both run on the CCS, hashes and `pp` of the fresh instance's kind. Proofs are their
  bytes, since the two CCSs may differ in degree.
* `kindValid`, `stepOrRest`, `configWithRest`, `schemeWithRest`, `ScheduledRun`, `restWitness`,
  `withRests`, `applicationSteps`: the scheme whose refresh steps run no application
  (`paper/decisions/DR-046-application-free-refresh.md`). A light step takes a witness of the
  application's block and a refresh step a rest; a run on the schedule has each step valid for
  its kind.
* `Layout`, `opens`, `relations`, `finalCheck`: a slot opens by `laneDecide` under its kind's CCS
  and layout; a fresh witness carries its kind and reads through that kind's layout; breaks are
  Module-SIS solutions for the key. The running relation is at `Params.TwoSlot.gamma K`
  of each depth and the final check at `Params.TwoSlot.limit K`.
* `prover`: the honest prover from `laneHonestStep`, `laneRefreshHonestStep` and each layout's
  `write`.
* `StepSound`, `LaneEncodes`, `StepComplete`: what the scheme asks of each step circuit, as
  `LaneIVC.FPrimeSound` and `LaneIVC.FPrimeComplete` ask of `F'`.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

deriving instance DecidableEq for LaneAccC

/-- Equality of hash inputs, decided field by field from the decisions for keys, states and
running instances. -/
def hashInputDecEq {T : Types} [DecidableEq T.Key] [DecidableEq T.State]
    [DecidableEq T.Running] : DecidableEq (HashInput T) := fun a b =>
  decidable_of_iff (a.key = b.key ∧ a.iteration = b.iteration ∧ a.z0 = b.z0 ∧
      a.current = b.current ∧ a.running = b.running) (by
    cases a
    cases b
    simp)

/-- One step circuit of the two-slot IVC: the matrices and terms of its CCS on `2^{ℓ₀+ℓ₁}` rows and
`2^{ℓz}` columns, the lane layout of those columns on `2^{ℓ₁}` ring elements, and the layout's
words in `pp`. -/
structure LaneStepCircuit (q N ℓ₀ ℓ₁ ℓz s : ℕ) where
  mats : Fin s → List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz))
  terms : List (Fin q × List (Fin s))
  lay : LaneLayoutC ℓz (2 ^ ℓ₁) N
  layWords : List ℕ

/-- The two-slot IVC over the steps on the lane cube: the sponge and parameter words, the seed of
the commitment key of both slots, the light and the refresh step circuit, the state width `w` of
both CCSs with a column for every state coordinate, the digit base `b`, the cap on a slot's depth,
the refresh's `K` children, the coefficient slots `idx`, the readings' points `bits`, and the
application `app`, a block of rows on states of `zw` field elements. -/
structure LaneTwoSlotIVC (q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ) where
  sponge : Duplex.Sponge q
  params : List ℕ
  seed : List UInt8
  circuits : Slots (LaneStepCircuit q N ℓ₀ ℓ₁ ℓz s)
  w : ℕ
  two_w_lt : w + w < 2 ^ ℓz
  b : ℕ
  cap : ℕ
  K : ℕ
  idx : (Fin ℓ₀ → Bool) ≃ Fin M
  bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)
  zw : ℕ
  app : Exec.Circuit.Block q zw

namespace LaneTwoSlotIVC

variable [NeZero q] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- A witness's width: `z_{i+1}` and the block's own columns. -/
abbrev ww : ℕ :=
  X.zw + X.app.k

/-- The application's step: `z_{i+1}`, a witness's first `zw` elements. -/
def F : (Fin X.zw → Fin q) → (Fin X.ww → Fin q) → Fin X.zw → Fin q :=
  X.app.step

/-- `ω` is a witness of a step from `z`: the block's rows hold at the local assignment
`(1, z, ω)`. -/
def valid (z : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q) : Prop :=
  X.app.valid z ω

/-- The CCS of a kind, at the state width `w` that both kinds share. -/
abbrev cs (kind : CircuitKind) : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s :=
  ⟨(X.circuits.get kind).mats, (X.circuits.get kind).terms, X.w⟩

/-- The decider key of a kind: the seed and that kind's CCS. -/
def dk (kind : CircuitKind) : DeciderKey q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s :=
  ⟨X.seed, X.cs kind, X.two_w_lt⟩

/-- The lane layout of a kind. -/
abbrev lay (kind : CircuitKind) : LaneLayoutC ℓz (2 ^ ℓ₁) N :=
  (X.circuits.get kind).lay

/-- The raw types of the two-slot scheme over the steps on the lane cube: `pp`'s 4 field elements
of each kind as the key, a circuit's output state as the digest, the application's states and
witnesses, the accumulator in generator form, a fresh commitment with its public state, each fold
proof as its bytes, accumulator witnesses and Module-SIS solutions of `2^ℓ₁` ring elements, and
fresh witnesses of `2^ℓ₁` ring elements with the kind of their circuit. -/
abbrev shape : Shape where
  Key := Slots (Fin 4 → Fin q)
  Digest := Fin X.w → Fin q
  State := Fin X.zw → Fin q
  Witness := Fin X.ww → Fin q
  Acc := LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N
  Inst := (Fin κ → RqC q N) × (Fin (X.w + X.w) → Fin q)
  LightProof := List UInt8
  RefreshProof := List UInt8
  AccWitness := Fin (2 ^ ℓ₁) → RqC q N
  FreshWitness := CircuitKind × (Fin (2 ^ ℓ₁) → RqC q N)
  Break := Fin (2 ^ ℓ₁) → RqC q N

/-- The scheme's types: a running instance is the schedule with both accumulators, and a running
witness is one accumulator witness per slot. -/
abbrev types : Types :=
  X.shape.types

/-- How a circuit's assignment reads as its input and output, and how an input and output are
written as one. The reading looks at the private columns alone: the link rows copy the public
ones. -/
structure Layout (kind : CircuitKind) where
  read : (Fin (2 ^ ℓz) → Fin q) → Input X.types × Output X.types
  write : Input X.types → Output X.types → Fin (2 ^ ℓz) → Fin q
  read_priv : ∀ z z' : Fin (2 ^ ℓz) → Fin q, (∀ c, (X.cs kind).isPub c = false → z c = z' c) →
    read z = read z'

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- DR-011's `pgl/pp` of a kind's decider key: the seed, `κ`, the key's `2^ℓ₁` ring elements, that
kind's CCS and its layout's words. -/
def pp (kind : CircuitKind) : List UInt8 :=
  ppDigest q X.sponge X.params X.seed κ (2 ^ ℓ₁) (X.cs kind)
    (X.circuits.get kind).layWords

/-- Each kind's `pp` as 4 field elements: the scheme's key, which both circuits take as advice. -/
def ppElems : Slots (Fin 4 → Fin q) :=
  ⟨fun j => (Duplex.elemsOfBytes (q := q) (X.pp .light)).getD j.val 0,
    fun j => (Duplex.elemsOfBytes (q := q) (X.pp .refresh)).getD j.val 0⟩

/-- DR-011's commitment key of `2^ℓ₁` ring elements from the seed, for both slots. -/
def key : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N) :=
  deriveKey q N κ (2 ^ ℓ₁) X.seed

/-- DR-008's hashes of the light step on a kind's CCS. -/
def xof (kind : CircuitKind) : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t :=
  laneHash X.sponge X.params N κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs kind).degree) s ℓ₂ t X.w

/-- DR-008's hashes of the refresh step with `K` children on a kind's CCS. -/
def rxof (kind : CircuitKind) : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t :=
  laneRefreshHash X.sponge X.params N κ ℓ₀ ℓ₁ (mergedKh X.b (X.cs kind).degree) s ℓ₂ t X.w X.K

/-- The accumulator digest, which reads neither the CCS nor the kind of step. -/
def digest : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N → List UInt8 :=
  (X.xof .light).digest

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- Every light and refresh hash of the scheme digests an accumulator as `digest` does. -/
theorem digest_eq (kind : CircuitKind) :
    (X.xof kind).digest = X.digest ∧ (X.rxof kind).digest = X.digest :=
  ⟨rfl, rfl⟩

/-- The field element of a circuit kind: `0` for light and `1` for refresh. -/
def kindElem : CircuitKind → Fin q
  | .light => Fin.ofNat q 0
  | .refresh => Fin.ofNat q 1

/-- The state hash's input: each kind's 4 key elements, `i`, `z_0`, `z_i`, the 4 elements of each
slot's digest, the kind of the circuit that ran last, and each slot's depth. -/
def stateElems (h : HashInput X.types) : List (Fin q) :=
  List.ofFn h.key.light ++ List.ofFn h.key.refresh ++ [Fin.ofNat q h.iteration] ++
    List.ofFn h.z0 ++ List.ofFn h.current ++
    Duplex.elemsOfBytes (X.digest h.running.slots.light) ++
    Duplex.elemsOfBytes (X.digest h.running.slots.refresh) ++
    [kindElem h.running.schedule.previous, Fin.ofNat q h.running.schedule.depths.light,
      Fin.ofNat q h.running.schedule.depths.refresh]

/-- The state hash's I/O pattern: both `pp`s' 8 elements, `i`, `z_0` and `z_i` of `zw` each, both
slots' digests of 4 each, the previous kind and both depths, then `w` elements. -/
def statePattern (zw w : ℕ) : List Op :=
  [Duplex.absorbPattern "ivc/state" (4 + 4 + 1 + (zw + zw) + (4 + 4) + 3),
    Duplex.squeezePattern "ivc/digest" kindF w]

/-- The state hash's tag, under DR-018's domain with the two-slot pattern. -/
def stateTag : Fin q × Fin q :=
  Duplex.tag (q := q) StackIVC.ivcDomainLabel X.params (statePattern X.zw X.w)

/-- `h = H(pp_light, pp_refresh, i, z_0, z_i, digest(light slot), digest(refresh slot), previous
kind, light depth, refresh depth)`: DR-008's sponge on `stateElems`, squeezing `w` elements. -/
def stateHash (h : HashInput X.types) : Fin X.w → Fin q :=
  fun j => (Duplex.hash X.sponge X.stateTag (X.stateElems h) X.w).getD j.val 0

/-- The statement that a fold of either kind absorbs: the `pp` of the fresh instance's kind, the
selected slot's depth as the fold index, the accumulator, and the fresh commitment with its public
state. -/
def statement (key : Slots (Fin 4 → Fin q)) (kind : CircuitKind) (depth : ℕ)
    (acc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N)
    (u : (Fin κ → RqC q N) × (Fin (X.w + X.w) → Fin q)) :
    LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t (X.cs kind).w :=
  ⟨Duplex.bytesOfElems (List.ofFn (key.get kind)), depth, acc, u.1, u.2⟩

/-- The folds: the light fold is `laneFsVerify` below the cap, and the refresh fold is
`laneRefreshFsVerify` at radix `3` with `K` children up to the cap, each on the CCS and hashes of
the fresh instance's kind. -/
def folds : Folds X.shape where
  light key kind depth acc u π :=
    (laneFsVerify (X.xof kind) (X.cs kind) X.b X.cap X.idx X.bits
      (X.statement key kind depth acc u) π).map Prod.fst
  refresh key kind depth acc u π :=
    (laneRefreshFsVerify (X.rxof kind) (X.cs kind) 3 X.K X.b (X.cap + 1) X.idx X.bits
      (X.statement key kind depth acc u) π).map Prod.fst

/-- The two-slot scheme's data: both slots start at `laneInitAcc`, and a fresh instance carries its
output state. -/
def configWithEquality (equal : DecidableEq (HashInput X.types)) : Config X.shape where
  cap := X.cap
  key := X.ppElems
  folds := X.folds
  init := laneInitAcc
  step := X.F
  valid := X.valid
  hash := X.stateHash
  out u j := u.inst.2 (Fin.natAdd X.w j)
  decEq := equal

/-- The two-slot scheme's data with equality of hash inputs decided field by field
(`hashInputDecEq`). -/
def config : Config X.shape :=
  X.configWithEquality (hashInputDecEq (T := X.shape.types))

/-- The two-slot IVC as a scheme of Construction 2. -/
def scheme : Scheme X.types :=
  X.config.scheme

/-! ## Refresh steps that run no application -/

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The witness of a rest at `z`: `z` as the next state, and `0` on the block's own columns. -/
def restWitness (z : Fin X.zw → Fin q) : Fin X.ww → Fin q :=
  Exec.Circuit.restWitness X.app.k z

/-- **What a step of a kind takes as a witness.** A light step runs the application: the
block's rows hold. A refresh step runs none: its witness is the rest's, whose next state is the
state. The refresh circuit has no column for the block's own, so they are `0`. -/
def kindValid (kind : CircuitKind) (z : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q) : Prop :=
  match kind with
  | .light => X.app.valid z ω
  | .refresh => ω = X.restWitness z

/-- `ω` is a witness of an application step from `z`, or of a rest at `z`. -/
def stepOrRest (z : Fin X.zw → Fin q) (ω : Fin X.ww → Fin q) : Prop :=
  X.app.valid z ω ∨ Exec.Circuit.Rests z ω

/-- The two-slot scheme's data when a refresh step runs no application: `configWithEquality`
with a witness valid when it is an application step or a rest. -/
def configWithRest (equal : DecidableEq (HashInput X.types)) : Config X.shape where
  cap := X.cap
  key := X.ppElems
  folds := X.folds
  init := laneInitAcc
  step := X.F
  valid := X.stepOrRest
  hash := X.stateHash
  out u j := u.inst.2 (Fin.natAdd X.w j)
  decEq := equal

/-- **The two-slot IVC whose refresh steps run no application**, as a scheme of
Construction 2. -/
def schemeWithRest : Scheme X.types :=
  (X.configWithRest (hashInputDecEq (T := X.shape.types))).scheme

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **A run on the schedule**: `TwoSlot.ScheduledRun` at the cap, with `kindValid` and the
application's step. -/
def ScheduledRun : Schedule → X.shape.State → List X.shape.Witness → Prop :=
  TwoSlot.ScheduledRun X.cap X.kindValid X.F

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **An application run with the rests that the schedule asks for**, from the first step. -/
def withRests (z0 : X.shape.State) (ωs : List X.shape.Witness) : List X.shape.Witness :=
  TwoSlot.insertRests X.cap X.F X.restWitness base z0 ωs

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **The application's witnesses in a run on the schedule**: those of its light steps. -/
def applicationSteps (ωs : List X.shape.Witness) : List X.shape.Witness :=
  TwoSlot.lightSteps X.cap base ωs

/-- How the scheme's data opens. A slot's accumulator is in DR-030's relation under that slot's
CCS and layout at a bound (`laneDecide`). A fresh witness names its kind, opens the commitment with
norm at most `βf`, and its decoding with its public columns set to the instance's state satisfies
that kind's CCS; it reads through that kind's layout. A break is a Module-SIS solution at `β` for
the key read over `R_q`. -/
def opens (βf β : ℕ) (lay : ∀ kind, X.Layout kind) : Opens X.shape where
  acc kind bound a w :=
    laneDecide (X.lay kind) X.idx X.bits (X.cs kind) X.key bound a w = true
  fresh kind u w := w.1 = kind ∧ X.key *ᵥ w.2 = u.1 ∧ (∀ j, RqC.infNorm (w.2 j) ≤ βf) ∧
    (X.cs kind).satC (pubZC (X.lay kind) (X.cs kind) u.2 w.2) = true
  read w := (lay w.1).read ((X.lay w.1).decodeLaneC w.2)
  breaks v := IsMSISSolution (negaNorm q N) (X.key.map RqC.toRq) β fun j => RqC.toRq (v j)

/-- The relations at the extraction's bounds: both depths within the cap and each slot open at
`Params.TwoSlot.gamma K` of its depth. -/
def relations (βf β : ℕ) (lay : ∀ kind, X.Layout kind) : Relations X.types :=
  TwoSlot.relations X.cap (Params.TwoSlot.gamma X.K) (X.opens βf β lay)

/-- The final check on both slot witnesses in the clear: both depths within the cap, and
`laneDecide` on each slot at `Params.TwoSlot.limit K` of its depth. -/
def finalCheck (_ : ℕ) (U : Running X.shape.Acc) (W : Slots X.shape.AccWitness) : Prop :=
  U.schedule.within X.cap ∧ ∀ slot,
    laneDecide (X.lay slot) X.idx X.bits (X.cs slot) X.key
      (Params.TwoSlot.limit X.K (U.schedule.depths.get slot)) (U.slots.get slot) (W.get slot) = true

/-- The honest prover's parts: `laneHonestStep` and `laneRefreshHonestStep` on the selected slot
with its depth as the fold index, the zero witness of `laneInitAcc`, and each circuit's assignment
through its layout, encoded on its lanes and committed. -/
def prover (lay : ∀ kind, X.Layout kind) : Prover X.shape where
  light key kind depth a W x w :=
    let step := laneHonestStep (X.xof kind) (X.cs kind) X.b (X.lay kind) X.idx X.bits X.key
      (Duplex.bytesOfElems (List.ofFn (key.get kind))) ⟨a, W, depth⟩ x.2 w.2
    (step.2.1, step.2.2.acc, step.2.2.w)
  refresh key kind depth a W x w :=
    let step := laneRefreshHonestStep (X.rxof kind) (X.cs kind) 3 X.K X.b (X.lay kind) X.idx X.bits
      X.key (Duplex.bytesOfElems (List.ofFn (key.get kind))) ⟨a, W, depth⟩ x.2 w.2
    (step.2.1, step.2.2.acc, step.2.2.w)
  init := 0
  write kind inp out :=
    let z := (lay kind).write inp out
    ((X.key *ᵥ (X.lay kind).encodeLaneC z, (X.cs kind).pubOf z),
      (kind, (X.lay kind).encodeLaneC z))
  blank := ⟨.light, (0, 0)⟩
  blankProof := .inl []

/-! ## What the scheme asks of each step circuit -/

/-- A step circuit is sound for its layout: every assignment with the constant `1` in column `0`
that satisfies its CCS reads as an input and output of the two-slot augmented transition, with the
output's `x` as its output state and `h_i` as its input state, and with an iteration `i` such that
`i + 1 < q`. -/
def StepSound (kind : CircuitKind) (lay : X.Layout kind) : Prop :=
  ∀ z : Fin (2 ^ ℓz) → Fin q, (∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) →
    (X.cs kind).satC z = true →
      X.scheme.Transition (lay.read z).1 (lay.read z).2 ∧
        (X.cs kind).outOf z = (lay.read z).2.x ∧
        (X.cs kind).inOf z = X.stateHash (lay.read z).1.prior ∧
        (lay.read z).1.iteration + 1 < q

/-- A kind's lane layout encodes `z`: every private column but the constant one has a positive
width or holds `0`, so the lane encoding decodes to `z` there, and every column of positive width
fits its span, so the encoding's digits are in `{−1, 0, 1}`. -/
def LaneEncodes (kind : CircuitKind) (z : Fin (2 ^ ℓz) → Fin q) : Prop :=
  (∀ c : Fin ℓz → Bool, c ≠ (fun _ => false) → (X.cs kind).isPub (binEquiv ℓz c) = false →
    1 ≤ (X.lay kind).span.width c ∨ z (binEquiv ℓz c) = 0) ∧
  ∀ c : Fin ℓz → Bool, 1 ≤ (X.lay kind).span.width c →
    |centre (z (binEquiv ℓz c))| ≤ balReach 3 1 ((X.lay kind).span.width c)

/-- A step circuit is complete for its layout: every input and output of the two-slot augmented
transition that it serves, the base step or a step whose fold the schedule selects with the
circuit's kind, with an iteration `i` such that `i + 1 < q`, is written as an assignment with `1`
in column `0` that satisfies its CCS, holds `x` and `h_i` as its output and input states, and that
its lane layout encodes. The assignment need not read back as the input: a proof is any byte
string and a depth any number, and the base step leaves both free. -/
def StepComplete (kind : CircuitKind) (lay : X.Layout kind) : Prop :=
  ∀ inp out, X.scheme.Transition inp out → inp.iteration + 1 < q →
    (inp.iteration = 0 ∨ inp.running.schedule.kind X.cap = kind) →
    (∀ j : Fin (2 ^ ℓz), j.val = 0 → lay.write inp out j = 1) ∧
      (X.cs kind).satC (lay.write inp out) = true ∧
      (X.cs kind).outOf (lay.write inp out) = out.x ∧
      (X.cs kind).inOf (lay.write inp out) = X.stateHash inp.prior ∧
      X.LaneEncodes kind (lay.write inp out)

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
