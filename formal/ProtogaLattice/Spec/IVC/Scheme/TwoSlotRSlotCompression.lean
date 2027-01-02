import ProtogaLattice.Spec.IVC.Scheme.TwoSlotR
import ProtogaLattice.Implementation.Folding.Lane.Computation.Compress

/-!
# Variant R: the compression argument in place of the two lattice slot witnesses

Decision records: `paper/decisions/DR-043-slot-compression.md`,
`paper/decisions/DR-028-akita-compression.md`, sections 1 and 7, and
`paper/decisions/DR-041-refresh-certificate.md`, section 7. Specification only.

The deployed final verifier of variant R (`VariantR.RAccepts`) reads one witness for each lattice
slot and runs the two-slot final check `LaneTwoSlotIVC.finalCheck` on them: both depths within
the cap, and `laneDecide` on each slot at `Params.TwoSlot.limit K` of its depth. Here the two
witnesses are replaced by one compression argument with two claims, one for each slot, in the
verifier model of `Spec.Compression.Verifier` that the single-lane compressed final verifier
uses (`Implementation.IVC.Verifier.Final`). Both claims are running claims with a table. There is
no fresh claim: `RAccepts` folds the last fresh instance before it decides.

The coefficient ring is `F_q[X]/(X^{2^ℓ₀} + 1)` with the coefficient slots `binEquiv ℓ₀`, as the
claims of `Implementation.Folding.Lane.Computation.Compress` ask.

* `slotAt`, `claimOf`: claim `0` is the light slot and claim `1` the refresh slot.
* `slotBound`: a claim's table bound, `Params.TwoSlot.limit K` of its slot's depth.
* `SlotCompression`: the argument's setup: the coefficient slots are `binEquiv ℓ₀`, the lookup
  challenges, the row variables, one layout of `W` for every depth, the column point's variables
  and the zeros of `V`'s opening point.
* `SlotCompression.argParams`, `vf`: the argument's parameters and verifier data at the slots'
  depths. Both claims share the commitment key `X.key`.
* `SlotOutcome`, `SlotResult`: what the verifier accepts, and a result of its state-restoration
  experiment.
* `SlotCompression.Checks`: each claim's check against its slot's accumulator (`ClaimCheck` with
  the scalar `laneScale`).
* `SlotCompression.game`: **the compressed slot check as one public-coin game.** The prover names
  the lattice running instance, whose depths must be within the cap, the claims' values and `W`;
  the argument runs with ideal Akita openings; the verifier checks each claim.
* `SlotCompression.slotWitnesses`, `Clear`: the witnesses that an outcome's `W` holds on the two
  claims' slices, and the two-slot final check on them.
* `SlotWitnessed`, `SlotForged`: an outcome whose running instance has slot witnesses that pass
  the two-slot final check, and a result with an accepted outcome that has none.
* `VariantR.withSlots`, `VariantR.CompressedAccepts`: **the deployed final verifier with the
  argument in place of the slot witnesses.** The proof's decider part is the argument's result
  and the certificate part; the verifier asks that the argument was accepted for the running
  instance that the last fold returns.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane ProtogaLattice.RoK
open scoped Matrix

namespace LaneTwoSlotIVC

/-- Claim `0` is the light slot and claim `1` the refresh slot. -/
def slotAt : Fin 2 → CircuitKind
  | 0 => .light
  | 1 => .refresh

/-- The claim of a slot. -/
def claimOf : CircuitKind → Fin 2
  | .light => 0
  | .refresh => 1

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]

/-- The table bound of a claim: the honest bound `Params.TwoSlot.limit K` at its slot's depth. -/
def slotBound (X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (depths : Slots ℕ)
    (c : Fin 2) : ℕ :=
  Params.TwoSlot.limit X.K (depths.get (slotAt c))

/-- **The setup of the compressed slot check** for the two-slot IVC `X` over
`F_q[X]/(X^{2^ℓ₀} + 1)`: the coefficient slots are `binEquiv ℓ₀`, the argument's lookup
challenges and row variables, the layout of `W` for the two claims, the variables of the column
point and the zeros of `V`'s opening point. One layout serves every depth. -/
structure SlotCompression (X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) where
  idx : X.idx = binEquiv ℓ₀
  lookups : ℕ
  rowVars : ℕ
  layout : Compress.Layout 2
  columnVars : ℕ
  zeros : ℕ

/-- What the verifier of the compressed slot check accepts: the lattice running instance, the
two claims' values and `W`. -/
abbrev SlotOutcome (X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : Type :=
  Running X.shape.Acc × (Fin 2 → ClaimValues (ZMod q) (Fq2 q r)) × (ℕ → ZMod q)

/-- A result of the state-restoration experiment of the compressed slot check. -/
abbrev SlotResult (X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : Type :=
  Option (Option (SlotOutcome X))

variable [Fact q.Prime] [Fact (NonSquare q r)]

instance (X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) :
    Nonempty (Running X.shape.Acc) :=
  ⟨⟨base, ⟨laneInitAcc, laneInitAcc⟩⟩⟩

local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

namespace SlotCompression

variable {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} (S : X.SlotCompression)

/-- The private CCS of a claim's slot, its public columns at zero. -/
noncomputable def priv (_ : X.SlotCompression) (c : Fin 2) :
    FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s :=
  (X.cs (slotAt c)).toSpec.priv (X.cs (slotAt c)).pubSet

/-- **The argument's parameters at the slots' depths**: claim `c` has its slot's private CCS and
lane layout and the table `[−limit K d, limit K d]` at its slot's depth `d`. Both claims share
the commitment key. -/
noncomputable abbrev argParams (depths : Slots ℕ) :
    Compression.Verifier.Params (ZMod q) (Fq2 q r) :=
  Lane.params (E := Fq2 q r) (X.key.map RqC.toRq) (fun c => (X.lay (slotAt c)).span) S.priv
    (X.slotBound depths) (fun _ => true) S.lookups S.rowVars S.layout

/-- The verifier's data at the slots' depths, `laneVerifier`. -/
noncomputable def vf (depths : Slots ℕ) : VerifierData (S.argParams depths) :=
  laneVerifier (X.key.map RqC.toRq) (fun c => (X.lay (slotAt c)).span) S.priv
    (X.slotBound depths) (fun _ => true) S.lookups S.rowVars S.layout S.columnVars S.zeros

/-- Each claim passes its check against its slot's accumulator, with the witness multiplier's
scalar `laneScale`. -/
def Checks (U : Running X.shape.Acc) (st : Fin 2 → ClaimValues (ZMod q) (Fq2 q r)) : Prop :=
  ∀ c, ClaimCheck bF (S.priv c) (toLaneAcc (binEquiv ℓ₀) X.bits (U.slots.get (slotAt c)))
    (laneScale X.bits (U.slots.get (slotAt c))) (st c)

/-- **The compressed slot check as one public-coin game.** The prover names the lattice running
instance, whose depths must be within the cap. The prover names the two claims' values and `W`,
and the argument runs with ideal Akita openings. The verifier then checks each claim against its
slot's accumulator. -/
noncomputable def game : Game (Option (SlotOutcome X)) :=
  .recv (Running X.shape.Acc) fun U => by
    classical
    exact if U.schedule.within X.cap then
      Game.bind (Compression.Verifier.game (S.vf U.schedule.depths)) fun res =>
        .pure (res.bind fun o => if S.Checks U o.1 then some (U, o.1, o.2) else none)
    else .pure none

/-- The slot witnesses that `W` holds on the two claims' slices. -/
def witnessesOf (W : ℕ → ZMod q) : Slots X.shape.AccWitness :=
  ⟨sliceWitnessC W (S.layout.witness (claimOf .light)),
    sliceWitnessC W (S.layout.witness (claimOf .refresh))⟩

/-- The slot witnesses of an outcome. -/
def slotWitnesses (o : SlotOutcome X) : Slots X.shape.AccWitness :=
  S.witnessesOf o.2.2

/-- **The two-slot final check accepts the outcome's running instance with the slot witnesses
that its `W` holds.** -/
def Clear (o : SlotOutcome X) : Prop :=
  X.finalCheck 0 o.1 (S.slotWitnesses o)

end SlotCompression

/-- The outcome's running instance has slot witnesses that pass the two-slot final check. -/
def SlotWitnessed {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (o : SlotOutcome X) : Prop :=
  ∃ W : Slots X.shape.AccWitness, X.finalCheck 0 o.1 W

/-- **The verifier accepts a running instance that no slot witnesses make pass the two-slot
final check.** -/
def SlotForged {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    (res : SlotResult X) : Prop :=
  ¬ ∀ a, res = some a → ∀ o, a = some o → SlotWitnessed o

namespace VariantR

variable {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
  [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

omit [Fact (NonSquare q r)] in
/-- A claim with the slot witnesses `W` as the lattice part of its decider part. -/
def withSlots {D : Type} (W : Slots X.shape.AccWitness) (claim : Claim R.types (D × R.Final)) :
    Claim R.types (Slots X.shape.AccWitness × R.Final) :=
  ⟨claim.steps, claim.z0, claim.zn,
    claim.proof.map fun p => ⟨p.running, p.fresh, p.proof, (W, p.decider.2)⟩⟩

/-- **The deployed final verifier of variant R with the compressed slot check**, on the
permutation `O`. It is `RAccepts` with one change: the proof's decider part holds the result of
the slot argument in place of the two slot witnesses, and the verifier asks that the argument was
accepted for the lattice running instance that the last fold returns. The certificate part and
its checks are those of `RAccepts`. -/
def CompressedAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (claim : Claim R.types (SlotResult X × R.Final)) : Prop :=
  R.scheme.Accepts (fun _ U p => ∃ o : SlotOutcome X, p.1 = some (some o) ∧ o.1 = U.1) claim ∧
    (∀ p, claim.proof = some p → (R.finalCheckM p.decider.2).run O = true ∧
      p.decider.2.Opens R p.running p.fresh ∧ p.decider.2.Short R) ∧
    claim.steps < q

end VariantR

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
