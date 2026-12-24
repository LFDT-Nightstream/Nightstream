import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificate

/-!
# In-range collisions and the extractor of variant L as a function of the trace

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Security argument", the
statement for variant L. Specification only.

The state hash absorbs the iteration and both depths as elements of `ℤ_q`
(`LaneTwoSlotIVC.stateElems`), while a hash input holds them as natural numbers. Two inputs that
differ by `q` in one of them have one hash without any work, so a collision counts only between
inputs whose three numbers are below `q`.

* `InRange`: the iteration and both depths of a hash input are below `q`.
* `SpongeCollision`: two hash inputs in range with one state hash, where the sponge absorbed
  different elements, or one slot holds different accumulators whose digests give the state hash
  the same elements.
* `InRangeValid`: an extraction is the witnesses of a valid run or a `SpongeCollision`.
* `StepRanged`: a layout reads both depths of the input's running instance below `q`.
* `traceAnswer`, `certExtractionOf`: the forward answers that a trace holds, and **the extractor
  of variant L as a function of the trace and the claim alone**: `certExtraction` on those
  answers.
-/

namespace ProtogaLattice.RoK

variable {S : Type*} [DecidableEq S] [Zero S]

/-- The forward answer that a trace holds for `x`: the answer of its first forward query at `x`,
and `0` where it holds none. -/
def traceAnswer (tr : List (PermQuery S × S)) (x : S) : S :=
  ((tr.find? fun e => e.1 = Sum.inl x).map Prod.snd).getD 0

end ProtogaLattice.RoK

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- The iteration and both depths of a hash input are below `q`, so `stateElems` reads them
without reduction. -/
def InRange (h : HashInput X.types) : Prop :=
  h.iteration < q ∧ ∀ slot, h.running.schedule.depths.get slot < q

/-- A layout reads both depths of the input's running instance below `q`, on every
assignment. -/
def StepRanged (kind : CircuitKind) (lay : X.Layout kind) : Prop :=
  ∀ (z : Fin (2 ^ ℓz) → Fin q) (slot : CircuitKind),
    (lay.read z).1.running.schedule.depths.get slot < q

variable [Fact (NonSquare q r)] [NeZero N]

/-- **A collision of the state hash between inputs in range.** Both inputs are in range and
have one state hash, and either the sponge absorbed different elements for them, or one slot
holds different accumulators in them whose digests give the state hash the same elements. -/
def SpongeCollision (a b : HashInput X.types) : Prop :=
  X.InRange a ∧ X.InRange b ∧ X.stateHash a = X.stateHash b ∧
    (X.stateElems a ≠ X.stateElems b ∨
      ∃ slot, a.running.slots.get slot ≠ b.running.slots.get slot ∧
        Duplex.elemsOfBytes (q := q) (X.digest (a.running.slots.get slot)) =
          Duplex.elemsOfBytes (X.digest (b.running.slots.get slot)))

/-- An extraction is valid in range for a claim: the witnesses of a valid run of the claim's
length from `z_0` to `z_n`, or a `SpongeCollision`. -/
def InRangeValid {P : Type} (c : Claim X.types P) (e : Extraction X.types) : Prop :=
  e.ValidWith X.scheme X.SpongeCollision c

variable {X} {K : Type} [Field K] [Algebra (ZMod q) K] [DecidableEq K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}

/-- **The extractor of variant L as a function of the trace and the claim.** It is
`certExtraction` with every call of the permutation answered from the trace: the challenges of
each certificate are the answers that the trace holds for the calls of that certificate's
transcript. It reads no permutation, makes no query, runs no prover and searches for nothing. -/
noncomputable def certExtractionOf (lay : ∀ kind, X.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp))
    (c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)) : Extraction X.types :=
  X.certExtraction lay C₀ ec (traceAnswer tr) tr c

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
