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
* `Duplex.HashCollision`: two different inputs to the sponge hash at one tag and one output
  length with one output.
* `digestTag`, `digestInput`: the tag of the accumulator digest's sponge and the elements it
  absorbs for an accumulator, so that `digest a` is the bytes of
  `Duplex.hash sponge digestTag (digestInput a) 4`.
* `SpongeCollision`: two hash inputs in range with one state hash, and a `Duplex.HashCollision`:
  of the state sponge on the elements absorbed for the two inputs, or of the digest sponge on the
  elements absorbed for the two accumulators of one slot.
* `InRangeValid`: an extraction is the witnesses of a valid run or a `SpongeCollision`.
* `IsHistory`, `IsCollision`: the two cases of `InRangeValid`, each as a predicate.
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

namespace ProtogaLattice.Exec.Duplex

variable {q : ℕ} [NeZero q]

/-- **A collision of the sponge hash**: two different lists of elements for which the sponge `S`,
started at `tag` and squeezing `n` elements, gives one output. -/
def HashCollision (S : Sponge q) (tag : Fin q × Fin q) (n : ℕ) (x y : List (Fin q)) : Prop :=
  x ≠ y ∧ hash S tag x n = hash S tag y n

end ProtogaLattice.Exec.Duplex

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

/-- The tag of the accumulator digest's sponge: DR-008's accumulator domain with the digest's
pattern. -/
def digestTag : Fin q × Fin q :=
  Duplex.tag (q := q) accDomainLabel X.params (laneAccPattern N κ ℓ₀ ℓ₁ s ℓ₂ t)

/-- The elements that the digest's sponge absorbs for an accumulator: the 8-byte words of
`laneAccBytes`. -/
def digestInput (acc : X.shape.Acc) : List (Fin q) :=
  Duplex.elemsOfBytes (laneAccBytes acc)

/-- **A collision of a fixed sponge hash between inputs in range.** Both inputs are in range and
have one state hash, and one of two hashes collides on different inputs. Either the state sponge,
at `stateTag` with `w` output elements, gives one output on the different element lists
`stateElems a` and `stateElems b`. Or for one slot the digest sponge, at `digestTag` with 4
output elements, gives one output on the different element lists `digestInput` of the slot's
accumulator in `a` and in `b`. -/
def SpongeCollision (a b : HashInput X.types) : Prop :=
  X.InRange a ∧ X.InRange b ∧ X.stateHash a = X.stateHash b ∧
    (Duplex.HashCollision X.sponge X.stateTag X.w (X.stateElems a) (X.stateElems b) ∨
      ∃ slot, Duplex.HashCollision X.sponge X.digestTag 4
        (X.digestInput (a.running.slots.get slot)) (X.digestInput (b.running.slots.get slot)))

/-- An extraction is valid in range for a claim: the witnesses of a valid run of the claim's
length from `z_0` to `z_n`, or a `SpongeCollision`. -/
def InRangeValid {P : Type} (c : Claim X.types P) (e : Extraction X.types) : Prop :=
  e.ValidWith X.scheme X.SpongeCollision c

/-- An extraction is the witnesses of a valid run of the claim's length from `z_0` to `z_n`. -/
def IsHistory {P : Type} (c : Claim X.types P) (e : Extraction X.types) : Prop :=
  ∃ ws, e = .history ws ∧ ws.length = c.steps ∧ X.scheme.ValidRun c.z0 ws ∧
    ws.foldl X.scheme.step c.z0 = c.zn

/-- An extraction is two hash inputs that are a `SpongeCollision`. -/
def IsCollision (e : Extraction X.types) : Prop :=
  ∃ a b, e = .collision a b ∧ X.SpongeCollision a b

variable {X} {K : Type} [Field K] [Algebra (ZMod q) K] [DecidableEq K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}

/-- **The extractor of variant L as a function of the trace and the claim.** It is
`certExtraction` with every call of the permutation answered from the trace: the challenges of
each certificate are the answers that the trace holds for the calls of that certificate's
transcript. It reads no permutation, makes no query and reruns no prover. Lean compiles the
definition, so it makes no classical choice. Its parameters may: the corrector `ec`, the decoder
of `C₀`, the compiled steps of `Zs` with their coordinates, the layouts `lay`, and the field
operations and equality test of `K`. -/
def certExtractionOf (lay : ∀ kind, X.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp))
    (c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)) : Extraction X.types :=
  X.certExtraction lay C₀ ec (traceAnswer tr) tr c

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
