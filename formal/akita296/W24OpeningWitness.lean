import W24OpeningEngine
import W24Witness

set_option autoImplicit false
set_option maxRecDepth 2300
set_option maxHeartbeats 380000

namespace ProtogaLattice.Akita.Fresh24.W24.Opening

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Lib (mle)
open W24Link (Coord Path)
open ProtogaLattice.Exec

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Wire : Type} {s : SetupVector} {f : Format Wire} {accept : Path E Wire → Prop}
  (x : Engine f s accept) (prover : Prover Wire Coord 568) {budget : ℕ}

abbrev TableOf (Wire : Type) := Address Wire 568 → Option Coord → Slot

/-- Akita (173) with one group and unit weight. The point, value and
commitment belong to the prover's message before the first fold challenge. -/
structure Valid (f : Format Wire) (s : SetupVector) (m : Wire) (w : root.Weak) : Prop where
  decommit : (w.certified 0).Opens 62 ((root.fold 0).sourceBound (root.shape 0))
    (rootKey s 0) (f.commitment m 0) ((root.shape 0).decode (w.certified 0).source)
  evaluation : mle (f.point m 0) (lifted E (Batch.tablesOf (some w) 0)) = f.value m 0

def original (accept : Path E Wire → Prop) (p : Prover Wire Coord 568) (t : TableOf Wire) :=
  (transcript 568 accept).final p t

theorem original_wire (t : TableOf Wire) :
    (original accept prover t).wire 75 = prover.run t 75 :=
  Starstream.finalWire accept (prover.run t) t 75 (by decide)

theorem arity (t : TableOf Wire) (h : f.accepts s (original (f.accepts s) prover t)) :
    (f.point (prover.run t 75) 0).length = 24 := by
  simpa only [original_wire] using f.point_length s h

namespace Engine

def tape (b : ℕ) :
    Tape (Address Wire 568) (Option Coord) Slot b 568 ≃
    Tape (Address Wire 568) (Option Coord) Slot b x.body.protocol.stages :=
  Equiv.cast (congrArg (Tape (Address Wire 568) (Option Coord) Slot b)
    (congrArg Protocol.stages x.suffix.protocol).symm)

def output (coins : Coins Wire Coord 568 budget) : Option (x.Cert ⊕ Break s) :=
  NightstreamFPrime.Spec.Checkpoint.extract (afterPrefix x.body 75) prover budget coins.1 (x.tape budget coins.2)

def runs (coins : Coins Wire Coord 568 budget) : ℕ :=
  extractRuns (afterPrefix x.body 75) prover budget coins.1 (x.tape budget coins.2)

def recover (coins : Coins Wire Coord 568 budget) : Option root.Weak :=
  (x.output prover coins).bind fun z => z.getLeft?.bind x.body.witness

def attempt (coins : Coins Wire Coord 568 budget) : Option (Break s) :=
  (x.output prover coins).bind Sum.getRight?

def Recovered (coins : Coins Wire Coord 568 budget) : Prop :=
  ∃ w, x.recover prover coins = some w ∧ Valid f s (prover.run coins.1 75) w

def Failed (coins : Coins Wire Coord 568 budget) : Prop :=
  accept (original accept prover coins.1) ∧ ¬ x.Recovered prover coins

theorem result (coins : Coins Wire Coord 568 budget) (out : x.Cert ⊕ Break s)
    (got : x.output prover coins = some out) :
    accept (original accept prover coins.1) ∧ Sum.elim
      (fun _ => x.Recovered prover coins) (Held s) out := by
  obtain ⟨passed, certified⟩ := opens_original x.suffix (by decide) prover budget
    coins.1 (x.tape budget coins.2) out got
  rw [x.suffix.protocol] at passed certified
  refine ⟨passed, ?_⟩
  rcases out with y | z
  · change f.opens s _ (x.body.witness y) at certified
    let protocol := transcript 568 accept
    have cut := protocol.cut_input prover coins.1 (level := 75) (deep := 568)
      (by decide) (le_refl 568)
    have same : protocol.input prover coins.1 75 = (original accept prover coins.1).take 75 :=
      (transcript_cut cut).2
    unfold Format.opens OpensAt at certified
    simp only [show (transcript 568 accept).input prover coins.1 75 = _ from same,
      Prefix.wire_take le_rfl, original_wire] at certified
    obtain ⟨⟨w, named, opened⟩, value⟩ := certified
    refine ⟨w, ?_, opened 0, ?_⟩
    · simp only [recover, got, Option.bind_some, Sum.getLeft?, named]
    · rw [named] at value
      exact congrFun value 0
  · exact (congrFun x.binding z).mp certified

end Engine
end
end ProtogaLattice.Akita.Fresh24.W24.Opening

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.arity
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.result
