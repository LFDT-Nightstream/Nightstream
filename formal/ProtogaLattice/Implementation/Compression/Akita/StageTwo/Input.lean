import ProtogaLattice.Implementation.Compression.Akita.StageTwo.InputDraws
import ProtogaLattice.Implementation.Compression.Akita.RingSwitch.Verifier
import ProtogaLattice.Spec.Compression.Akita.StageTwo.Relation

/-!
# Public root Stage 2 sumcheck input

Akita d50f700 `coefficient_packing_relation.rs` weights each group by the same
scalar-opening row. `opening_semantics.rs` authenticates one opening per root group.
`stages/stage2.rs::replay_stage2` combines these openings, the public relation claim
and the accepted Stage 1 range image. Physical L2 contributes zero on the key30 routes.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoInput

open CompressedArgument AkitaRootVerifier AkitaRootSponge
attribute [local instance] Circuit.fact_nonSquare_v1

def scalarRow (r : Root) := AkitaRelationClaim.start r.profiles.1 r.profiles.2 + 4

def rowFits (r : Root) (t : AkitaRingSwitch.Checkpoint) : Bool :=
  t.tau1.length < 64 && scalarRow r < 2^t.tau1.length

def opening (r : Root) (d : Draw) (t : AkitaRingSwitch.Checkpoint) : E :=
  Compression.Lib.eqAt t.tau1 (scalarRow r) *
    AkitaCoefficientPacking.batch d.weights (fun i => (r.statement.requests i).value)

theorem opening_eq_groups (r : Root) (d : Draw) (t : AkitaRingSwitch.Checkpoint) :
    opening r d t = ∑ i : Fin 3, Compression.Lib.eqAt t.tau1 (scalarRow r) *
      (d.weights i * (r.statement.requests i).value) := by
  simp [opening,AkitaCoefficientPacking.batch,Finset.mul_sum]

theorem registered_scalar_row (row : ℕ × ℕ) (r : Root) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (reg : CompressedProfile.catalog.lookup row = some r.profiles) (parsed : AkitaRingSwitch.read row s = some t) :
    scalarRow r = (if row ∈ [(26,27),(27,28),(29,30)] then 33 else 29) ∧ rowFits r t = true := by
  have rows := AkitaRelationClaim.registered_rows row r.profiles.1 r.profiles.2 reg
  have expected : scalarRow r = (if row ∈ [(26,27),(27,28),(29,30)] then 33 else 29) := by
    rw [scalarRow,rows]; split <;> rfl
  obtain ⟨g,chosen,_,width,_⟩ := AkitaRingSwitch.read_geometry row s t parsed
  have len := (AkitaRingSwitchVerifier.relation_geometry row r.profiles.1 r.profiles.2 g reg chosen).2
  have dims := congrArg (fun x : ℕ × ℕ × Option ℕ × Option ℕ => x.2.1)
    (AkitaRingSwitch.registered_dimensions row g chosen)
  change g.tau1Vars = (if g.relationRows = 34 then 6 else 5) at dims
  refine ⟨expected,?_⟩
  rw [rowFits,width,dims,len,rows,expected]
  split <;> decide

structure Checkpoint where
  binary : WorkDraw
  batch : WorkDraw
  openingClaim : E
  inputClaim : E
  state : Array UInt64

def Checkpoint.remaining (c : Checkpoint) := c.batch.remaining

/-- The result has absorbed the derived public input at lanes zero and one.
The next sumcheck body starts at byte 16 of this block. -/
def read (r : Root) (d : Draw) (t : AkitaRingSwitch.Checkpoint) (scalar : E) (stage : AkitaStageOne.Checkpoint) :
    Option Checkpoint := do
  let a ← draw .compressionBinary stage.state stage.remaining
  let b ← draw .stageTwoBatch a.state a.remaining
  guard (rowFits r t)
  let op := opening r d t
  let claim := AkitaStageTwoRelation.input b.challenge stage.rangeImage scalar op
  return ⟨a,b,op,claim,AkitaStageOne.absorbElement b.state 0 claim⟩

attribute [local irreducible] draw opening AkitaStageTwoRelation.input

theorem read_iff (r : Root) (d : Draw) (t : AkitaRingSwitch.Checkpoint) (scalar : E)
    (stage : AkitaStageOne.Checkpoint) (c : Checkpoint) :
    read r d t scalar stage = some c ↔ draw .compressionBinary stage.state stage.remaining = some c.binary ∧
      draw .stageTwoBatch c.binary.state c.binary.remaining = some c.batch ∧ rowFits r t = true ∧
      opening r d t = c.openingClaim ∧
      AkitaStageTwoRelation.input c.batch.challenge stage.rangeImage scalar c.openingClaim = c.inputClaim ∧
      AkitaStageOne.absorbElement c.batch.state 0 c.inputClaim = c.state := by
  rcases c with ⟨a,b,op,claim,state⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,first,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,second,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,fits,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have valid : rowFits r t = true := by by_contra h; simp [guard,h] at fits
    exact ⟨first,second,valid,rfl,rfl,rfl⟩
  · rintro ⟨first,second,fits,rfl,rfl,rfl⟩
    simp [read,first,second,fits]

theorem mixture (r : Root) (d : Draw) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (stage : AkitaStageOne.Checkpoint) (c : Checkpoint)
    (ok : read r d t (AkitaRingSwitchVerifier.publicClaim r s t) stage = some c) :
    c.inputClaim = c.batch.challenge * stage.rangeImage + AkitaRingSwitchVerifier.publicClaim r s t +
      Compression.Lib.eqAt t.tau1 (scalarRow r) *
        AkitaCoefficientPacking.batch d.weights (fun i => (r.statement.requests i).value) := by
  obtain ⟨_,_,_,op,claim,_⟩ := (read_iff ..).mp ok
  rw [← claim,← op,AkitaStageTwoRelation.input,opening]

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoInput
