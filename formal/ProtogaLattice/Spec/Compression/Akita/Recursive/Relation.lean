import ProtogaLattice.Implementation.Compression.Akita.Recursive.Switch
import ProtogaLattice.Proofs.Compression.Akita.Relation.Density

/-!
# Public Stage 2 terms of the first recursive key30 child

Akita d50f700 `fold/suffix.rs::suffix_commitment_payloads` places the witness commitment
before the setup commitment in the relation. `proof/relation.rs::assemble_compressed_relation_rhs`
zeroes the ordinary and first compression-map rows. The last map contributes three 32-word images.
`stages/stage2.rs::PackingStage2::new` weights the two scalar openings on one further row.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveRelation

open CompressedArgument Compression.Lib Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1

def rows : List ((Nat × Nat) × Nat) :=
  [((26,27),16),((27,28),13),((28,29),11),((29,29),11),((29,30),13),((30,30),15)]

theorem registered_rows : rows.map Prod.fst = CompressedProfile.catalog.map Prod.fst := by decide

def coefficient (p : AkitaRootPayload.Payload) (k : Nat) : E :=
  if h : k < 32 then ⟨p ⟨k,h⟩,0⟩ else 0

def table (first : Nat) (b : AkitaOrdinaryChild.Checkpoint) (j : Nat) : Nat → E :=
  if j = first then coefficient b.groups.witness.commitment
  else if j = first+1 then coefficient b.groups.setup.commitment
  else if j = first+2 then coefficient b.payload
  else fun _ => 0

def relation (first : Nat) (b : AkitaOrdinaryChild.Checkpoint) (alpha : E) (tau : List E) : E :=
  eqAt tau first * value 32 alpha (coefficient b.groups.witness.commitment) +
    eqAt tau (first+1) * value 32 alpha (coefficient b.groups.setup.commitment) +
    eqAt tau (first+2) * value 32 alpha (coefficient b.payload)

/-- The sparse three-image computation equals the padded relation evaluation at alpha and tau1. -/
theorem relation_eq_scalar (first : Nat) (b : AkitaOrdinaryChild.Checkpoint) (alpha : E) (tau : List E)
    (fits : first+2 < 2^tau.length) :
    relation first b alpha tau = AkitaRelationDensity.scalar 32 (table first b) alpha tau := by
  classical
  unfold AkitaRelationDensity.scalar
  rw [mle_eq_cubeSum,cubeSum_eq_sum_range]
  let live : Finset Nat := {first,first+1,first+2}
  have sub : live ⊆ Finset.range (2^tau.length) := by
    intro j hj
    simp only [live,Finset.mem_insert,Finset.mem_singleton] at hj
    exact Finset.mem_range.mpr (by omega)
  rw [← Finset.sum_subset sub]
  · simp [live,relation,table,add_assoc]
  · intro j _ absent
    have miss : j ≠ first ∧ j ≠ first+1 ∧ j ≠ first+2 := by simpa [live] using absent
    simp [table,miss.1,miss.2.1,miss.2.2,value]

def opening (first : Nat) (b : AkitaOrdinaryChild.Checkpoint) (tau : List E) : E :=
  eqAt tau (first+3) * b.target

theorem opening_eq_groups (first : Nat) (b : AkitaOrdinaryChild.Checkpoint) (tau : List E) :
    opening first b tau =
      eqAt tau (first+3) * (b.weights.1*b.groups.setup.claim) +
      eqAt tau (first+3) * (b.weights.2*b.groups.witness.claim) := by
  simp [opening,AkitaOrdinaryChild.Checkpoint.target,AkitaOrdinaryChild.Statement.target,mul_add]

structure Base where
  relation : E
  opening : E

def Base.total (p : Base) := p.relation+p.opening

def prepare (row : Nat × Nat) (b : AkitaOrdinaryChild.Checkpoint) {g : AkitaRecursiveSwitch.Shape}
    (sw : AkitaRecursiveSwitch.Checkpoint g) : Option Base := do
  let first ← rows.lookup row
  guard (first+3 < 2^sw.tau1.point.length)
  return ⟨relation first b sw.alpha sw.tau1.point,opening first b sw.tau1.point⟩

attribute [local irreducible] relation AkitaRelationDensity.scalar opening

theorem prepare_iff (row : Nat × Nat) (b : AkitaOrdinaryChild.Checkpoint) {g : AkitaRecursiveSwitch.Shape}
    (sw : AkitaRecursiveSwitch.Checkpoint g) (p : Base) : prepare row b sw = some p ↔
    ∃ first, rows.lookup row = some first ∧ first+3 < 2^sw.tau1.point.length ∧
      p.relation = AkitaRelationDensity.scalar 32 (table first b) sw.alpha sw.tau1.point ∧
      p.opening = eqAt sw.tau1.point (first+3) * b.target := by
  cases p with | mk r o =>
    dsimp only
    constructor
    · intro ok
      obtain ⟨first,hf,ok⟩ := Option.bind_eq_some_iff.mp ok
      obtain ⟨_,hg,ok⟩ := Option.bind_eq_some_iff.mp ok
      cases ok
      have fit : first+3 < 2^sw.tau1.point.length := by by_contra bad; simp [guard,bad] at hg
      exact ⟨first,hf,fit,relation_eq_scalar _ _ _ _ (by omega),by rw [opening]⟩
    · rintro ⟨first,hf,fit,rfl,rfl⟩
      simp [prepare,hf,fit,opening,relation_eq_scalar first b sw.alpha sw.tau1.point (by omega)]

theorem total_from_handoff (row : Nat × Nat) (s : AkitaSuccessor.Checkpoint) (two : AkitaStageTwoReplay.Checkpoint)
    (three : AkitaStageThree.Checkpoint) (b : AkitaOrdinaryChild.Checkpoint) {g : AkitaRecursiveSwitch.Shape}
    (sw : AkitaRecursiveSwitch.Checkpoint g) (p : Base) (child : AkitaOrdinaryChild.read row s two three = some b)
    (base : prepare row b sw = some p) :
    ∃ first, rows.lookup row = some first ∧
      p.total = eqAt sw.tau1.point first * value 32 sw.alpha (coefficient s.payload) +
        eqAt sw.tau1.point (first+1) * value 32 sw.alpha (coefficient three.selected.commitment) +
        eqAt sw.tau1.point (first+2) * value 32 sw.alpha (coefficient b.payload) +
        eqAt sw.tau1.point (first+3) * (b.weights.1*three.prefixEval + b.weights.2*two.witness) := by
  obtain ⟨first,selected,fit,hrel,hop⟩ := (prepare_iff ..).mp base
  have groups := ((AkitaOrdinaryChild.read_iff ..).mp child).2.1
  rw [← relation_eq_scalar first b sw.alpha sw.tau1.point (by omega)] at hrel
  refine ⟨first,selected,?_⟩
  simp only [Base.total,hrel,hop,relation,AkitaOrdinaryChild.Checkpoint.target,AkitaOrdinaryChild.Statement.target,
    groups,AkitaOrdinaryChild.statement]

theorem registered_fit (row : Nat × Nat) (response : AkitaRecursiveFold.Checkpoint)
    {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g)
    (decoded : AkitaRecursiveSwitch.readAt row 1 response = some ⟨g,sw⟩) :
    ∃ first, rows.lookup row = some first ∧ first+3 < 2^sw.tau1.point.length := by
  obtain ⟨selected,h⟩ := (AkitaRecursiveSwitch.readAt_iff ..).mp decoded
  have arity := (AkitaRecursiveSwitch.transcript row 0 _ _ _ selected h).2.2
  rw [arity]
  unfold AkitaRecursiveSwitch.Shape.forLevel at selected
  obtain ⟨levels,choices,first⟩ := Option.bind_eq_some_iff.mp selected
  unfold AkitaRecursiveSwitch.shapes at choices
  split at choices <;> first | contradiction | (cases choices; cases first; dsimp only; exact ⟨_,rfl,by decide⟩)

abbrev Next := CompressedTranscript.Key → (Nat × Nat) → AkitaOrdinaryChild.Checkpoint →
  AkitaRecursiveFold.Checkpoint → ((g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) →
  Base → Bool

def afterSwitch (next : Next) : AkitaRecursiveSwitch.Next :=
  fun key row batch response sw => (prepare row batch sw.2).any (next key row batch response sw)

def verify (next : Next) : CompressedVerifiedFile.VerifyOpening := AkitaRecursiveSwitch.verify (afterSwitch next)

theorem child_base (next : Next) (key : CompressedTranscript.Key) (row : Nat × Nat) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (v : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch
      (AkitaRecursiveSwitch.afterResponse (afterSwitch next))) key row s t two) key row d s t two = some v) :
    ∃ three batch response sw p, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ prepare row batch sw.2 = some p ∧
      next key row batch response sw p = true := by
  obtain ⟨three,batch,response,sw,threeOk,batchOk,fold,ringSwitch,cont⟩ :=
    AkitaRecursiveSwitch.child_switch (afterSwitch next) key row d s t two v resolved
  change (prepare row batch sw.2).any (next key row batch response sw) = true at cont
  cases hp : prepare row batch sw.2 with
  | none => simp [hp] at cont
  | some p => exact ⟨three,batch,response,sw,p,threeOk,batchOk,fold,ringSwitch,hp,by simpa [hp] using cont⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveRelation
