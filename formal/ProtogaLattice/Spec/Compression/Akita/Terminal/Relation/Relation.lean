import ProtogaLattice.Implementation.Compression.Akita.Terminal.Physical.Range
import ProtogaLattice.Proofs.Compression.Akita.Relation.Density

/-! # Raw level-six relation and evaluation-trace rows

Akita d50f700, `fold/relation_instance.rs::assemble_relation_instance`,
`proof/relation.rs::assemble_relation_rhs`, and `stages/opening_semantics.rs`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalRawRelation

open CompressedArgument CompressedPrefix Compression.Lib Compression.Algebra Finset
attribute [local instance] Circuit.fact_nonSquare_v1

structure Prefix where
  commitment : Fin 192 → Field
  opening : Fin 128 → Field
  traceTarget : E

def base (f : Field) : E := ⟨f,0⟩

def Prefix.row (p : Prefix) (j k : ℕ) : E :=
  if k ≥ 64 ∨ j < 9 then 0
  else if j < 12 then if h : (j-9)*64+k < 192 then base (p.commitment ⟨(j-9)*64+k,h⟩) else 0
  else if j < 14 then if h : (j-12)*64+k < 128 then base (p.opening ⟨(j-12)*64+k,h⟩) else 0
  else 0

def Prefix.table (p : Prefix) (j k : ℕ) : E :=
  if j = 14 ∧ k = 0 then p.traceTarget else p.row j k

def Prefix.relation (p : Prefix) (alpha : E) (tau : List E) :=
  AkitaRelationDensity.scalar 64 p.row alpha tau

def Prefix.openingClaim (p : Prefix) (tau : List E) := eqAt tau 14 * p.traceTarget

theorem differing {p q : Prefix} (ne : p ≠ q) :
    ∃ j < 2^4, ∃ k < 64, p.table j k ≠ q.table j k := by
  by_contra! same
  apply ne
  have eqC (i : Fin 192) : p.commitment i = q.commitment i := by
    have h := same (9+i.val/64) (by omega) (i.val%64) (by omega)
    have lo : ¬9+i.val/64 < 9 := by omega
    have hi : 9+i.val/64 < 12 := by omega
    have idx : i.val/64*64+i.val%64=i.val := by omega
    simpa [Prefix.table,Prefix.row,show ¬i.val%64 ≥ 64 by omega,lo,hi,show 9+i.val/64 ≠ 14 by omega,idx,i.isLt,base] using congrArg Fq2.re h
  have eqO (i : Fin 128) : p.opening i = q.opening i := by
    have h := same (12+i.val/64) (by omega) (i.val%64) (by omega)
    have lo : ¬12+i.val/64 < 9 := by omega
    have mid : ¬12+i.val/64 < 12 := by omega
    have hi : 12+i.val/64 < 14 := by omega
    have idx : i.val/64*64+i.val%64=i.val := by omega
    simpa [Prefix.table,Prefix.row,show ¬i.val%64 ≥ 64 by omega,lo,mid,hi,show 12+i.val/64 ≠ 14 by omega,idx,i.isLt,base] using congrArg Fq2.re h
  have eqT : p.traceTarget = q.traceTarget := by simpa [Prefix.table] using same 14 (by decide) 0 (by decide)
  cases p; cases q
  congr <;> first | exact funext eqC | exact funext eqO

theorem total (p : Prefix) (alpha : E) (tau : List E) (len : tau.length = 4) :
    AkitaRelationDensity.scalar 64 p.table alpha tau = p.relation alpha tau + p.openingClaim tau := by
  classical
  unfold Prefix.relation Prefix.openingClaim AkitaRelationDensity.scalar
  rw [mle_eq_cubeSum,mle_eq_cubeSum,cubeSum_eq_sum_range,cubeSum_eq_sum_range,len]
  have changeRow (j : ℕ) : value 64 alpha (p.table j) = value 64 alpha (p.row j) +
      (if j=14 then p.traceTarget else 0) := by
    by_cases atRow : j=14
    · subst j
      simp [value,Prefix.table,Prefix.row,ite_self]
    · simp [value,Prefix.table,atRow]
  simp_rw [changeRow,mul_add]
  simp [sum_add_distrib,mul_ite]

/-- Collision probability for two distinct prefixes fixed before the uniform alpha and tau1 draws. -/
theorem uniform_loss (p q : Prefix) (ne : p ≠ q) :
    density (univ.filter fun pair : E × (Fin 4 → E) =>
      p.relation pair.1 (List.ofFn pair.2) + p.openingClaim (List.ofFn pair.2) =
      q.relation pair.1 (List.ofFn pair.2) + q.openingClaim (List.ofFn pair.2)) ≤
      67 / (Params.v1Modulus : ℝ)^2 := by
  have h := AkitaRelationDensity.collision 64 4 p.table q.table (differing ne)
  norm_num [total,E,Fq2.card] at h ⊢
  exact h

abbrev priorShape : AkitaRecursiveSwitch.Shape := ⟨.outer192,7,17,4⟩

structure Prepared where
  commitment : Fin 192 → Field
  opening : Fin 128 → Field
  reduction : AkitaRecursiveExtension.Prefix
  cursor : AkitaOrdinaryChild.Cursor
  remaining : Bytes

def Prepared.fields (p : Prepared) : Prefix := ⟨p.commitment,p.opening,p.reduction.output⟩

def prepareAt (arity : Nat) (cm : Fin 192 → Field) (point : List E) (w : E) (initial : Array UInt64) (raw : Bytes) :
    Option Prepared := do
  let reduction ← AkitaRecursiveExtension.readAt arity 5 point w initial raw
  let (payload,tail) ← readFixed (word.vector 128) reduction.remaining
  let cursor := (List.ofFn payload).foldl (fun c f => AkitaOrdinaryChild.Cursor.word c f.val.toUInt64) reduction.cursor
  return ⟨cm,payload,reduction,cursor,tail⟩

abbrev prepare := prepareAt 16

/-- Start with the level-five signed-fold checkpoint and its cubic result on a path without
intervening inherited setup draws. The caller supplies the cubic output evaluator for level six
and the remaining grinding context. -/
def verifyUsing (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (expected : Prepared → AkitaRecursiveFold.Checkpoint → AkitaTerminalWitness.Checkpoint →
      AkitaTerminalPhysicalRange.RangeOutput → List E → E → Option E)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ) := do
  guard (AkitaRecursiveSwitch.Shape.forLevel row 5 = some priorShape)
  let prior ← AkitaRecursiveSwitch.read priorShape signed
  let p ← prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining
  let r ← AkitaRecursiveFold.readAt row 6 p.cursor p.remaining
  guard (AkitaRecursiveSwitch.Shape.forLevel row 6 = some AkitaTerminalWitness.lastSwitch)
  let sw ← AkitaRecursiveSwitch.read AkitaTerminalWitness.lastSwitch r
  AkitaTerminalPhysicalRange.verify row sw (p.fields.relation sw.alpha sw.tau1.point)
    (p.fields.openingClaim sw.tau1.point) (expected p r sw) invalid plan offset budget

theorem verifiedUsing (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (expected : Prepared → AkitaRecursiveFold.Checkpoint → AkitaTerminalWitness.Checkpoint →
      AkitaTerminalPhysicalRange.RangeOutput → List E → E → Option E)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ) (result : AkitaTerminalCheck.Response)
    (accepted : verifyUsing row signed previous expected invalid plan offset budget = some result) :
    ∃ prior p r sw, AkitaRecursiveSwitch.readAt row 5 signed = some ⟨priorShape,prior⟩ ∧
      prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some r ∧
      AkitaRecursiveSwitch.readAt row 6 r = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      AkitaTerminalPhysicalRange.verify row sw (p.fields.relation sw.alpha sw.tau1.point)
        (p.fields.openingClaim sw.tau1.point) (expected p r sw) invalid plan offset budget = some result := by
  obtain ⟨_,first,h⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨prior,hp,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨p,prep,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨r,folded,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,last,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨sw,hs,done⟩ := Option.bind_eq_some_iff.mp h
  have a : AkitaRecursiveSwitch.Shape.forLevel row 5 = some priorShape := by by_contra no; simp [guard,no] at first
  have b : AkitaRecursiveSwitch.Shape.forLevel row 6 = some AkitaTerminalWitness.lastSwitch := by by_contra no; simp [guard,no] at last
  exact ⟨prior,p,r,sw,(AkitaRecursiveSwitch.readAt_iff ..).mpr ⟨a,hp⟩,prep,folded,
    (AkitaRecursiveSwitch.readAt_iff ..).mpr ⟨b,hs⟩,done⟩

def verify (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (expected : AkitaTerminalPhysicalRange.RangeOutput → List E → E → Option E)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ) :=
  verifyUsing row signed previous (fun _ _ _ => expected) invalid plan offset budget

theorem verified (row : ℕ × ℕ) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (expected : AkitaTerminalPhysicalRange.RangeOutput → List E → E → Option E)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : ℕ) (result : AkitaTerminalCheck.Response)
    (accepted : verify row signed previous expected invalid plan offset budget = some result) :
    ∃ prior p r sw, AkitaRecursiveSwitch.readAt row 5 signed = some ⟨priorShape,prior⟩ ∧
      prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some r ∧
      AkitaRecursiveSwitch.readAt row 6 r = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      AkitaTerminalPhysicalRange.verify row sw (p.fields.relation sw.alpha sw.tau1.point)
        (p.fields.openingClaim sw.tau1.point) expected invalid plan offset budget = some result :=
  verifiedUsing row signed previous (fun _ _ _ => expected) invalid plan offset budget result accepted

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalRawRelation
