import ProtogaLattice.Implementation.IVC.Verifier.Key.Columns.TermHeader

/-!
# Streaming every coefficient on one sparse column into the field adder
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyColumnTerms

open Turing Protocols.IVC BytePolynomial BytePipeline ByteTime CompilerModel CompilerCCS KeyTermHeader
open CellReader (digits)

def chosen (c : ℕ) (p : Pair) : F := if p.1=c then p.2 else 0

def reader (c : ℕ) := thenRun (KeyCoefficient.program c) (FieldCodec.program true)

def machine (c : ℕ) := PrefixMap.program (reader c) 64

theorem one (c : ℕ) (p : Pair) (tail : List UInt8) : Nonempty (TM2OutputsInTime (reader c).tm
    (record p ++ tail) (some (FieldMachine.packed (chosen c p) ++ tail)) ((record p).length+198)) := by
  obtain ⟨i,x⟩ := p
  have m := KeyCoefficient.select_time c i x.val tail
  have eq : (if i=c then x.val else 0) = (chosen c (i,x)).val := by by_cases e : i=c <;> simp [chosen,e]
  rw [eq] at m
  have h := thenRun_time (KeyCoefficient.program c) (FieldCodec.program true) _ _ _ _ _ m (FieldCodec.pack_time (chosen c (i,x)) tail)
  rw [← List.append_assoc] at h
  have len : (digits i).length+(digits x.val).length+3+195+2 = (record (i,x)).length+198 := by
    simp only [record,List.length_append,MatrixReader.word_length]; omega
  rw [len] at h; exact h

theorem record_bounds (xs : List Pair) : xs.length ≤ (xs.flatMap record).length ∧
    ∀ p ∈ xs, (record p).length ≤ (xs.flatMap record).length := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have pos : 0<(record x).length := by simp [record,MatrixReader.word_length]
    simp only [List.length_cons,List.flatMap_cons,List.length_append,List.mem_cons,forall_eq_or_imp]
    exact ⟨by omega,by omega,fun p h => (ih.2 p h).trans (Nat.le_add_left _ _)⟩

theorem stream (c : ℕ) : Computes (fun xs : List Pair => xs.flatMap record)
    (fun xs => xs.flatMap fun p => FieldMachine.packed (chosen c p)) := by
  refine ⟨⟨machine c⟩,Polynomial.X^2+264*Polynomial.X+2,fun xs => ?_⟩
  let n := (xs.flatMap record).length
  let Item := {p // p∈xs}
  let src (p : Item) := record p.val
  let dst (p : Item) := FieldMachine.packed (chosen c p.val)
  have h := PrefixMap.time (reader c) 64 (n+198) src dst
    (fun _ => by simp [src,record,MatrixReader.word]) (fun _ => List.length_ofFn) (fun p tail => by
      obtain ⟨r⟩ := one c p.val tail
      exact ⟨{r with steps_le_m:=r.steps_le_m.trans (Nat.add_le_add_right ((record_bounds xs).2 _ p.property) _)}⟩) xs.attach
  have get {β : Type} (f : Pair → List β) : xs.attach.flatMap (fun p => f p.val) = xs.flatMap f := by
    simp only [List.flatMap_def,List.attach_map_val]
  let P (input output : List UInt8) := Nonempty (TM2OutputsInTime (machine c).tm input (some output)
    (xs.attach.length*(n+198+2)+(xs.attach.flatMap dst).length+2))
  have result := Eq.mp (congrArg₂ P (get record) (get (fun p => FieldMachine.packed (chosen c p)))) h
  obtain ⟨r⟩ := result
  refine ⟨{r with steps_le_m:=r.steps_le_m.trans ?_}⟩
  have count := (record_bounds xs).1
  have bytes : (xs.attach.flatMap dst).length = xs.attach.length*64 := SeededKeyMatrix.uniform_length _ _ _ fun _ => List.length_ofFn
  simp only [bytes,List.length_attach,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_X,Polynomial.eval_ofNat,
    Polynomial.eval_pow]
  change xs.length*(n+198+2)+xs.length*64+2 ≤ n^2+264*n+2
  calc
    _ ≤ n*(n+198+2)+n*64+2 := by gcongr
    _ = _ := by ring

end ProtogaLattice.Exec.IVC.LaneCost.KeyColumnTerms
