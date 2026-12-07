import ProtogaLattice.Implementation.Compression.Akita.Recursive.Norm
import ProtogaLattice.Proofs.Compression.Akita.Integer.Frame

/-!
# Finite certificates for Akita's 48-bit frequency table at dimension 64
Akita d50f700, `sampler/op_norm.rs`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFrequencyTable
open AkitaRecursiveNorm AkitaIntegerFrame Finset

abbrev P : Int := 2^48
def atRoot (roots : Array (Int × Int)) (k j : Nat) := roots[((2*k+1)*j)%128]!
def gramEntry (roots : Array (Int × Int)) (i j : Nat) : Int :=
  ((List.range 32).map fun k =>
    let x := atRoot roots k i
    let y := atRoot roots k j
    x.1*y.1+x.2*y.2).sum
def gramRow (roots : Array (Int × Int)) (i : Nat) :=
  (List.range 64).all fun j => decide (|(gramEntry roots i j) - (if i=j then 32*P^2 else 0)| ≤ P^2/64)
def GramBound : Prop := (List.range 64).all (gramRow (table 64).roots) = true

def mulRe (a b : Int × Int) := a.1*b.1-a.2*b.2
def mulIm (a b : Int × Int) := a.1*b.2+a.2*b.1
def residualCell (roots : Array (Int × Int)) (k i j : Nat) :=
  let a := atRoot roots k i
  let b := atRoot roots k j
  let z := atRoot roots k ((i+j)%64)
  let w := if i+j<64 then P else -P
  decide (|w*z.1-mulRe a b| ≤ 6*P ∧ |w*z.2-mulIm a b| ≤ 6*P)
def CellBound : Prop := ∀ k : Fin 32, (List.range 64).all (fun i =>
    (List.range 64).all fun j => residualCell (table 64).roots k.val i j) = true

abbrev Frequency := Fin 32 × Bool
abbrev Index := Fin 64
def frame (i : Frequency) (j : Index) : ℤ :=
  let p := atRoot (table 64).roots i.1.val j.val
  if i.2 then p.2 else p.1

theorem gram_entry (i j : Index) : gram frame i j = gramEntry (table 64).roots i.val j.val := by
  have nums : List.ofFn (fun i : Fin 32 => i.val) = List.range 32 := by
    apply List.ext_getElem (by simp)
    intro i hi hj
    rw [List.getElem_ofFn,List.getElem_range]
  simp only [gram,frame,Fintype.sum_prod_type,Fintype.sum_bool,Bool.false_eq_true,ite_true,ite_false]
  rw [gramEntry,← nums,List.map_ofFn,List.sum_ofFn]
  exact sum_congr rfl fun k _ => by simp [add_comm]

theorem frame_error (cert : GramBound) (i : Index) : ∑ j : Index, |gram frame i j - (if i=j then 32*P^2 else 0)| ≤ P^2 := by
  have row := List.all_eq_true.mp cert i.val (List.mem_range.mpr i.isLt)
  have entry (j : Index) := of_decide_eq_true (List.all_eq_true.mp row j.val (List.mem_range.mpr j.isLt))
  calc
    _ ≤ ∑ _j : Index, P^2/64 := by
      apply sum_le_sum
      intro j _
      simpa only [gram_entry,Fin.ext_iff] using entry j
    _ = P^2 := by norm_num [P]

theorem frame_residual (cert : CellBound) (k : Fin 32) (i j : Index) :
    residualCell (table 64).roots k.val i.val j.val = true :=
  List.all_eq_true.mp (List.all_eq_true.mp (cert k) i.val (List.mem_range.mpr i.isLt)) j.val (List.mem_range.mpr j.isLt)

end ProtogaLattice.Exec.IVC.Lane.AkitaFrequencyTable
