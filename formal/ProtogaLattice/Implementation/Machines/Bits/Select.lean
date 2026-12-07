import ProtogaLattice.Implementation.Machines.Bits.Filter
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.PendingUpdate

/-!
# Selecting one of two canonical record fields on a physical tape
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalSelect

open Protocols.IVC FoldProjectionMachine PhysicalBitFilter PhysicalTapeUpdate PhysicalChildFanout

inductive Phase | start | flag | separator | prefix | payload | suffix deriving DecidableEq
instance : Fintype Phase := ⟨{.start,.flag,.separator,.prefix,.payload,.suffix}, by intro p; cases p <;> decide⟩

def step : Phase × Bool → Bool → (Phase × Bool) × Option Bool
  | (.start,_), _ => ((.flag,false),none)
  | (.flag,_), b => ((.separator,b),none)
  | (.separator,b), _ => ((.prefix,b),none)
  | (.prefix,b), mark => ((if mark then .payload else .suffix,b),none)
  | (.payload,b), x => ((.prefix,b),if b then some x else none)
  | (.suffix,b), x => ((.suffix,b),if b then none else some x)

theorem suffix (flag : Bool) (xs : List Bool) :
    output step (.suffix,flag) xs = if flag then [] else xs := by
  induction xs with
  | nil => cases flag <;> rfl
  | cons b xs ih => cases flag <;> simp_all [output,step]

theorem fields (flag : Bool) (left right : List Bool) :
    output step (.prefix,flag) (frame left right) = if flag then left else right := by
  induction left with
  | nil => simp [frame,output,step,suffix]
  | cons b xs ih => cases flag <;> simp_all [frame,output,step]

theorem select (flag : Bool) (left right : List Bool) :
    output step (.start,false) (frame [flag] (frame left right)) = if flag then left else right := by
  change output step (.prefix,flag) (frame left right) = _
  exact fields flag left right

theorem machine {α : Type} (enc : Encoding α) :
    Nonempty (AffineMachine (controlSize (PhysicalBitFilter.machine (.start,false) step).tm) 2 2
      (pairEncoding PhysicalPendingUpdate.bit (pairEncoding enc enc)) enc
      (fun p => if p.1 then p.2.1 else p.2.2)) := by
  apply affine
  rintro ⟨flag,left,right⟩
  change output step (.start,false) (frame [flag] (frame (enc.encode left) (enc.encode right))) = _
  rw [select]
  cases flag <;> rfl

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalSelect
