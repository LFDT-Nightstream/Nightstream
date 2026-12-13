import W24CreateEvaluate
import W24CreatePrivateCells
import W24CreatePublicValue

set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 350000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open Exec
open Exec.IVC.DirectFresh Exec.IVC.DirectFresh.ThreeRunCreate
open Compression.Lib
open Exec.Memory (F fieldModulus)
open DirectBytes (Draws)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "E" => Fq2 fieldModulus 2

structure MatrixRow where
  terms : List (E × List (Fin 4))
  mask : E
  columns : Fin 4 → Fin 9 → E
  weights : Fin 5 → E

variable {l : Ledger}

def evaluateRows (rows : Fin 3 → MatrixRow) (e : Entry l) : Evaluations where
  terms c := (rows c).terms
  mask c := (rows c).mask
  constant c j := publicContribution ((rows c).columns j) ((runWords l e c).drop 7)
  weights c := (rows c).weights

noncomputable section

def laneMask (st : Compact.Statement) (d : Draws) (c : Fin 3) : E :=
  let ρ := List.ofFn (d.fresh (small512.group c))
  ∑ i ∈ Finset.range (2 ^ ρ.length), if st.rows.profile.isLane c i then eqAt ρ i else 0

theorem laneMask_eq (st : Compact.Statement) (d : Draws) (c : Fin 3) :
    laneMask st d c = freshKnown st.rows d c none := by
  let r := st.rows
  let g := small512.group c
  have slot (i : ℕ) : (r.batches g).known (small512.localIndex c, none) i =
      if r.profile.isLane c i then (1 : E) else 0 := by
    change (if r.profile.isLane (small512.run (small512.group c) (small512.localIndex c)) i
      then (1 : E) else 0) = _
    rw [show small512.run (small512.group c) (small512.localIndex c) = c from small512.covers c]
  simp only [laneMask, freshKnown, mle_eq_cubeSum, cubeSum_eq_sum_range]
  apply Finset.sum_congr rfl
  intro i _
  rw [slot]
  split <;> simp

def matrixRows (st : Compact.Statement) (d : Draws) (c : Fin 3) : MatrixRow :=
  ⟨freshTerms st.rows c, laneMask st d c, publicColumns st d c, sparseScalarValues (privateCells st) d c⟩

theorem state_eq (r : Registration l) (e : Entry l) (c : Fin 3) :
    (runWords l e c).drop 7 = List.ofFn ((r.statement e).rows.header c).state := by
  rw [runWords_eq r e c]
  rw [List.drop_left' (by simp)]
  rfl

theorem evaluateRows_eq (r : Registration l) (e : Entry l) (d : Draws) :
    evaluateRows (matrixRows (r.statement e) d) e = Evaluations.ofStatement (r.statement e) d := by
  let st := r.statement e
  have mask : laneMask st d = (fun c => freshKnown st.rows d c none) := funext (laneMask_eq st d)
  have known : (fun c j => publicContribution (publicColumns st d c j) ((runWords l e c).drop 7)) =
      (fun c j => freshKnown st.rows d c (some j.succ)) := by
    funext c j
    rw [state_eq r e c, freshKnown_public]
  have weights := sparseScalarValues_eq d (representsPrivate st)
  change Evaluations.mk (freshTerms st.rows) (laneMask st d)
      (fun c j => publicContribution (publicColumns st d c j) ((runWords l e c).drop 7))
      (sparseScalarValues (privateCells st) d) = _
  rw [mask, known, weights]
  rfl

theorem verify_matrices_iff (r : Registration l) (raw : ByteArray) :
    verifyWith r.schedule l (fun e d => evaluateRows (matrixRows (r.statement e) d) e) raw = true ↔
      Accepts r raw := by
  simp only [evaluateRows_eq, verifyWith_iff]

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.laneMask_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.state_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.evaluateRows_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.verify_matrices_iff
