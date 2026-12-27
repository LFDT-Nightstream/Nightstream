import tests.Whiteout.NativeReplay

/-! # The normalized degree-four round in a masked range check -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

structure RangeHint where
  wire : Fin 4 → E
  slots : Fin 4 → Fin 816
  tau : E
  r : E

variable {n : ℕ}

-- jolt-zk/src/masking/lowering.rs, sumcheck_rows, EqFactored at b30f2fe.
def RangeHint.next (a : ClaimForm) (m : RangeHint) :=
  let term (j : Fin 4) := (masked (m.wire j) (m.slots j)).mul (m.r^(j.val+1)-m.tau)
  (((a.plus (term 0)).plus (term 1)).plus (term 2)).plus (term 3)

def RangeHint.clear (m : RangeHint) (s : Vec n) (j : Fin 4) :=
  m.wire j - value s (slotTerm (m.slots j).val)

def RangeHint.q (m : RangeHint) (s : Vec n) (a x : E) :=
  a + ∑ j : Fin 4, m.clear s j * (x^(j.val+1) - m.tau)

theorem RangeHint.halves (m : RangeHint) (s : Vec n) (a : E) :
    (1-m.tau) * m.q s a 0 + m.tau * m.q s a 1 = a := by
  simp [q,Fin.sum_univ_four]
  ring

theorem RangeHint.decoded (m : RangeHint) (s : Vec n) (a : ClaimForm) :
    (m.next a).decode s = m.q s (a.decode s) m.r := by
  simp only [next,q,Fin.sum_univ_four,ClaimForm.plus_decode,ClaimForm.mul_decode,masked_decode,clear]
  ring

def rangeOutput (ms : List RangeHint) := ms.foldl RangeHint.next ⟨0,[]⟩

def runRange (s : Vec n) (ms : List RangeHint) (a : E) :=
  ms.foldl (fun b m => m.q s b m.r) a

theorem range_advance (s : Vec n) (ms : List RangeHint) (a : ClaimForm) :
    (ms.foldl RangeHint.next a).decode s = runRange s ms (a.decode s) := by
  induction ms generalizing a with
  | nil => rfl
  | cons m ms ih =>
    rw [List.foldl_cons,ih,RangeHint.decoded]
    rfl

theorem range_check {a : Stage} {i : Fin 3} {s : Vec n} {ms : List RangeHint}
    (lower : a.rangeClaim = rangeOutput ms) (holds : a.Holds i s) :
    runRange s ms 0 = a.leaf (value s (a.image i)) := by
  rw [← holds.range_ok,lower,rangeOutput,range_advance]
  simp [ClaimForm.decode]

end
end Whiteout.Native
