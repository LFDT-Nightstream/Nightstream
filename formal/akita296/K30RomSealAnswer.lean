import K30RomSealLocal

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Protocols.IVC Math Relations
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

open Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision

variable (a : Application) (seed : List UInt8) (f : Gate.Claim a seed) (v : Unmix.Vector)
local notation "inp" => Raw.input a seed f
local notation "pair" => answer a seed v inp

theorem pull (later : f.folds ≠ 0) (good : Raw.Good a seed (inp).pre pair) :
    Raw.openings pair = Unmix.pair a seed f v := by
  have unit := Raw.unit a seed _ _ good
  have pos : (inp).pre.folds ≠ 0 := later
  have eq : (pair).1.z - (pair).2.z = ((pair).1.c - (pair).2.c) • v := by
    rw [answer, ite_eq_right pos, Raw.fromFresh]
    have z : (Raw.actual a seed inp).z = (inp).z := rfl
    split
    · rename_i zero
      simp [z, zero]
    · simp [z]
  have second : (Raw.openings pair).2 = v := by
    change Ring.inverse ((pair).1.c - (pair).2.c) • ((pair).1.z - (pair).2.z) = v
    rw [eq, smul_smul, Ring.inverse_mul_cancel _ unit, one_smul]
  refine Prod.ext ?_ second
  change (pair).1.z - (pair).1.c • (Raw.openings pair).2 = _
  rw [second, answer, ite_eq_right pos]
  rfl

theorem reply (later : f.folds ≠ 0) (good : Raw.Good a seed (inp).pre pair) :
    Raw.solve a seed (fun i => some (answer a seed v i)) f =
      some (asOpening (Unmix.pair a seed f v)) := by
  have base : (pair).1 = Raw.actual a seed inp := by
    rw [answer, ite_eq_right (show (inp).pre.folds ≠ 0 from later)]
    rfl
  have zero : Raw.delta pair (Raw.actual a seed inp) = 0 := by
    rw [← base, Raw.delta, sub_self, zero_smul, add_zero, ← add_smul]
    simp
  simp only [Raw.solve, ite_eq_left good, ite_eq_left zero, pull a seed f v later good]

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.pull
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.reply
