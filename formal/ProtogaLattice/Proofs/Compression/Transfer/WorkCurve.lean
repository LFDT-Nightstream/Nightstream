import ProtogaLattice.Proofs.Compression.Akita.Registered.ReplayCost
import ProtogaLattice.Proofs.Compression.Transfer.SharedOpening
import ProtogaLattice.Proofs.History.Checkpoint.Replay.RowBound

/-! # Common loss and per-lane work in a compressed batch -/

namespace ProtogaLattice.Exec.IVC.Lane.BatchHistory

open AkitaCheckpoint InteractiveGame.Checkpoint
set_option maxRecDepth 4096

noncomputable def adaptiveRate (Q : ℕ) : ℝ :=
  Adaptive.lossBound Q (2^128-1) (2^128-1)

theorem adaptive_cap {Q : ℕ} (bounded : Q ≤ 2^100) : adaptiveRate Q < 1/2^23 := by
  apply lt_of_le_of_lt _ Adaptive.scale.2.2
  unfold adaptiveRate Adaptive.lossBound
  gcongr

noncomputable def linearRate (work bits : ℕ) : ℝ := (work:ℝ) / 2^bits

theorem linearRate_mono {u v : ℕ} (h : u ≤ v) (bits : ℕ) :
    linearRate u bits ≤ linearRate v bits := by unfold linearRate; gcongr

theorem work_curve {k Q q : ℕ} {ε m d a s h l F A : ℝ}
    (runs : k ≤ 32) (queries : Q ≤ 2^100) (foldQueries : q ≤ 2^100)
    (fold : ε ≤ adaptiveRate q + 1/2^23)
    (missAndMsis : m + s ≤ 1/2^19 + A)
    (digest : d ≤ 1/2^19) (capacity : a ≤ 1/2^19)
    (hash : h ≤ 1/2^19) (kernel : l ≤ F) (nonneg : 0 ≤ F) :
    sharedLoss k Q ε m d a s h l ≤ 575/2^20 + 32*F + A := by
  have qlim : (Q:ℝ) ≤ 2^100 := by exact_mod_cast queries
  have klim : (k:ℝ) ≤ 32 := by exact_mod_cast runs
  have rate : 63 * ε + h + l ≤ 63 * (1/2^22) + 1/2^19 + F := by
    linarith only [fold,adaptive_cap foldQueries,hash,kernel]
  have total := (mul_le_mul_of_nonneg_left rate (Nat.cast_nonneg k)).trans
    (mul_le_mul_of_nonneg_right klim (by positivity))
  unfold sharedLoss
  linarith only [total,qlim,missAndMsis,digest,capacity]

def Fits (F hf A ha : ℕ) : Prop :=
  2^18 * F ≤ 2^hf ∧ 2^13 * A ≤ 2^ha

instance (F hf A ha : ℕ) : Decidable (Fits F hf A ha) :=
  inferInstanceAs (Decidable (_ ∧ _))

theorem ten_of_fits {F hf A ha : ℕ} (fit : Fits F hf A ha) :
    575/2^20 + 32*linearRate F hf + linearRate A ha ≤ 831/2^20 ∧ (831:ℝ)/2^20 < 1/2^10 := by
  have f : linearRate F hf ≤ 1/2^18 := by
    rw [linearRate,div_le_div_iff₀ (by positivity) (by positivity),one_mul,mul_comm]
    exact_mod_cast fit.1
  have a : linearRate A ha ≤ 1/2^13 := by
    rw [linearRate,div_le_div_iff₀ (by positivity) (by positivity),one_mul,mul_comm]
    exact_mod_cast fit.2
  constructor
  · linarith
  · norm_num

theorem at_small_profile :
    Fits (2^32 + foldWork (2^22) (2^32)) 137 (bindingWork 1879013896224768 (2^22) (2^32)) 118 := by
  decide +kernel

theorem at_forty :
    Fits (2^64 + foldWork (2^40) (2^64)) 137 (bindingWork 1879013896224768 (2^40) (2^64)) 190 := by
  decide +kernel

theorem loose_at_forty (row : ℕ × ℕ) (selected : row ∈ CompressedSchedule.rows) :
    ∃ K, treeAt row = some K ∧ 2^128 < bindingWork K (2^40) (2^40) := by
  obtain ⟨K,eq,lo,mid,_⟩ := schedule_scale row selected (b:=40) (by decide)
  exact ⟨K,eq,lo.trans_le mid⟩

theorem loose_at_hundred (row : ℕ × ℕ) (selected : row ∈ CompressedSchedule.rows) :
    2^207 < foldWork (2^100) (2^100) ∧ foldWork (2^100) (2^100) < 2^208 ∧
      ∃ K, treeAt row = some K ∧ 2^248 < bindingWork K (2^100) (2^100) ∧
        bindingWork K (2^100) (2^100) < 2^251 := by
  obtain ⟨f,g⟩ := fold_scale (b:=100) (by decide)
  obtain ⟨K,eq,lo,mid,hi⟩ := schedule_scale row selected (b:=100) (by decide)
  exact ⟨f,g,K,eq,lo.trans_le mid,hi⟩

end ProtogaLattice.Exec.IVC.Lane.BatchHistory
