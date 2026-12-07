import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Family
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput

/-!
# Single-candidate success on v1 DR-011 keys

ProtogaLattice Definition 3 and DR-018 A3. The application header and candidate
vector are fixed before the setup draw. Each of the 32-byte seeds counts once.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelConstant

open Protocols.IVC OutputSupport
open SeededKernelCoverage (Vector valid fraction)

attribute [local irreducible] deriveKey

variable (base : Wire) (app : Encoding Application) (a : Application)

def output (v : Vector) : List Bool :=
  FramedMSIS.encode (seed := []) app ⟨a,v⟩

def width : ℕ := 2 * (app.encode a).length + 2147483649

theorem length_output (v : Vector) : (output app a v).length = width app a := by
  rw [output,FramedMSIS.encode,FramedMSIS.encodeAt,FramedMSIS.frame_length,seedBits_length,RqC.length_encodeVec,width]
  change 2*(app.encode a).length + 1 + _ = _
  omega

set_option maxRecDepth 5000 in
theorem framed_candidate (p : MachineProfile) (fits : width app a ≤ cap p) (v : Vector) :
    v ∈ SeededKernelCoverage.candidates (FramedMSIS.wire base app) p := by
  let enc := (FramedMSIS.wire base app).solution
  exact encoded_in_range p (fun z => enc (List.ofFn z)) (fun _ w => (w.2 : Vector))
    (fun _ => 0) ⟨a,v⟩ ((length_output app a v).le.trans fits)

set_option maxRecDepth 5000 in
theorem framed_candidate_coverage (p : MachineProfile) (fits : width app a ≤ cap p) :
    fraction (SeededKernelCoverage.candidates (FramedMSIS.wire base app) p) = 1 := by
  classical
  let family := SeededKernelCoverage.candidates (FramedMSIS.wire base app) p
  have all : Finset.univ.filter (fun z : Seed => ∃ v ∈ family, valid (List.ofFn z) v) = Finset.univ := by
    apply Finset.filter_true_of_mem
    intro z _
    obtain ⟨v,h⟩ := SeededKernelCoverage.exists_for_seed z
    exact ⟨v,framed_candidate base app a p fits v,h⟩
  change ((Finset.univ.filter _).card : ℚ) / Fintype.card Seed = 1
  rw [all,Finset.card_univ,div_self (by exact_mod_cast Fintype.card_ne_zero)]

theorem wins_iff (seed : List UInt8) (v : Vector) :
    solutionWins (FramedMSIS.wire base app) seed (output app a v) ↔ valid seed v := by
  have read : ((FramedMSIS.wire base app).solution seed).decode (output app a v) = some ⟨a,v⟩ :=
    (FramedMSIS.canonical seed app _ ⟨a,v⟩).mpr rfl
  constructor
  · rintro ⟨b,w,ok,solution⟩
    cases Option.some.inj (read.symm.trans ok)
    exact solution
  · intro solution
    exact ⟨a,v,read,solution⟩

open Classical in
theorem fraction_eq (v : Vector) :
    evidenceChance (bits := fun _ => 0) 32 (fun _ _ => output app a v) (solutionWins (FramedMSIS.wire base app)) =
      fraction {v} := by
  have row (z : Seed) :
      ((Finset.univ.filter fun _ : Fin 0 → Bool => solutionWins (FramedMSIS.wire base app) (List.ofFn z) (output app a v)).card : ℚ) =
        if valid (List.ofFn z) v then 1 else 0 := by
    simp only [wins_iff,Finset.filter_const]
    split <;> simp only [Finset.card_univ,Fintype.card_unique,Finset.card_empty,Nat.cast_zero,Nat.cast_one]
  simp only [evidenceChance,pow_zero,div_one,row,Finset.sum_boole,fraction,Finset.mem_singleton,exists_eq_left]

theorem admitted (v : Vector) : (ConstantOutput.profile (width app a)).Admits (fun _ => 0)
    (fun _ _ => output app a v) := by
  rw [← length_output app a v]
  exact ConstantOutput.admitted _

set_option maxRecDepth 5000 in
theorem covers_seed (z : Seed) (v : Vector) (ok : valid (List.ofFn z) v) :
    1 / (2 : ℚ)^256 ≤ fraction {v} := by
  classical
  unfold fraction
  rw [SeededKernelCoverage.seedCount,Nat.cast_pow,Nat.cast_ofNat]
  apply div_le_div_of_nonneg_right _ (by positivity)
  have member : z ∈ Finset.univ.filter (fun z : Seed => ∃ w ∈ ({v} : Finset Vector), valid (List.ofFn z) w) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _,v,Finset.mem_singleton_self _,ok⟩
  exact_mod_cast Finset.card_pos.mpr ⟨z,member⟩

/-- A single finite control can store the framed bytes of a solution for one preselected
seed. Any A3 bound at that control budget covers at least that seed's probability. -/
theorem limit (δ : ℚ) (hard : BoundedSuccess (solutionWins (FramedMSIS.wire base app))
    (ConstantOutput.profile (width app a)) δ) : 1 / (2 : ℚ)^256 ≤ δ := by
  classical
  let z : Seed := fun _ => 0
  obtain ⟨v,ok⟩ := SeededKernelCoverage.exists_for_seed z
  exact (covers_seed z v ok).trans ((fraction_eq base app a v).ge.trans (hard _ _ (admitted app a v)))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelConstant
