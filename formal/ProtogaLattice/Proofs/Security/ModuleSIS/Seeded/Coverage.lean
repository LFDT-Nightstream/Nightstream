import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport
import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.Bound
import ProtogaLattice.Proofs.Security.Evidence.Lane

/-!
# Seed coverage of a fixed family of Module-SIS candidates

ProtogaLattice Definition 3 and DR-011. Each seed is counted with its original
multiplicity even if several seeds derive the same key.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage

open Protocols.IVC Math Relations OutputSupport

abbrev Vector := WitnessVector (2 ^ 19)

def valid (seed : List UInt8) (v : Vector) : Prop :=
  IsMSISSolution (negaNorm Params.v1Modulus 64)
    (Matrix.map (deriveKey Params.v1Modulus 64 17 (2 ^ 19) seed) RqC.toRq) Params.v1.chainMSIS
    (fun j => RqC.toRq (v j))

open Classical in
noncomputable def fraction (s : Finset Vector) : ℚ :=
  ((Finset.univ.filter fun z : Seed => ∃ v ∈ s, valid (List.ofFn z) v).card : ℚ) / Fintype.card Seed

/-- The family may depend on the attacker. It is fixed across all setup draws and private tapes. -/
theorem success_le (wire : Wire) (s : Finset Vector) {bits : ℕ → ℕ} (A : Run bits)
    (covers : ∀ (z : Seed) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool) (a : Application) (v : Vector),
      (wire.solution (List.ofFn z)).decode (A (seedBits (List.ofFn z)) r) = some ⟨a,v⟩ →
      valid (List.ofFn z) v → v ∈ s) :
    evidenceChance 32 A (solutionWins wire) ≤ fraction s := by
  classical
  unfold evidenceChance fraction
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  calc
    _ ≤ ∑ z : Seed, (if ∃ v ∈ s, valid (List.ofFn z) v then (1 : ℚ) else 0) := by
      apply Finset.sum_le_sum
      intro z _
      split
      · apply (div_le_one (by positivity)).mpr
        exact_mod_cast (Finset.card_le_univ _).trans_eq (by simp)
      · rename_i absent
        have no (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool) :
            ¬ solutionWins wire (List.ofFn z) (A (seedBits (List.ofFn z)) r) := by
          rintro ⟨a,v,read,ok⟩
          exact absent ⟨v,covers z r a v read ok,ok⟩
        simp only [Finset.filter_false_of_mem (fun r _ => no r),Finset.card_empty,Nat.cast_zero,zero_div,le_refl]
    _ = _ := by simp only [Finset.sum_boole]

noncomputable def candidates (wire : Wire) (budget : MachineProfile) : Finset Vector :=
  range budget (fun z => wire.solution (List.ofFn z)) (fun _ v => v.2)

set_option maxRecDepth 5000 in
theorem bounded (wire : Wire) (p : MachineProfile) :
    BoundedSuccess (solutionWins wire) p (fraction (candidates wire p)) := by
  intro bits A adm
  apply success_le wire (candidates wire p) A
  intro z r a v ok _
  change v ∈ range p (fun z => wire.solution (List.ofFn z)) (fun _ w => (w.2 : Vector))
  exact in_range (β := Vector) adm (fun z => wire.solution (List.ofFn z)) (fun _ w => w.2) z r (v := ⟨a,v⟩) ok

open scoped UniformKernelBound

open Classical in
noncomputable def eligible (s : Finset Vector) : Finset (UniformKernelBound.Vector (2 ^ 19)) :=
  (s.image fun v j => RqC.toRq (v j)).filter fun x => x ≠ 0 ∧
    (negaNorm Params.v1Modulus 64).vecNorm x ≤ Params.v1.chainMSIS

theorem covered_iff (s : Finset Vector) (seed : List UInt8) :
    (∃ v ∈ s, valid seed v) ↔
      Matrix.map (deriveKey Params.v1Modulus 64 17 (2 ^ 19) seed) RqC.toRq ∈
        UniformKernelBound.familyAnnihilators (eligible s) := by
  classical
  rw [UniformKernelBound.mem_familyAnnihilators]
  constructor
  · rintro ⟨v,member,nz,ker,small⟩
    exact ⟨_,Finset.mem_filter.mpr ⟨Finset.mem_image.mpr ⟨v,member,rfl⟩,nz,small⟩,ker⟩
  · rintro ⟨x,member,ker⟩
    obtain ⟨image,nz,small⟩ := Finset.mem_filter.mp member
    obtain ⟨v,mem,rfl⟩ := Finset.mem_image.mp image
    exact ⟨v,mem,nz,ker,small⟩

/-- Excess probability of this same family event on DR-011 keys over its full-matrix density. -/
noncomputable def excess (s : Finset Vector) : ℝ :=
  max 0 ((fraction s : ℝ) - Compression.Lib.density (UniformKernelBound.familyAnnihilators (eligible s)))

set_option maxRecDepth 5000 in
theorem comparison (s : Finset Vector) :
    (fraction s : ℝ) ≤ (eligible s).card / (Params.v1Modulus : ℝ)^17 + excess s := by
  classical
  have ideal := UniformKernelBound.family_density_le (eligible s) fun _ h => (Finset.mem_filter.mp (show _ ∈ Finset.filter _ _ from h)).2.1
  have gap := le_max_right 0 ((fraction s : ℝ) - Compression.Lib.density (UniformKernelBound.familyAnnihilators (eligible s)))
  change (fraction s : ℝ) ≤ (eligible s).card / (Params.v1Modulus : ℝ)^17 + excess s
  unfold excess
  change Compression.Lib.density _ ≤ (eligible s).card / (Params.v1Modulus : ℝ)^17 at ideal
  linarith

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage
