import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.Units

/-!
# A fixed short-vector family covering every DR-011 seed

ProtogaLattice Definition 3 and DR-011. The family contains one existential
short solution per key derived from a 32-byte seed. Its size accounts for the
whole setup space.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage

open OutputSupport Math Relations

set_option maxRecDepth 5000
attribute [local irreducible] deriveKey

theorem exists_for_seed (z : Seed) : ∃ v : Vector, valid (List.ofFn z) v := by
  obtain ⟨v,nz,ker,short⟩ := FixedSetupKernel.exists_unit_kernel
    (Matrix.map (deriveKey Params.v1Modulus 64 17 (2^19) (List.ofFn z)) RqC.toRq)
  refine ⟨fun j => RqC.ofRq (v j),?_⟩
  simp only [valid,RqC.toRq_ofRq]
  exact ⟨nz,ker,short.trans (by decide)⟩

noncomputable def seedFamily (seeds : Finset Seed) : Finset Vector :=
  open Classical in seeds.image (fun z => (exists_for_seed z).choose)

theorem seedFamily_size (seeds : Finset Seed) : (seedFamily seeds).card ≤ seeds.card := Finset.card_image_le

theorem eligible_size (s : Finset Vector) : (eligible s).card ≤ s.card :=
  (Finset.card_filter_le ..).trans Finset.card_image_le

theorem seedFamily_coverage (seeds : Finset Seed) :
    (seeds.card : ℚ) / Fintype.card Seed ≤ fraction (seedFamily seeds) := by
  classical
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  have inside : seeds ⊆ Finset.univ.filter (fun z : Seed => ∃ v ∈ seedFamily seeds, valid (List.ofFn z) v) := by
    intro z h
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _,(exists_for_seed z).choose,Finset.mem_image_of_mem _ h,
      (exists_for_seed z).choose_spec⟩
  exact_mod_cast Finset.card_le_card inside

theorem all_seed_coverage : fraction (seedFamily Finset.univ) = 1 := by
  classical
  have all : Finset.univ.filter (fun z : Seed => ∃ v ∈ seedFamily Finset.univ, valid (List.ofFn z) v) = Finset.univ := by
    exact Finset.filter_true_of_mem fun z h => ⟨_,Finset.mem_image_of_mem _ h,(exists_for_seed z).choose_spec⟩
  simp only [fraction,all,Finset.card_univ]
  exact div_self (by exact_mod_cast Fintype.card_ne_zero)

theorem seedCount : Fintype.card Seed = 2^256 := by
  have bytes : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp, fun y => ⟨UInt8.ofFin y,rfl⟩⟩)
  rw [Fintype.card_fun,Fintype.card_fin,bytes]
  decide

theorem separation (seeds : Finset Seed) :
    (seeds.card : ℝ) / (2:ℝ)^256 - seeds.card / (Params.v1Modulus : ℝ)^1088 ≤ excess (seedFamily seeds) := by
  have covered := seedFamily_coverage seeds
  rw [seedCount] at covered
  have cast := (Rat.cast_le (K := ℝ)).mpr covered
  push_cast at cast
  have ideal := short_comparison (seedFamily seeds)
  have count : ((eligible (seedFamily seeds)).card : ℝ) ≤ seeds.card := by
    exact_mod_cast (eligible_size _).trans (seedFamily_size seeds)
  have bound := div_le_div_of_nonneg_right count (show 0 ≤ (Params.v1Modulus : ℝ)^1088 by positivity)
  linarith only [cast, ideal, bound]

open scoped UniformKernelBound in
/-- A fixed family covers all 32-byte seeds. On a full uniform matrix the same
family's event has probability at most 2²⁵⁶/q¹⁰⁸⁸. The family is existential. -/
theorem full_separation :
    ∃ s : Finset Vector, s.card ≤ 2^256 ∧ fraction s = 1 ∧
      Compression.Lib.density (UniformKernelBound.familyAnnihilators (eligible s)) ≤ (2:ℝ)^256 / (Params.v1Modulus : ℝ)^1088 := by
  let s := seedFamily Finset.univ
  have size : s.card ≤ 2^256 := by simpa only [s,Finset.card_univ,seedCount] using seedFamily_size Finset.univ
  refine ⟨s,size,all_seed_coverage,?_⟩
  apply (UniformKernelUnits.short_family_density_le (eligible s) _ _).trans
  · apply div_le_div_of_nonneg_right _ (by positivity)
    exact_mod_cast (eligible_size s).trans size
  · exact fun _ h => (Finset.mem_filter.mp (show _ ∈ Finset.filter _ _ from h)).2.1
  · exact fun _ h => (Finset.mem_filter.mp (show _ ∈ Finset.filter _ _ from h)).2.2

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage
