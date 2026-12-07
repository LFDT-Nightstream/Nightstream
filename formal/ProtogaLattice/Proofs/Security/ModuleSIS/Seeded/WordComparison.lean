import ProtogaLattice.Spec.Security.Oracle.Keys.IdealKeyDistribution
import ProtogaLattice.Spec.Security.Oracle.Keys.IdealKeyOracle
import ProtogaLattice.Proofs.Security.ModuleSIS.Seeded.Family

/-!
# Short Module-SIS families under the deployed and ideal DR-011 word laws

DR-011's rejection sampler couples ideal word matrices to uniform ring matrices.
The remaining discrepancy compares the same family event on seeded SHAKE128
words and on ideal words before the rejection sampler.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage

open IdealDR011 FixedSetupKernel Compression.Lib Math OutputSupport
open scoped UniformKernelBound

set_option maxRecDepth 6000
attribute [local irreducible] Params.v1Modulus shakeWords

noncomputable def coefficientsToRing : Coefficients ≃ R :=
  let e : Coeff ≃ ZMod Q := ⟨toZ, ofZ, ofZ_toZ, toZ_ofZ⟩
  (Equiv.piCongrRight fun _ => e).trans
    (Nega.cf (ZMod Q) 64).toEquiv.symm

noncomputable def ringMatrix : KeyCoefficients ≃ UniformKernelBound.Key (2^19) :=
  (Equiv.piCongrRight fun _ : Entry => coefficientsToRing).trans
    (Equiv.curry (Fin 17) (Fin (2^19)) R)

theorem deployed_ringMatrix (seed : Seed) :
    ringMatrix (sample (shakeWords ∘ oracleInput seed)) =
      Matrix.map (deriveKey Q 64 17 (2^19) (List.ofFn seed)) RqC.toRq := by
  funext i j
  apply (Nega.cf (ZMod Q) 64).injective
  have unpack (c : Coefficients) :
      Nega.cf (ZMod Q) 64 (coefficientsToRing c) = fun t => toZ (c t) := by
    let e := (Nega.cf (ZMod Q) 64).toEquiv
    change e (e.symm (fun t => toZ (c t))) = _
    exact e.apply_symm_apply _
  change Nega.cf (ZMod Q) 64 (coefficientsToRing (sample (shakeWords ∘ oracleInput seed) (i,j))) =
    Nega.cf (ZMod Q) 64 (RqC.toRq (deriveKey Q 64 17 (2^19) (List.ofFn seed) i j))
  rw [unpack, RqC.cf_toRq]
  funext t
  exact congrArg toZ (shake_sample_key seed (i,j) t)

def wordEvent (s : Finset Vector) (m : IdealDR011.Matrix) : Prop :=
  ringMatrix (sample m) ∈ UniformKernelBound.familyAnnihilators (eligible s)

theorem deployed_word_event (s : Finset Vector) (seed : Seed) :
    wordEvent s (shakeWords ∘ oracleInput seed) ↔ ∃ v ∈ s, valid (List.ofFn seed) v := by
  unfold wordEvent
  rw [deployed_ringMatrix]
  exact (covered_iff s (List.ofFn seed)).symm

theorem deployed_word_mass (s : Finset Vector) :
    eventMass (fun z : Seed => wordEvent s (shakeWords ∘ oracleInput z)) = fraction s := by
  classical
  unfold eventMass uniformMass fraction
  congr 1
  exact congrArg (fun outcomes : Finset Seed => (outcomes.card : ℚ))
    (Finset.filter_congr fun z _ => deployed_word_event s z)

theorem eventMass_mem_real {α : Type} [Fintype α] (s : Finset α) :
    (eventMass (fun x => x ∈ s) : ℝ) = density s := by
  classical
  unfold eventMass uniformMass density
  rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast]
  have h : (@Finset.filter α (fun x => x ∈ s) (fun a => Classical.propDecidable (a ∈ s)) Finset.univ) = s := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  exact congrArg (fun t : Finset α => (t.card : ℝ) / Fintype.card α) h

theorem coefficient_mass (s : Finset Vector) :
    ((eventMass fun c : KeyCoefficients => ringMatrix c ∈ UniformKernelBound.familyAnnihilators (eligible s) : ℚ) : ℝ) =
      density (UniformKernelBound.familyAnnihilators (eligible s)) := by
  classical
  rw [eventMass_congr ringMatrix (fun m => m ∈ UniformKernelBound.familyAnnihilators (eligible s))]
  exact eventMass_mem_real _

/-- A bound on the excess probability of this family event on the deployed word law
over its probability on independent uniform 64-bit words. -/
def WordDiscrepancy (s : Finset Vector) (δ : ℚ) : Prop :=
  eventMass (fun z : Seed => wordEvent s (shakeWords ∘ oracleInput z)) ≤
    eventMass (wordEvent s) + δ

attribute [local irreducible] matrixShort

noncomputable def uniformFamilyBound (s : Finset Vector) : ℝ :=
  (eligible s).card / (Q : ℝ)^1088

theorem short_word_comparison (s : Finset Vector) (δ : ℚ) (discrepancy : WordDiscrepancy s δ) :
    (fraction s : ℝ) ≤ uniformFamilyBound s +
      (uniformMass matrixShort : ℝ) + (δ : ℝ) := by
  have deployed := discrepancy
  unfold WordDiscrepancy at deployed
  rw [deployed_word_mass] at deployed
  have sampler := (sampler_event_bound
    (fun c : KeyCoefficients => ringMatrix c ∈ UniformKernelBound.familyAnnihilators (eligible s))).1
  change eventMass (wordEvent s) ≤ _ at sampler
  have ideal := UniformKernelUnits.short_family_density_le (eligible s)
    (fun _ h => (Finset.mem_filter.mp (show _ ∈ Finset.filter _ _ from h)).2.1)
    (fun _ h => (Finset.mem_filter.mp (show _ ∈ Finset.filter _ _ from h)).2.2)
  have sum : fraction s ≤ _ := deployed.trans (add_le_add_left sampler δ)
  have real : (fraction s : ℝ) ≤
      (eventMass (fun c : KeyCoefficients => ringMatrix c ∈ UniformKernelBound.familyAnnihilators (eligible s)) : ℝ) +
        (uniformMass matrixShort : ℝ) + (δ : ℝ) := by exact_mod_cast sum
  rw [coefficient_mass] at real
  exact real.trans (add_le_add_left (add_le_add_left ideal _) _)

attribute [local irreducible] fraction eligible WordDiscrepancy seedFamily candidates uniformFamilyBound

def paddingCap : ℚ := 1 / (2^1132 : ℚ)

theorem padding_lt_cap : uniformMass matrixShort < paddingCap :=
  matrixShort_lt_two_neg1132

attribute [local irreducible] paddingCap

theorem short_word_comparison_explicit (s : Finset Vector) (δ : ℚ) (discrepancy : WordDiscrepancy s δ) :
    (fraction s : ℝ) < uniformFamilyBound s + (paddingCap : ℝ) + (δ : ℝ) := by
  have short := (Rat.cast_lt (K := ℝ)).mpr padding_lt_cap
  calc
    _ ≤ _ := short_word_comparison s δ discrepancy
    _ < _ := add_lt_add_left (add_lt_add_right short _) _

/-- A discrepancy bound for the candidate family at a machine profile gives an A3
bound at any rational target that covers both finite-distribution error terms and
the uniform-matrix family term. -/
theorem bounded_of_word_discrepancy (wire : Wire) (p : Protocols.IVC.MachineProfile)
    (δ target : ℚ) (discrepancy : WordDiscrepancy (candidates wire p) δ)
    (fits : uniformFamilyBound (candidates wire p) +
      (paddingCap : ℝ) + (δ : ℝ) ≤ (target : ℝ)) :
    BoundedSuccess (solutionWins wire) p target := by
  intro bits A admitted
  apply (bounded wire p bits A admitted).trans
  apply (Rat.cast_le (K := ℝ)).mp
  have below := short_word_comparison_explicit (candidates wire p) δ discrepancy
  exact below.le.trans fits

/-- A family covering this attacker's successful outputs may be used in place of the
family collected from every output permitted at the machine profile. -/
theorem success_of_word_discrepancy (wire : Wire) (s : Finset Vector) {bits : ℕ → ℕ}
    (A : Run bits)
    (covers : ∀ (z : Seed) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool) (a : Application) (v : Vector),
      (wire.solution (List.ofFn z)).decode (A (seedBits (List.ofFn z)) r) = some ⟨a,v⟩ →
      valid (List.ofFn z) v → v ∈ s)
    (δ target : ℚ) (discrepancy : WordDiscrepancy s δ)
    (fits : uniformFamilyBound s + (paddingCap : ℝ) + (δ : ℝ) ≤ (target : ℝ)) :
    evidenceChance 32 A (solutionWins wire) ≤ target := by
  apply (success_le wire s A covers).trans
  apply (Rat.cast_le (K := ℝ)).mp
  have below := short_word_comparison_explicit s δ discrepancy
  exact below.le.trans fits

theorem discrepancy_from_cover {a b padding δ : ℝ}
    (covered : 1 < a + padding + δ) (bound : a ≤ b) :
    1 - b - padding < δ := by
  linarith only [covered, bound]

noncomputable def allSeedUniformBound : ℝ :=
  (2 : ℝ)^256 / (Q : ℝ)^1088

theorem allSeedUniformBound_le : uniformFamilyBound (seedFamily Finset.univ) ≤ allSeedUniformBound := by
  have count : ((eligible (seedFamily Finset.univ)).card : ℝ) ≤ (2 : ℝ)^256 := by
    have size := (eligible_size _).trans (seedFamily_size Finset.univ)
    rw [Finset.card_univ, seedCount] at size
    exact_mod_cast size
  unfold uniformFamilyBound allSeedUniformBound
  exact div_le_div_of_nonneg_right count (by positivity)

attribute [local irreducible] allSeedUniformBound

/-- The family that covers all seeds forces an almost unit word-law discrepancy.
Its ideal probability is bounded by the family size and the ideal sampler error. -/
theorem all_seed_word_discrepancy (δ : ℚ)
    (discrepancy : WordDiscrepancy (seedFamily Finset.univ) δ) :
    1 - allSeedUniformBound - (paddingCap : ℝ) < (δ : ℝ) := by
  have covered := short_word_comparison_explicit (seedFamily Finset.univ) δ discrepancy
  rw [all_seed_coverage, Rat.cast_one] at covered
  exact discrepancy_from_cover covered allSeedUniformBound_le

theorem all_seed_word_limit (δ : ℚ) (discrepancy : WordDiscrepancy (seedFamily Finset.univ) δ) :
    fraction (seedFamily Finset.univ) = 1 ∧ 1 - allSeedUniformBound - (paddingCap : ℝ) < (δ : ℝ) :=
  ⟨all_seed_coverage,all_seed_word_discrepancy δ discrepancy⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage
