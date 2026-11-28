import NightstreamFPrime.Export.BoundedDepth.NebulaSecurity
import NightstreamFPrime.Export.BoundedDepth.EtaSponge
import NightstreamFPrime.Lifecycle.Nebula.EtaRetryFinder
import tests.AxiomAudit

namespace PublicRetryLaw

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.Nebula.EtaOracle
open NightstreamFPrime.Lifecycle.Nebula.EtaRound
open NightstreamFPrime.Export.BoundedDepth.NebulaSecurity
open scoped NightstreamFPrime.Spec.FieldExtensionRing BigOperators
open Classical

variable {width logicalWidth : ℕ}
  {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}

private noncomputable def stamp (initial : ℕ) (fixed a : K × K) : ℕ :=
  if a = fixed then initial else initial + 1 + (Fintype.equivFin (K × K) a).val

private theorem stamp_injective (initial : ℕ) (fixed : K × K) :
    Function.Injective (stamp initial fixed) := by
  intro a b same
  by_cases ha : a = fixed <;> by_cases hb : b = fixed
  · exact ha.trans hb.symm
  · simp only [stamp, ha, hb, ite_true, ite_false] at same
    omega
  · simp only [stamp, ha, hb, ite_true, ite_false] at same
    omega
  · simp only [stamp, ha, hb, ite_false, Nat.add_left_cancel_iff] at same
    exact (Fintype.equivFin _).injective (Fin.ext same)

private def readOnce {S : Type} (pt : Point) (result : K × K → S) : EtaSampler S 1 where
  Coins := Unit
  run _ := .query pt fun a => .done (result a)
  bounded _ := .query _ _ 0 fun _ => .done _ 0

noncomputable def sampleChangeChance {S : Type} (s : EtaSampler S 1) (pt : Point) (o : Oracle) : ℝ :=
  𝔼 coin, 𝔼 a : K × K,
    if (s.run coin).run o ≠ (s.run coin).run (Function.update o pt a) then 1 else 0

private theorem fresh_chance (old : K × K) :
    (𝔼 a : K × K, if a = old then (0 : ℝ) else 1) = 1 - 1/(fieldModulus : ℝ)^4 := by
  calc
    _ = 𝔼 a : K × K, ((1 : ℝ) - if a = old then 1 else 0) := by
      refine Finset.expect_congr rfl fun a _ => ?_
      split <;> norm_num
    _ = _ := by
      rw [Finset.expect_sub_distrib, Finset.expect_const Finset.univ_nonempty,
        Finset.expect_eq_sum_div_card]
      simp [Fintype.card_prod, FieldExtensionRing.card_K]
      ring

private theorem read_injective {S : Type} (f : K × K → S) (inj : Function.Injective f)
    (pt : Point) (o : Oracle) :
    sampleChangeChance (readOnce pt f) pt o = 1 - 1/(fieldModulus : ℝ)^4 := by
  unfold sampleChangeChance
  change (𝔼 _ : Unit, 𝔼 a : K × K,
    if f (o pt) ≠ f (Function.update o pt a pt) then (1 : ℝ) else 0) = _
  rw [Finset.expect_const Finset.univ_nonempty, ← fresh_chance (o pt)]
  refine Finset.expect_congr rfl fun a _ => ?_
  simp only [Function.update_self, ne_eq, inj.eq_iff]
  by_cases h : a = o pt
  · simp [h]
  · simp [h, Ne.symm h]

theorem deployed_output_does_not_fix_replay
    (history : Sample width logicalWidth fits) (pt : Point) :
    ∃ fixed responsive : EtaSampler (Sample width logicalWidth fits) 1,
      (∀ coin, (fixed.run coin).run deployed = history) ∧
      (∀ coin, (responsive.run coin).run deployed = history) ∧
      (∀ o coin, (fixed.run coin).queries o = [pt]) ∧
      (∀ o coin, (responsive.run coin).queries o = [pt]) ∧
      (∀ o, sampleChangeChance fixed pt o = 0) ∧
      (∀ o, sampleChangeChance responsive pt o = 1 - 1/(fieldModulus : ℝ)^4) := by
  let vary (a : K × K) : Sample width logicalWidth fits :=
    ({ history.1 with finalTs := stamp history.1.finalTs (deployed pt) a }, history.2)
  have inj : Function.Injective vary := fun _ _ eq =>
    stamp_injective _ _ (congrArg (fun s : Sample width logicalWidth fits => s.1.finalTs) eq)
  refine ⟨readOnce pt (fun _ => history), readOnce pt vary, fun _ => rfl, ?_, fun _ _ => rfl,
    fun _ _ => rfl, ?_, ?_⟩
  · intro _
    simp [readOnce, OracleComp.run, vary, stamp]
  · intro o
    simp [sampleChangeChance, readOnce, OracleComp.run]
  · exact read_injective vary inj pt

open NightstreamFPrime.Spec.Nebula
open NightstreamFPrime.Lifecycle.Nebula
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd
open NightstreamFPrime.Export.BoundedDepth

theorem transfer_uses_one_sampler {p : Plan} (valid : p.Valid) (app : PortApp p.toGeometry)
    (x : Experiment app.width (Sample app.width logicalWidth fits)) {q calls : ℕ}
    {World : Type} (wins : World → ℝ) (world : World)
    (transfer : Sponge.Transfer EtaSponge.Conditions wins
      (fun s : EtaSampler (Sample app.width logicalWidth fits) q => s.unbalancedChance app x) calls) :
    ∃ s : EtaSampler (Sample app.width logicalWidth fits) q, ∀ t : ℝ, 0 < t →
      let β := 2 * (p.maxTuples : ℝ) / (fieldModulus ^ 2 : ℕ)
      let D := 𝔼 coin, 𝔼 o : Oracle, (((s.run coin).queries o).toFinset.card : ℝ)
      let M := 𝔼 coin, 𝔼 o : Oracle, ∑ pt ∈ ((s.run coin).queries o).toFinset,
        ((recordClasses (x := x) (s.run coin) pt o).offDiag.card : ℝ)
      wins world ≤ (q+1 : ℕ)*β + D*t + M*β^2/(4*t) + Sponge.spongeError calls := by
  obtain ⟨s, bound⟩ := EtaSponge.unbalanced_le valid app x wins calls transfer world
  refine ⟨s, fun t positive => ?_⟩
  dsimp only
  have classes := div_le_div_of_nonneg_right (twoRunChance_le_recordClasses (x := x) valid s)
    (show 0 ≤ 4*t by positivity)
  linarith [retryCollision_le_distinct (x := x) s t positive]

end PublicRetryLaw

#audit_axioms PublicRetryLaw.deployed_output_does_not_fix_replay
#audit_axioms PublicRetryLaw.transfer_uses_one_sampler
