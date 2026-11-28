import NightstreamFPrime.Export.BoundedDepth.PublicReverseHistory
import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.Assumption1
import NightstreamFPrime.Lifecycle.Nebula.EtaRetryFinder
import NightstreamFPrime.Spec.RandomOracle.Joint

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.ReverseMemorySampler

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Nebula NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.Nebula
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd (Experiment)
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open scoped BigOperators NightstreamFPrime.Spec.FieldExtensionRing
open Classical

variable {P A Coin : Type} {w lw : ℕ}
  {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}

abbrev Program (P A : Type) (w lw : ℕ)
    (fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw) :=
  Joint.Program P A EtaOracle.Point (K × K) (NebulaSecurity.Sample w lw fits)

variable (c : Coin → Program P A w lw fits) (fold : Coin → P → A) {q : Coin → ℕ}
  (bounded : ∀ k, (Joint.rightProgram (fold k) (c k)).QueryBound (q k))

def sampler (k : Coin) : EtaRound.EtaSampler (NebulaSecurity.Sample w lw fits) (q k) where
  Coins := Unit
  run _ := Joint.rightProgram (fold k) (c k)
  bounded _ := bounded k

theorem sample_run (k : Coin) (o : EtaOracle.Oracle) :
    ((sampler c fold bounded k).run ()).run o = (c k).run (Joint.answers (fold k) o) :=
  Joint.right_run _ _ _

theorem sample_queries (k : Coin) (o : EtaOracle.Oracle) :
    ((sampler c fold bounded k).run ()).queries o =
      ((c k).queries (Joint.answers (fold k) o)).filterMap Sum.getRight? :=
  Joint.right_queries _ _ _

variable {p : Plan} {app : PortApp p.toGeometry}
  (x : Experiment app.width (NebulaSecurity.Sample app.width lw fits))

noncomputable def law (coins : PMF Coin) (c : Coin → Program P A app.width lw fits) :
    PMF (EtaOracle.Oracle × NebulaSecurity.Sample app.width lw fits) :=
  coins.bind fun k => (Assumption1.uniform EtaOracle.Oracle).map fun o =>
    (o, (c k).run (Joint.answers (fold k) o))

theorem unbalanced_eq [Fintype Coin] (coins : PMF Coin)
    (c : Coin → Program P A app.width lw fits)
    (bound : ∀ k, (Joint.rightProgram (fold k) (c k)).QueryBound (q k)) :
    ((law (app := app) fold coins c).toOuterMeasure {s | x.UnbalancedIn app (EtaOracle.etaOf s.1) s.2}).toReal =
      ∑ k, (coins k).toReal * (sampler c fold bound k).unbalancedChance app x := by
  rw [law, Assumption1.toReal_bind]
  refine Finset.sum_congr rfl fun k _ => congrArg ((coins k).toReal * ·) ?_
  rw [PMF.toOuterMeasure_map_apply, Assumption1.toReal_uniform]
  simp only [EtaRound.EtaSampler.unbalancedChance, sampler, Joint.right_run,
    Set.mem_preimage, Set.mem_ofPred_eq]
  exact (Finset.expect_const (s := Finset.univ (α := Unit)) Finset.univ_nonempty _).symm

noncomputable def linePrice
    (raw : OracleComp EtaOracle.Point (K × K) (NebulaSecurity.Sample app.width lw fits)) (q : Nat) (t : ℝ) : ℝ :=
  let β := 2 * (p.maxTuples : ℝ) / (fieldModulus^2 : ℕ)
  let D := 𝔼 o : EtaOracle.Oracle, ((raw.queries o).toFinset.card : ℝ)
  let M := 𝔼 o : EtaOracle.Oracle, ∑ pt ∈ (raw.queries o).toFinset,
    ((EtaRound.recordClasses (x := x) raw pt o).offDiag.card : ℝ)
  (q + 1 : ℕ)*β + D*t + M*β^2/(4*t)

theorem sampler_unbalanced_le (valid : p.Valid) (c : Coin → Program P A app.width lw fits)
    (bound : ∀ k, (Joint.rightProgram (fold k) (c k)).QueryBound (q k)) (k : Coin) (t : ℝ) (positive : 0 < t) :
    (sampler c fold bound k).unbalancedChance app x ≤ linePrice x (Joint.rightProgram (fold k) (c k)) (q k) t := by
  let s := sampler c fold bound k
  have root := s.unbalancedChance_le (app := app) (x := x) valid
  have retry := EtaRound.retryCollision_le_distinct (x := x) s _ positive
  have classes := div_le_div_of_nonneg_right (EtaRound.twoRunChance_le_recordClasses (x := x) valid s)
    (mul_nonneg (show (0 : ℝ) ≤ 4 by norm_num) positive.le)
  let raw := Joint.rightProgram (fold k) (c k)
  have single (f : OracleComp EtaOracle.Point (K × K) (NebulaSecurity.Sample app.width lw fits) → ℝ) :
      (𝔼 z : s.Coins, f (s.run z)) = f raw := by
    change (𝔼 _ : Unit, f raw) = f raw
    exact Finset.expect_const Finset.univ_nonempty _
  have visits := single (fun r => 𝔼 o : EtaOracle.Oracle, ((r.queries o).toFinset.card : ℝ))
  have records := single (fun r => 𝔼 o : EtaOracle.Oracle, ∑ pt ∈ (r.queries o).toFinset,
    ((EtaRound.recordClasses (x := x) r pt o).offDiag.card : ℝ))
  rw [visits] at retry
  rw [records] at classes
  dsimp only [raw] at retry classes
  unfold linePrice
  change s.unbalancedChance app x ≤ _
  linarith

theorem unbalanced_le [Fintype Coin] (coins : PMF Coin) (valid : p.Valid)
    (c : Coin → Program P A app.width lw fits)
    (bound : ∀ k, (Joint.rightProgram (fold k) (c k)).QueryBound (q k)) (t : Coin → ℝ)
    (positive : ∀ k, 0 < t k) :
    ((law (app := app) fold coins c).toOuterMeasure {s | x.UnbalancedIn app (EtaOracle.etaOf s.1) s.2}).toReal ≤
      ∑ k, (coins k).toReal * linePrice x (Joint.rightProgram (fold k) (c k)) (q k) (t k) := by
  rw [unbalanced_eq fold x coins c bound]
  exact Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left
    (sampler_unbalanced_le fold x valid c bound k (t k) (positive k)) ENNReal.toReal_nonneg

theorem deployed_unbalanced_le (valid : p.Valid) (c : Program P A app.width lw fits) (f : P → A)
    {q : Nat} (bounded : (Joint.rightProgram f c).QueryBound q) (t : ℝ) (positive : 0 < t) :
    let raw := Joint.rightProgram f c
    (𝔼 o : EtaOracle.Oracle, if x.Unbalanced app (raw.run o) then (1 : ℝ) else 0) ≤
      (𝔼 o : EtaOracle.Oracle, if x.Unbalanced app (raw.run o) ∧ ¬ x.UnbalancedIn app (EtaOracle.etaOf o) (raw.run o)
        then (1 : ℝ) else 0) + linePrice x raw q t := by
  intro raw
  have price := sampler_unbalanced_le (fun _ : Unit => f) x valid (fun _ => c) (fun _ => bounded) () t positive
  change (𝔼 _ : Unit, 𝔼 o : EtaOracle.Oracle,
    if x.UnbalancedIn app (EtaOracle.etaOf o) (raw.run o) then (1 : ℝ) else 0) ≤ linePrice x raw q t at price
  rw [Finset.expect_const Finset.univ_nonempty] at price
  apply le_trans _ (add_le_add_right price _)
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun o _ => ?_
  by_cases sampled : x.UnbalancedIn app (EtaOracle.etaOf o) (raw.run o)
  · change _ ≤ _ + (if x.UnbalancedIn app (EtaOracle.etaOf o) (raw.run o) then (1 : ℝ) else 0)
    rw [ite_eq_left sampled]
    split <;> split <;> norm_num
  · change _ ≤ _ + (if x.UnbalancedIn app (EtaOracle.etaOf o) (raw.run o) then (1 : ℝ) else 0)
    simp only [sampled, not_false_eq_true, and_true, ite_false, add_zero, le_refl]

end NightstreamFPrime.Export.BoundedDepth.ReverseMemorySampler
