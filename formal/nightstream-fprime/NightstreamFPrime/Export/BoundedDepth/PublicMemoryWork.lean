import NightstreamFPrime.Export.BoundedDepth.PublicReverseWork

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicMemoryWork

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle NightstreamFPrime.Spec.Nebula
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.Nebula NightstreamFPrime.Lifecycle.Nebula.EtaOracle
open NightstreamFPrime.Lifecycle.RandomOracle.WeightedRetry
open scoped BigOperators NightstreamFPrime.Spec.FieldExtensionRing
open Classical

private theorem selected_mean {P A : Type} [Fintype P] [DecidableEq P] [Fintype A] [Nonempty A]
    (select : (P → A) → P) (work : (P → A) → ℝ) :
    (𝔼 o, 𝔼 v, work (Function.update o (select o) v)) =
      𝔼 o, work o * exposure (fun p s => select s = p) 1 o := by
  rw [← weighted_lines]
  apply Finset.expect_congr rfl
  intro o _
  simp [NightstreamFPrime.Lifecycle.RandomOracle.WeightedRetry.trialWeight]

private theorem checked_queries {P A S : Type} (c : OracleComp P A S) (f : S → P) (o : P → A) :
    (c.thenQuery f).queries o = c.queries o ++ [f (c.run o)] := by
  induction c with
  | done => rfl
  | query p k ih => exact congrArg (p :: ·) (ih (o p))

variable {p : Plan} (app : PortApp p.toGeometry) {Sample P A : Type}
  (x : EndToEnd.Experiment app.width Sample) (c : Joint.Program P A Point (K × K) Sample) (fold : P → A)

noncomputable def selected (o : Oracle) := EtaRound.chosen app x ((Joint.rightProgram fold c).run o)

noncomputable def draws (o : Oracle) : List (P ⊕ Point) :=
  (c.thenQuery (fun sample => .inr (EtaRound.chosen app x sample))).queries (Joint.answers fold o)

noncomputable def retry (o : Oracle) (v : K × K) := Function.update o (selected app x c fold o) v

noncomputable def density (o : Oracle) : ℝ :=
  exposure (fun pt s => selected app x c fold s = pt) 1 o

theorem density_mean : (𝔼 o, density app x c fold o) = 1 := by
  simpa [density] using (selected_mean (selected app x c fold) (fun _ => 1)).symm

theorem eta_points (o : Oracle) (v : K × K) :
    ((draws app x c fold o).filterMap Sum.getRight?).toFinset ∪
      ((draws app x c fold (retry app x c fold o v)).filterMap Sum.getRight?).toFinset =
        EtaRound.twoRunPoints (x := x) (Joint.rightProgram fold c) o v := by
  have trace (s) : (draws app x c fold s).filterMap Sum.getRight? =
      (((Joint.rightProgram fold c).thenQuery (EtaRound.chosen app x)).queries s) := by
    simp only [draws, checked_queries, List.filterMap_append, Joint.right_queries, Joint.right_run]
    rfl
  simp only [trace, retry, selected, EtaRound.twoRunPoints]

noncomputable def pairReads (o : Oracle) (v : K × K) : Nat :=
  (draws app x c fold o).length + (draws app x c fold (retry app x c fold o v)).length + 1

private theorem two_means (work : Oracle → ℝ) :
    (𝔼 o, 𝔼 v, (work o + work (retry app x c fold o v) + 1)) =
      1 + 𝔼 o, work o * (1+density app x c fold o) := by
  simp only [Finset.expect_add_distrib, Fintype.expect_const, mul_add, mul_one]
  rw [show (𝔼 o, 𝔼 v, work (retry app x c fold o v)) = _ from selected_mean (selected app x c fold) work]
  unfold density
  ring

theorem expected_pair_reads :
    (𝔼 o, 𝔼 v, (pairReads app x c fold o v : ℝ)) =
      1 + 𝔼 o, ((draws app x c fold o).length : ℝ) * (1+density app x c fold o) := by
  simpa only [pairReads, Nat.cast_add, Nat.cast_one] using two_means app x c fold (fun o => ((draws app x c fold o).length : ℝ))

private theorem count_drawn {T : Type} [Fintype T] [DecidableEq T] (pts : List T) :
    (∑ pt, if pt ∈ pts then (1:ℝ) else 0) = pts.toFinset.card := by
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
  congr 2
  ext pt
  simp

theorem density_le_checked (o : Oracle) : density app x c fold o ≤
    (((Joint.rightProgram fold c).thenQuery (EtaRound.chosen app x)).queries o).toFinset.card := by
  let sel := selected app x c fold
  let hit := fun pt s => sel s = pt
  let checked := (Joint.rightProgram fold c).thenQuery (EtaRound.chosen app x)
  have asks (pt s) (yes : hit pt s) : pt ∈ checked.queries s := by
    rw [← yes]
    exact OracleComp.mem_queries_thenQuery _ _ _
  refine (exposure_le_reachable hit 1 o).trans ?_
  calc
    _ ≤ ∑ pt, if pt ∈ checked.queries o then (1:ℝ) else 0 := by
      apply Finset.sum_le_sum
      intro pt _
      by_cases zero : mass (lineSet hit pt o) = 0
      · simp only [ite_eq_left zero]; split <;> norm_num
      · simp [zero, queried_of_mass hit asks pt o zero]
    _ = _ := count_drawn _

noncomputable def freshReads (o : Oracle) (v : K × K) : Nat :=
  ((draws app x c fold o).toFinset ∪ (draws app x c fold (retry app x c fold o v)).toFinset).card + 1

noncomputable def sharedReads (o : Oracle) (v : K × K) : Nat :=
  ((draws app x c fold o).toFinset ∩ (draws app x c fold (retry app x c fold o v)).toFinset).card

theorem expected_fresh_reads :
    (𝔼 o, 𝔼 v, (freshReads app x c fold o v : ℝ)) + (𝔼 o, 𝔼 v, (sharedReads app x c fold o v : ℝ)) =
      1 + 𝔼 o, ((draws app x c fold o).toFinset.card : ℝ) * (1+density app x c fold o) := by
  let work := fun o => ((draws app x c fold o).toFinset.card : ℝ)
  rw [← two_means app x c fold work, ← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun o _ => ?_
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun v _ => ?_
  let first := (draws app x c fold o).toFinset
  let second := (draws app x c fold (retry app x c fold o v)).toFinset
  change ((first ∪ second).card + 1 : ℕ) + ((first ∩ second).card : ℝ) = (first.card : ℝ) + second.card + 1
  have identity := Finset.card_union_add_card_inter first second
  exact_mod_cast (show (first ∪ second).card + 1 + (first ∩ second).card = first.card + second.card + 1 by omega)

section Public

open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle.BoundedDepth NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open StepRelation TerminalBridge
open PublicReverseExperiment (Row rows)

variable {lw tries : Nat} {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  {relation : ProductionKey.LogicalRelation lw fits}
  (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := lw) (publicFits := fits))
  (keys : Fin 2 → CircuitKey lw fits) {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)
  (seed : PublicReverseProgram.Seed app.width lw fits)
  (experiment : EndToEnd.Experiment app.width (NebulaSecurity.Sample app.width lw fits))

noncomputable local instance : Fintype (Row lw fits tries) := Pi.instFintype

theorem expected_public_finder_work (n : Nat) (refresh : RefreshFork.Oracle lw fits) :
    let mixed := PublicReverseProgram.program ajtai keys exports seed n (fun _ => (none : LightReverseClock.TableId tries))
    let fixed := fun (tape : Fin n → Row lw fits tries) light => LightReverseProgram.values (rows tape) (light,refresh)
    (𝔼 tape, 𝔼 light, 𝔼 o, 𝔼 v, (pairReads app experiment mixed (fixed tape light) o v : ℝ)) =
      1 + 𝔼 tape, 𝔼 light, 𝔼 o, ((1:ℝ)+(mixed.queries (Joint.answers (fixed tape light) o)).length) *
        (1+density app experiment mixed (fixed tape light) o) := by
  dsimp only
  simp_rw [expected_pair_reads]
  simp only [draws, checked_queries, List.length_append, List.length_cons, List.length_nil, Nat.zero_add,
    Nat.cast_add, Nat.cast_one, Finset.expect_add_distrib, Fintype.expect_const]
  apply congrArg (fun z : ℝ => 1+z)
  apply Finset.expect_congr rfl
  intro tape _
  apply Finset.expect_congr rfl
  intro light _
  apply Finset.expect_congr rfl
  intro o _
  rw [add_comm (_ : ℝ) 1]

end Public

end NightstreamFPrime.Export.BoundedDepth.PublicMemoryWork
