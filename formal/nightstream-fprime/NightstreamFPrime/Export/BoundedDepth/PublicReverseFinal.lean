import NightstreamFPrime.Export.BoundedDepth.PublicReverseHistory
import NightstreamFPrime.Export.BoundedDepth.NebulaFinal

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicReverseFinal

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.Nebula
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.Nebula
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd (MemoryStatement)
open IvcWalk FinalVerifier NebulaSecurity PublicReverseHistory TerminalBridge

private theorem ends_walk {X : Type} {f : X → Prop} (log : Log X) (g : Compression.Game X)
    (ends : g.Ends f) (pos : Pos g) (x : X) (path : walk log g pos = some x) : f x := by
  induction g with
  | pure y => exact Option.some.inj path ▸ ends
  | draw C bad next ih =>
    match pos with
    | none => simp [walk] at path
    | some ⟨c, p⟩ =>
      simp only [walk] at path
      split at path
      · exact ih c (ends c) p path
      · contradiction
  | recv M next ih =>
    match pos with
    | none => simp [walk] at path
    | some ⟨m, p⟩ => exact ih m (ends m) p path

private theorem ends_restore {X : Type} {f : X → Prop} (g : Compression.Game X) (ends : g.Ends f)
    (q : ℕ) (log : Log X) : (restore g q log).Ends fun o => ∀ a, o = some a → f a := by
  induction q generalizing log with
  | zero => exact fun p a same => ends_walk log g ends p a same
  | succ q ih =>
    intro p
    show (Compression.Game.answer (fun log' => restore g q log') log (Pos.node g p)).Ends _
    generalize Pos.node g p = n
    cases n with
    | draw C _ _ => exact fun _ => ih _
    | pure => exact ih log
    | recv => exact ih log

private theorem ends_support {X : Type} (g : Compression.Game X) (s : Strategy X) {f : X → Prop}
    (ends : g.Ends f) {x : X} (present : x ∈ (law s g).support) : f x := by
  induction g with
  | pure a => exact ((PMF.mem_support_pure_iff _ _).mp present) ▸ ends
  | draw C _ next ih =>
    obtain ⟨c, _, hc⟩ := (PMF.mem_support_bind_iff _ _ _).mp present
    exact ih c (ends c) hc
  | recv M next ih => exact ih (s M next) (ends _) present

variable {lw : Nat} {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  (setup : Setup .light lw fits)

theorem game_ends_light : setup.game.Ends fun result =>
    ∀ o, result = some o → LightVisit.Light (initial (o.1, setup.proofOf o)) := by
  intro input
  obtain ⟨statement, claims?⟩ := input
  cases claims? with
  | none =>
    intro o equal
    dsimp only at equal
    split at equal
    · cases equal
      exact True.intro
    · contradiction
  | some claims =>
    dsimp only
    split_ifs with accepted
    · intro W
      unfold Setup.afterW
      rw [ends_bind]
      apply Ends.of_forall
      intro out
      cases out with
      | none => exact fun _ equal => nomatch equal
      | some probe =>
        dsimp only
        rw [ends_bind]
        apply Ends.of_forall
        intro r o equal
        cases r with
        | none => contradiction
        | some found =>
          dsimp only [Option.bind_some] at equal
          split_ifs at equal
          cases equal
          exact LightVisit.initial_light setup statement claims W probe accepted.1.2.2.2.2
    · exact fun _ equal => nomatch equal

theorem restored_light (s : Strategy (Option (Option (Outcome lw fits)))) (q : Nat)
    {result : Option (Option (Outcome lw fits))} (present : result ∈ (law s (restore setup.game q [])).support) :
    LightVisit.Light (initial (FinalHistory.outputOf setup result)) := by
  have h := ends_support _ s (ends_restore _ (game_ends_light setup) q []) present
  rcases result with _ | (_ | o)
  · trivial
  · trivial
  · exact h _ rfl o rfl

open scoped BigOperators ENNReal
open MeasureTheory
open RunCompleteness

noncomputable def probability {T : Type} (μ : PMF T) (event : T → Prop) : ℝ :=
  (μ.toOuterMeasure {t | event t}).toReal

private theorem probability_mono {T : Type} (μ : PMF T) {e f : T → Prop}
    (h : ∀ t ∈ μ.support, e t → f t) : probability μ e ≤ probability μ f := by
  unfold probability
  apply ENNReal.toReal_mono (event_ne_top _ _)
  rw [← PMF.toOuterMeasure_apply_inter_support μ {t | e t}]
  exact measure_mono fun t ⟨et, supp⟩ => h t supp et

private theorem probability_or {T : Type} (μ : PMF T) (e f : T → Prop) :
    probability μ (fun t => e t ∨ f t) ≤ probability μ e + probability μ f := by
  unfold probability
  rw [← ENNReal.toReal_add (event_ne_top _ _) (event_ne_top _ _)]
  exact ENNReal.toReal_mono (ENNReal.add_ne_top.mpr ⟨event_ne_top _ _, event_ne_top _ _⟩)
    (measure_union_le {t | e t} {t | f t})

private theorem probability_any {T : Type} (μ : PMF T) {d : ℕ} (e : Fin d → T → Prop) :
    probability μ (fun t => ∃ j, e j t) ≤ ∑ j, probability μ (e j) := by
  classical
  have eq : {t | ∃ j, e j t} = ⋃ j, {t | e j t} := by ext; simp
  unfold probability
  rw [eq, ← ENNReal.toReal_sum (fun j _ => event_ne_top μ {t | e j t})]
  exact ENNReal.toReal_mono (ENNReal.sum_ne_top.mpr fun j _ => event_ne_top _ _)
    (measure_iUnion_fintype_le _ _)

private theorem probability_cover {T : Type} (μ : PMF T) {d : ℕ} (bad reject state chain eta : T → Prop)
    (collision failed : Fin d → T → Prop)
    (cover : ∀ t ∈ μ.support, bad t → reject t ∨
      (∃ j, collision j t ∨ failed j t) ∨ state t ∨ chain t ∨ eta t) :
    probability μ bad ≤ probability μ reject + (∑ j, (probability μ (collision j) + probability μ (failed j))) +
      probability μ state + probability μ chain + probability μ eta := by
  let stage := fun t => ∃ j, collision j t ∨ failed j t
  have sum : probability μ stage ≤ ∑ j, (probability μ (collision j) + probability μ (failed j)) :=
    (probability_any μ (fun j t => collision j t ∨ failed j t)).trans
      (Finset.sum_le_sum fun j _ => probability_or μ _ _)
  have all := probability_mono μ cover
  have outer := probability_or μ reject (fun t => stage t ∨ state t ∨ chain t ∨ eta t)
  have stages := probability_or μ stage (fun t => state t ∨ chain t ∨ eta t)
  have states := probability_or μ state (fun t => chain t ∨ eta t)
  linarith [probability_or μ chain eta]

variable {p : Plan} (app : PortApp p.toGeometry)
  {relation : ProductionKey.LogicalRelation lw fits} {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2 ^ cubeVariables}
  (exports : Exports relation setup.ajtai setup.circuitKeys step cubeFits)

theorem falseMemory_active_le (widths : Fin 2 → Nat) (premises : Premises setup widths)
    (valid : p.Valid) (keysShaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (program : exports.program = MemoryApp.program p.toGeometry app)
    (prover : Strategy (Option (Option (Outcome lw fits)))) (queries : Nat)
    {Tape : Type} (μ : PMF Tape) (result : Tape → Option (Option (Outcome lw fits)))
    (origin : μ.map result = law prover (restore setup.game queries []))
    (seedInput : Tape → MemoryStatement app.width × IvcSecurity.Output lw fits)
    (walk : Tape → Nat → Sample app.width lw fits)
    (runs : ∀ t ∈ μ.support, Path (seedInput t) (walk t)) :
    let d := p.sMax * p.n
    let x := experiment app setup.ajtai setup.circuitKeys exports
    probability μ (fun t => NebulaFinal.FalseMemory setup app exports (result t) (walk t d)) ≤
      queries * finalError + probability μ (fun t => (seedInput t).2 ≠ FinalHistory.outputOf setup (result t)) + (∑ j : Fin d,
        (probability μ (fun t => FirstCollision setup.ajtai setup.circuitKeys exports (walk t) j) +
         probability μ (fun t => j.val < d - 1 ∧ FirstFoldLoss setup.ajtai setup.circuitKeys exports (FinalHistory.outputOf setup (result t)) (walk t) j))) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.StateLinkCollision app (walk t d)) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.ChainCollision app (walk t d)) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.Unbalanced app (walk t d)) := by
  classical
  intro d x
  let rejects := fun (r : Option (Option (Outcome lw fits))) => ¬ ∀ a, r = some a → ∀ o, a = some o →
    Verifies setup.ajtai setup.circuitKeys step widths (fun _ _ => 0) o.1 (setup.proofOf o)
  have rejectBound : probability μ (fun t => rejects (result t)) ≤ queries * finalError := by
    have same : μ.toOuterMeasure {t | rejects (result t)} =
        (law prover (restore setup.game queries [])).toOuterMeasure {r | rejects r} := by
      rw [← origin, PMF.toOuterMeasure_map_apply]
      rfl
    rw [probability, same, ← prob_eq_law]
    exact restore_sound _ prover _ _ (game_avoids setup step (fun _ _ => 0) premises)
      (game_densityLe setup) (by unfold finalError; positivity) queries
  let mismatch := fun t => (seedInput t).2 ≠ FinalHistory.outputOf setup (result t)
  have rejectOrMismatch : probability μ (fun t => rejects (result t) ∨ mismatch t) ≤
      queries * finalError + probability μ mismatch := (probability_or μ _ _).trans (add_le_add_left rejectBound _)
  let coll := fun (j : Fin d) t => FirstCollision setup.ajtai setup.circuitKeys exports (walk t) j
  let fail := fun (j : Fin d) t => j.val < d - 1 ∧ FirstFoldLoss setup.ajtai setup.circuitKeys exports (FinalHistory.outputOf setup (result t)) (walk t) j
  let bad := fun t => NebulaFinal.FalseMemory setup app exports (result t) (walk t d)
  let state := fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.StateLinkCollision app (walk t d)
  let chain := fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.ChainCollision app (walk t d)
  let eta := fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.Unbalanced app (walk t d)
  have cover : ∀ t ∈ μ.support, bad t → (rejects (result t) ∨ mismatch t) ∨ (∃ j, coll j t ∨ fail j t) ∨
      state t ∨ chain t ∨ eta t := by
    rintro t ht ⟨o, accepted, checks, missed⟩
    by_cases rejected : rejects (result t)
    · exact Or.inl (Or.inl rejected)
    by_cases wrong : mismatch t
    · exact Or.inl (Or.inr wrong)
    have same : (seedInput t).2 = FinalHistory.outputOf setup (result t) := not_not.mp wrong
    have verifies := not_not.mp rejected _ accepted o rfl
    have support : result t ∈ (law prover (restore setup.game queries [])).support := by
      rw [← origin]
      exact (PMF.mem_support_map_iff _ _ _).mpr ⟨t, ht, rfl⟩
    have light := restored_light setup prover queries support
    have eq : seedInput t = ((seedInput t).1, FinalHistory.outputOf setup (result t)) := Prod.ext rfl same
    have path := eq ▸ runs t ht
    have atOrigin : (walk t d).2.1 = initial (o.1, setup.proofOf o) := by
      simpa only [accepted, FinalHistory.outputOf] using (path.initial_data d).2.1
    have deployed : x.Bad app (Checked app setup.ajtai setup.circuitKeys (step := step) (fun _ _ => 0)) (walk t d) := by
      refine ⟨⟨?_, congrArg Visit.bounds atOrigin⟩, ?_, ?_⟩
      · rw [atOrigin]
        exact holds_of_verifies verifies
      · change EndToEnd.VerifierChecks p (walk t d).2.1.statement (walk t d).1
        rw [atOrigin]; exact checks
      · change ¬ (EndToEnd.History _ (walk t d).2.1.statement _ _ ∧ _)
        rw [congrArg Visit.statement atOrigin]; exact missed
    rcases checked_first setup.ajtai setup.circuitKeys exports app path valid keysShaped program
        (fun _ _ => 0) light deployed with ⟨j, bound, event⟩ | events
    · refine Or.inr (Or.inl ⟨⟨j, bound⟩, event.elim Or.inl (fun hit => Or.inr ⟨?_, hit⟩)⟩)
      have iter : (FinalHistory.outputOf setup (result t)).1.iteration ≤ d := by
        simpa only [accepted, FinalHistory.outputOf] using checks.iteration_le
      exact lt_of_lt_of_le hit.2.2.1 (Nat.sub_le_sub_right iter 1)
    · obtain ⟨clear, stateHit | chainHit | etaHit⟩ := events
      · exact Or.inr (Or.inr (Or.inl ⟨clear, stateHit⟩))
      · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨clear, chainHit⟩)))
      · exact Or.inr (Or.inr (Or.inr (Or.inr ⟨clear, etaHit⟩)))
  exact (probability_cover μ bad (fun t => rejects (result t) ∨ mismatch t) state chain eta coll fail cover).trans (by
    gcongr)

theorem falseMemory_first_le_of_mismatch (widths : Fin 2 → Nat) (premises : Premises setup widths)
    (valid : p.Valid) (keysShaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (program : exports.program = MemoryApp.program p.toGeometry app)
    (prover : Strategy (Option (Option (Outcome lw fits)))) (queries : Nat)
    {Tape : Type} (μ : PMF Tape) (result : Tape → Option (Option (Outcome lw fits)))
    (origin : μ.map result = law prover (restore setup.game queries []))
    (seedInput : Tape → MemoryStatement app.width × IvcSecurity.Output lw fits)
    (walk : Tape → Nat → Sample app.width lw fits)
    (runs : ∀ t ∈ μ.support, Path (seedInput t) (walk t)) :
    let d := p.sMax * p.n
    let x := experiment app setup.ajtai setup.circuitKeys exports
    probability μ (fun t => NebulaFinal.FalseMemory setup app exports (result t) (walk t d)) ≤
      queries * finalError + probability μ (fun t => (seedInput t).2 ≠ FinalHistory.outputOf setup (result t)) + (∑ j : Fin d,
        (probability μ (fun t => FirstCollision setup.ajtai setup.circuitKeys exports (walk t) j) +
         probability μ (fun t => FirstFoldLoss setup.ajtai setup.circuitKeys exports (FinalHistory.outputOf setup (result t)) (walk t) j))) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.StateLinkCollision app (walk t d)) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.ChainCollision app (walk t d)) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.Unbalanced app (walk t d)) := by
  apply (falseMemory_active_le setup app exports widths premises valid keysShaped program prover queries
    μ result origin seedInput walk runs).trans
  gcongr with j
  exact probability_mono μ fun _ _ hit => hit.2

theorem falseMemory_first_le (widths : Fin 2 → Nat) (premises : Premises setup widths)
    (valid : p.Valid) (keysShaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (program : exports.program = MemoryApp.program p.toGeometry app)
    (prover : Strategy (Option (Option (Outcome lw fits)))) (queries : Nat)
    {Tape : Type} (μ : PMF Tape) (result : Tape → Option (Option (Outcome lw fits)))
    (origin : μ.map result = law prover (restore setup.game queries []))
    (claim : Tape → MemoryStatement app.width) (walk : Tape → Nat → Sample app.width lw fits)
    (runs : ∀ t ∈ μ.support, Path (claim t, FinalHistory.outputOf setup (result t)) (walk t)) :
    let d := p.sMax * p.n
    let x := experiment app setup.ajtai setup.circuitKeys exports
    probability μ (fun t => NebulaFinal.FalseMemory setup app exports (result t) (walk t d)) ≤
      queries * finalError + (∑ j : Fin d,
        (probability μ (fun t => FirstCollision setup.ajtai setup.circuitKeys exports (walk t) j) +
         probability μ (fun t => FirstFoldLoss setup.ajtai setup.circuitKeys exports (FinalHistory.outputOf setup (result t)) (walk t) j))) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.StateLinkCollision app (walk t d)) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.ChainCollision app (walk t d)) +
      probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.Unbalanced app (walk t d)) := by
  have h := falseMemory_first_le_of_mismatch setup app exports widths premises valid keysShaped program prover
    queries μ result origin (fun t => (claim t, FinalHistory.outputOf setup (result t))) walk runs
  have zero : probability μ (fun t => FinalHistory.outputOf setup (result t) ≠ FinalHistory.outputOf setup (result t)) = 0 := by
    simp [probability]
  simpa only [zero, add_zero] using h

theorem falseMemory_le (widths : Fin 2 → Nat) (premises : Premises setup widths)
    (valid : p.Valid) (keysShaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (program : exports.program = MemoryApp.program p.toGeometry app)
    (prover : Strategy (Option (Option (Outcome lw fits)))) (queries : Nat)
    {Tape : Type} (μ : PMF Tape) (result : Tape → Option (Option (Outcome lw fits)))
    (origin : μ.map result = law prover (restore setup.game queries []))
    (claim : Tape → MemoryStatement app.width) (walk : Tape → Nat → Sample app.width lw fits)
    (runs : ∀ t ∈ μ.support, Path (claim t, FinalHistory.outputOf setup (result t)) (walk t)) :
    let d := p.sMax * p.n
    let x := experiment app setup.ajtai setup.circuitKeys exports
    probability μ (fun t => NebulaFinal.FalseMemory setup app exports (result t) (walk t d)) ≤
      queries * finalError + (∑ j : Fin d,
        (probability μ (fun t => WalkCollision setup.ajtai setup.circuitKeys exports
          (cursor setup.ajtai setup.circuitKeys exports (walk t j))) +
         probability μ (fun t => StageLoss setup.ajtai setup.circuitKeys exports (walk t j) (walk t (j+1 : Nat))))) +
      probability μ (fun t => x.StateLinkCollision app (walk t d)) +
      probability μ (fun t => x.ChainCollision app (walk t d)) +
      probability μ (fun t => x.Unbalanced app (walk t d)) := by
  intro d x
  apply (falseMemory_first_le setup app exports widths premises valid keysShaped program prover queries μ result
    origin claim walk runs).trans
  gcongr
  · exact probability_mono μ fun _ _ hit => hit.2
  · exact probability_mono μ fun _ _ hit => hit.2.2.2
  all_goals exact probability_mono μ fun _ _ hit => hit.2

theorem probability_disjoint {T : Type} (μ : PMF T) {d : Nat} (f : Fin d → T → Prop)
    (single : ∀ t i j, f i t → f j t → i = j) :
    probability μ (fun t => ∃ j, f j t) = ∑ j, probability μ (f j) := by
  classical
  let : MeasurableSpace T := ⊤
  have measurable (S : Set T) : MeasurableSet S := trivial
  have pairwise : Pairwise (fun i j : Fin d => Disjoint {t | f i t} {t | f j t}) := by
    intro i j diff
    exact Set.disjoint_left.mpr fun t h₁ h₂ => diff (single t i j h₁ h₂)
  have eq : {t | ∃ j, f j t} = ⋃ j, {t | f j t} := by ext; simp
  have sum := @measure_iUnion _ _ _ μ.toMeasure _ (fun j : Fin d => {t | f j t})
    pairwise (fun _ => measurable _)
  rw [tsum_fintype] at sum
  unfold probability
  simp_rw [← μ.toMeasure_apply_eq_toOuterMeasure_apply (measurable _)]
  rw [eq, sum]
  exact ENNReal.toReal_sum fun _ _ => measure_ne_top _ _

theorem probability_first_fault {T : Type} (μ : PMF T) (walk : T → Nat → Sample app.width lw fits) (d : Nat) :
    probability μ (fun t => ∃ j < d, Fault setup.ajtai setup.circuitKeys exports (walk t) j) =
      ∑ j : Fin d, probability μ (fun t => FirstFault setup.ajtai setup.circuitKeys exports (walk t) j) := by
  rw [← probability_disjoint _ _ (fun t _ _ fi fj =>
    Fin.ext (firstFault_unique setup.ajtai setup.circuitKeys exports (walk t) fi fj))]
  congr 1
  funext t
  exact propext ⟨fun h => by
    obtain ⟨j, lt, hit⟩ := firstFault_exists setup.ajtai setup.circuitKeys exports (walk t) h
    exact ⟨⟨j, lt⟩, hit⟩, fun ⟨j, hit⟩ => ⟨j, j.isLt, hit.2⟩⟩

noncomputable def firstCharge {Tape : Type} (μ : PMF Tape)
    (result : Tape → Option (Option (Outcome lw fits))) (walk : Tape → Nat → Sample app.width lw fits) : ℝ :=
  let d := p.sMax * p.n
  let x := experiment app setup.ajtai setup.circuitKeys exports
  (∑ j : Fin d, (probability μ (fun t => FirstCollision setup.ajtai setup.circuitKeys exports (walk t) j) +
    probability μ (fun t => FirstFoldLoss setup.ajtai setup.circuitKeys exports
      (FinalHistory.outputOf setup (result t)) (walk t) j))) +
    probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.StateLinkCollision app (walk t d)) +
    probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.ChainCollision app (walk t d)) +
    probability μ (fun t => Clear setup.ajtai setup.circuitKeys exports (walk t) d ∧ x.Unbalanced app (walk t d))

theorem real_first_le (widths : Fin 2 → Nat) (premises : Premises setup widths)
    (valid : p.Valid) (keysShaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (programEq : exports.program = MemoryApp.program p.toGeometry app)
    (prover : Strategy (Option (Option (Outcome lw fits)))) (queries : Nat)
    {Tape : Type} (μ : PMF Tape) (result : Tape → Option (Option (Outcome lw fits)))
    (origin : μ.map result = law prover (restore setup.game queries []))
    (claim : Tape → MemoryStatement app.width) (walk : Tape → Nat → Sample app.width lw fits)
    (runs : ∀ t ∈ μ.support, Path (claim t, FinalHistory.outputOf setup (result t)) (walk t))
    (opening : Compression.Akita.Use) (real : Compression.Akita.Prover opening.scheme opening.claims)
    (event : real.Tape → Prop) (akita : opening.Knowledge real) (binding : opening.Binding)
    (accepts : ∀ t, event t → opening.Opens real t)
    (composition : opening.Composition real event (probability μ fun t =>
      NebulaFinal.FalseMemory setup app exports (result t) (walk t (p.sMax * p.n)))) :
    (real.tape.toOuterMeasure {t | event t}).toReal ≤
      queries * finalError + opening.error real + firstCharge setup app exports μ result walk := by
  have ideal :=  falseMemory_first_le setup app exports widths premises valid keysShaped programEq prover queries
    μ result origin claim walk runs
  have ak := opening.wins_le real event _ akita binding accepts composition
  unfold firstCharge
  dsimp only at ideal
  linarith

end NightstreamFPrime.Export.BoundedDepth.PublicReverseFinal
