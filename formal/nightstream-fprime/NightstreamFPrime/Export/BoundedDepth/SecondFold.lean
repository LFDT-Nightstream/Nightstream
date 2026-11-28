import NightstreamFPrime.Export.BoundedDepth.LightPairRecovery
import NightstreamFPrime.Spec.RandomOracle.Checkpoint

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.SecondFold

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle
open IvcWalk PublicFoldOracle StepRelation TerminalBridge
open scoped BigOperators
open Classical

variable {lw : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  (ajtai : AjtaiKey (logicalWidth := lw) (publicFits := fits))
  (actual : WalkAttempt lw fits)

abbrev Prover (width : Nat) (fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width) :=
  OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits)

variable (prover : Prover lw fits)

noncomputable def trial : Test.Answer → Option (WalkAttempt lw fits × IvcWalk.Answer lw fits) :=
  let pivot := rhoAddress actual
  let saved := prover.checkpoint Fidelity.spongeOracle pivot
  let key := actual.link.fold.key
  let cache := LightReverseClock.baseCache ajtai key Fidelity.spongeOracle actual
  let original := cache pivot
  fun word =>
    let second := saved.2.run (Function.update Fidelity.spongeOracle pivot word)
    let result := LightPairRecovery.answerWith ajtai actual second original word
    if LightReverseClock.cachedRetry ajtai key actual second word cache ∧
        second.link.fold.input = actual.link.fold.input ∧ second.link.fold.fresh = actual.link.fold.fresh ∧
        Fork.readRho original ≠ Fork.readRho word ∧ WalkExtracted ajtai actual result then
      some (second,result)
    else none

def ValidPair (word : Test.Answer) (second : WalkAttempt lw fits) (result : IvcWalk.Answer lw fits) : Prop :=
  let o := Function.update Fidelity.spongeOracle (rhoAddress actual) word
  second = prover.run o ∧ (LightFork.game ajtai actual.link.fold.key).Succeeds o second ∧
    rhoAddress second = rhoAddress actual ∧ second.link.fold.input = actual.link.fold.input ∧
    second.link.fold.fresh = actual.link.fold.fresh ∧ rhoAt Fidelity.spongeOracle actual ≠ rhoAt o second ∧
    result = LightPairRecovery.answer ajtai actual second word ∧ WalkExtracted ajtai actual result

theorem trial_iff (word : Test.Answer) (second : WalkAttempt lw fits) (result : IvcWalk.Answer lw fits) :
    trial ajtai actual prover word = some (second,result) ↔ ValidPair ajtai actual prover word second result := by
  let o := Function.update Fidelity.spongeOracle (rhoAddress actual) word
  have resumed := prover.checkpoint_run Fidelity.spongeOracle (rhoAddress actual) word
  dsimp only [trial]
  have original : LightReverseClock.baseCache ajtai actual.link.fold.key Fidelity.spongeOracle actual (rhoAddress actual) =
      Fidelity.spongeOracle (rhoAddress actual) := LightReverseClock.baseCache_target _ _ _ _
  rw [resumed, original, LightReverseClock.baseCachedRetry_iff]
  have scalar {a : WalkAttempt lw fits} (same : rhoAddress a = rhoAddress actual) :
      rhoAt o a = Fork.readRho word := by simp [rhoAt,o,same]
  constructor
  · intro h
    split at h
    · next ok =>
        obtain ⟨⟨accepted,site⟩,running,fresh,changed,extracted⟩ := ok
        obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj h)
        exact ⟨rfl,accepted,site,running,fresh,by rwa [scalar site],rfl,extracted⟩
    · contradiction
  · rintro ⟨rfl,accepted,site,running,fresh,changed,rfl,extracted⟩
    rw [ite_eq_left ⟨⟨accepted,site⟩,running,fresh,by rwa [scalar site] at changed,extracted⟩]
    rfl

theorem found_sound (n : Nat) (words : Fin n → Test.Answer) (out : WalkAttempt lw fits × IvcWalk.Answer lw fits)
    (hit : tryWords (trial ajtai actual prover) n words = some out) :
    ∃ i : Fin n, ValidPair ajtai actual prover (words i) out.1 out.2 := by
  obtain ⟨i,found⟩ := tryWords_hit n words out hit
  exact ⟨i,(trial_iff ajtai actual prover (words i) out.1 out.2).mp found⟩

noncomputable def missRate : ℝ := 𝔼 word, if (trial ajtai actual prover word).isNone then 1 else 0

theorem miss_exact (n : Nat) :
    (𝔼 tape : Fin n → Test.Answer, if (tryWords (trial ajtai actual prover) n tape).isNone then (1 : ℝ) else 0) =
      missRate ajtai actual prover ^ n := tryWords_miss _ n

theorem fixed_images_no_pair
    (light : HyperNova.Construction2.BoundedDepth.circuitStep actual.link.fold.circuit = .light)
    (accepted : WalkSucceeds ajtai actual) (nonzero : ¬ ZeroFresh ajtai actual) (word : Test.Answer)
    (fixed : outputImages ajtai (prover.run (Function.update Fidelity.spongeOracle (rhoAddress actual) word)) =
      outputImages ajtai actual) : trial ajtai actual prover word = none := by
  cases h : trial ajtai actual prover word with
  | none => rfl
  | some pair =>
    obtain ⟨second,z⟩ := pair
    obtain ⟨fromRun,valid,_,running,fresh,changed,_⟩ := (trial_iff ajtai actual prover word second z).mp h
    have images := (congrArg (outputImages ajtai) fromRun).trans fixed
    have equalScalar := same_inputs_images_rho (key := actual.link.fold.key) (otherKey := actual.link.fold.key)
      (ideal := second) (actual := actual) (left := Function.update Fidelity.spongeOracle (rhoAddress actual) word)
      (right := Fidelity.spongeOracle) ajtai valid (light_succeeds_deployed ajtai actual light accepted)
      running fresh images nonzero
    exact (changed equalScalar.symm).elim

theorem no_pivot_no_pair
    (light : HyperNova.Construction2.BoundedDepth.circuitStep actual.link.fold.circuit = .light)
    (accepted : WalkSucceeds ajtai actual) (nonzero : ¬ ZeroFresh ajtai actual)
    (origin : prover.run Fidelity.spongeOracle = actual)
    (absent : rhoAddress actual ∉ prover.queries Fidelity.spongeOracle) (word : Test.Answer) :
    trial ajtai actual prover word = none := by
  apply fixed_images_no_pair ajtai actual prover light accepted nonzero
  have resumed := prover.checkpoint_run Fidelity.spongeOracle (rhoAddress actual) word
  rw [OracleComp.checkpoint_miss absent] at resumed
  exact congrArg (outputImages ajtai) (resumed.symm.trans origin)

theorem no_pivot_miss_rate
    (light : HyperNova.Construction2.BoundedDepth.circuitStep actual.link.fold.circuit = .light)
    (accepted : WalkSucceeds ajtai actual) (nonzero : ¬ ZeroFresh ajtai actual)
    (origin : prover.run Fidelity.spongeOracle = actual)
    (absent : rhoAddress actual ∉ prover.queries Fidelity.spongeOracle) :
    missRate ajtai actual prover = 1 := by
  unfold missRate
  simp only [no_pivot_no_pair ajtai actual prover light accepted nonzero origin absent, Option.isNone_none,
    ite_true, Finset.expect_const Finset.univ_nonempty]

theorem replay_only (n : Nat)
    (light : HyperNova.Construction2.BoundedDepth.circuitStep actual.link.fold.circuit = .light)
    (accepted : WalkSucceeds ajtai actual) (nonzero : ¬ ZeroFresh ajtai actual) :
    (𝔼 words : Fin n → Test.Answer, if (tryWords (trial ajtai actual (.done actual)) n words).isNone
      then (1 : ℝ) else 0) = 1 := by
  rw [miss_exact, no_pivot_miss_rate ajtai actual (.done actual) light accepted nonzero rfl
    (by simp [OracleComp.queries]), one_pow]

theorem read_bound {q : Nat} (cap : prover.QueryBound q) (n : Nat) (words : Fin n → Test.Answer) :
    let base : LightFork.Oracle lw fits := Fidelity.spongeOracle
    let p := rhoAddress actual
    let saved := prover.checkpoint base p
    let sites := LightReverseClock.verifierPoints ajtai actual.link.fold.key actual
    (prover.queries base).length + saved.1.length + sites.length +
      (∑ i, (1 + (saved.2.queries (Function.update base p (words i))).length)) ≤
      q + saved.1.length + 34 + n * (1 + (q - saved.1.length)) := by
  intro base p saved sites
  have each (i : Fin n) := (OracleComp.checkpoint_bound cap base p).queries_length_le
    (Function.update base p (words i))
  have ends : (∑ i : Fin n, (1 + (saved.2.queries (Function.update base p (words i))).length)) ≤
      ∑ _ : Fin n, (1 + (q - saved.1.length)) := Finset.sum_le_sum fun i _ => Nat.add_le_add_left (each i) 1
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at ends
  have len : sites.length = 34 := (LightReverseClock.verifier_points_exact ajtai actual.link.fold.key actual).2.1
  have initial := cap.queries_length_le base
  rw [len]
  exact Nat.add_le_add (Nat.add_le_add_right (Nat.add_le_add_right initial _) _) ends

section Public

open PublicReverseHistory NebulaSecurity
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd (MemoryStatement)

variable {w : Nat} {relation : ProductionKey.LogicalRelation lw fits} (keys : Fin 2 → CircuitKey lw fits)
  {step : AppState → AppWitness → AppState} {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)
  (source : Nat → Sample w lw fits → WalkAttempt lw fits → Prover lw fits)

noncomputable def next (s : Sample w lw fits) (j n : Nat) (words : Fin n → Test.Answer) : Sample w lw fits :=
  match target ajtai keys exports s with
  | none => skip s
  | some a => advance s (((tryWords (trial ajtai a (source j s a)) n words).map Prod.snd).getD (Assumption1.fallback a))

noncomputable def walk (input : MemoryStatement w × IvcSecurity.Output lw fits) (n : Nat)
    (tape : Nat → Fin n → Test.Answer) : Nat → Sample w lw fits
  | 0 => start input
  | j+1 => next ajtai keys exports source (walk input n tape j) j n (tape j)

theorem walk_path (input : MemoryStatement w × IvcSecurity.Output lw fits) (n : Nat)
    (tape : Nat → Fin n → Test.Answer) : Path input (walk ajtai keys exports source input n tape) := by
  constructor
  · rfl
  · intro j
    simp only [walk, next]
    split <;> exact ⟨_, rfl⟩

noncomputable def stagePrice (s : Sample w lw fits) (j n : Nat) : ℝ :=
  match target ajtai keys exports s with
  | none => 0
  | some a => if WalkSucceeds ajtai a then missRate ajtai a (source j s a)^n else 0

theorem stage_loss_le (s : Sample w lw fits) (j n : Nat) :
    (𝔼 words : Fin n → Test.Answer, if StageLoss ajtai keys exports s (next ajtai keys exports source s j n words)
      then (1 : ℝ) else 0) ≤
    stagePrice ajtai keys exports source s j n := by
  unfold stagePrice
  cases pick : target ajtai keys exports s with
  | none => simp [StageLoss,pick]
  | some a =>
    dsimp only
    by_cases accepted : WalkSucceeds ajtai a
    · rw [ite_eq_left accepted, ← miss_exact]
      apply Finset.expect_le_expect
      intro words _
      split
      · next loss =>
          obtain ⟨b,z,selected,adv,_,miss⟩ := loss
          obtain rfl := Option.some.inj (selected.symm.trans pick)
          cases got : tryWords (trial ajtai b (source j s b)) n words with
          | none => simp
          | some out =>
            obtain ⟨word,ok⟩ := found_sound ajtai b (source j s b) n words out got
            have eq : out.2 = z := by
              have h := congrArg (fun t : Sample w lw fits => t.2.2) adv
              simpa [next,pick,got,advance] using h
            exact (miss (eq ▸ ok.2.2.2.2.2.2.2)).elim
      · split <;> norm_num
    · simp [StageLoss,pick,accepted]

variable (input : MemoryStatement w × IvcSecurity.Output lw fits) (n : Nat)

noncomputable def history : (d : Nat) → (Fin d → Fin n → Test.Answer) → Sample w lw fits × Prop
  | 0, _ => (start input, False)
  | j+1, tape =>
    let before := history j (Fin.init tape)
    let after := next ajtai keys exports source before.1 j n (tape (Fin.last j))
    (after, before.2 ∨ StageLoss ajtai keys exports before.1 after)

theorem history_walk (tape : Nat → Fin n → Test.Answer) (d : Nat) :
    let rows := fun i : Fin d => tape i
    (history ajtai keys exports source input n d rows).1 = walk ajtai keys exports source input n tape d ∧
    ((history ajtai keys exports source input n d rows).2 ↔ ∃ j < d, StageLoss ajtai keys exports
      (walk ajtai keys exports source input n tape j) (walk ajtai keys exports source input n tape (j+1))) := by
  induction d with
  | zero => simp [history,walk]
  | succ d ih =>
    obtain ⟨atDepth,lost⟩ := ih
    dsimp only at atDepth lost ⊢
    simp only [history,walk,Fin.init_def,Fin.val_castSucc,Fin.val_last,atDepth,lost,Nat.exists_lt_succ_right,and_self]

theorem history_loss_le (d : Nat) (price : Nat → ℝ)
    (bound : ∀ j < d, ∀ past : Fin j → Fin n → Test.Answer,
      stagePrice ajtai keys exports source (history ajtai keys exports source input n j past).1 j n ≤ price j) :
    (𝔼 tape, if (history ajtai keys exports source input n d tape).2 then (1 : ℝ) else 0) ≤
      ∑ j ∈ Finset.range d, price j := by
  induction d with
  | zero => simp [history]
  | succ d ih =>
    rw [HyperNova.ReverseTape.expect_snoc d, Finset.sum_range_succ]
    have prior := ih (fun j h => bound j (Nat.lt_succ_of_lt h))
    apply le_trans _ (add_le_add_left prior (price d))
    have lift : ((𝔼 past, if (history ajtai keys exports source input n d past).2 then (1 : ℝ) else 0) + price d) =
        (𝔼 past, ((if (history ajtai keys exports source input n d past).2 then (1 : ℝ) else 0) + price d)) := by
      rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
    rw [lift]
    refine Finset.expect_le_expect fun past _ => ?_
    let state := history ajtai keys exports source input n d past
    have stepBound := (stage_loss_le ajtai keys exports source state.1 d n).trans (bound d d.lt_succ_self past)
    simp only [history, Fin.init_snoc, Fin.snoc_last]
    by_cases h : state.2
    · simp only [show (history ajtai keys exports source input n d past).2 from h, true_or, ite_true,
        Finset.expect_const Finset.univ_nonempty]
      have nonneg : 0 ≤ 𝔼 row : Fin n → Test.Answer, if StageLoss ajtai keys exports state.1
          (next ajtai keys exports source state.1 d n row) then (1:ℝ) else 0 :=
        Finset.expect_nonneg fun _ _ => by split <;> norm_num
      linarith
    · simpa only [show ¬ (history ajtai keys exports source input n d past).2 from h, false_or,
        ite_false, zero_add] using stepBound

def extendRows {d n : Nat} (rows : Fin d → Fin n → Test.Answer) (j : Nat) : Fin n → Test.Answer :=
  if h : j < d then rows ⟨j,h⟩ else fun _ _ => 0

theorem first_loss_le (d : Nat) (within : input.2.1.iteration ≤ d+1) (price : Nat → ℝ)
    (bound : ∀ j < d, ∀ past : Fin j → Fin n → Test.Answer,
      stagePrice ajtai keys exports source (history ajtai keys exports source input n j past).1 j n ≤ price j) :
    (𝔼 rows : Fin d → Fin n → Test.Answer, if ∃ j, FirstFoldLoss ajtai keys exports input.2
      (walk ajtai keys exports source input n (extendRows rows)) j then (1 : ℝ) else 0) ≤
      ∑ j ∈ Finset.range d, price j := by
  apply le_trans _ (history_loss_le ajtai keys exports source input n d price bound)
  refine Finset.expect_le_expect fun rows _ => ?_
  split
  · next found =>
      obtain ⟨j, _, _, active, loss⟩ := found
      have h := (history_walk ajtai keys exports source input n (extendRows rows) d).2.mpr
        ⟨j,by omega,loss⟩
      have restrict : (fun i : Fin d => extendRows rows i) = rows := funext fun i => by simp [extendRows,i.isLt]
      rw [restrict] at h
      rw [ite_eq_left h]
  · split <;> norm_num

end Public

end NightstreamFPrime.Export.BoundedDepth.SecondFold
