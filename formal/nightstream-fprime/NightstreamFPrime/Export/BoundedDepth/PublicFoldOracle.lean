import Mathlib.Data.Nat.Choose.Bounds
import Mathlib.Data.Nat.Choose.Sum
import NightstreamFPrime.Spec.RandomOracle.DistinctHits
import NightstreamFPrime.Export.BoundedDepth.PublicReverseProgram
import NightstreamFPrime.Export.BoundedDepth.RomWalk
import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseClock

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicFoldOracle

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle
open IvcWalk (WalkAttempt WalkSucceeds WalkExtracted)
open scoped BigOperators
open Classical

variable {width : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width}
  (ajtai : AjtaiKey (logicalWidth := width) (publicFits := fits))

private theorem light_game_iff (o : RomModel.Oracle width fits) (a : WalkAttempt width fits)
    (light : HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light) :
    (LightFork.game ajtai a.link.fold.key).Succeeds o.1 a ↔ RomModel.Succeeds ajtai (o, a) := by
  change (_ = _ ∧ _) ↔ _
  rw [and_iff_right rfl]
  exact RomModel.succeeds_congr ajtai (by rw [light]; rfl)

theorem light_succeeds_deployed (a : WalkAttempt width fits)
    (light : HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light)
    (accepted : WalkSucceeds ajtai a) :
    (LightFork.game ajtai a.link.fold.key).Succeeds Fidelity.spongeOracle a :=
  (light_game_iff ajtai Fidelity.deployedOracle a light).mpr
    ((RomWalk.succeeds_iff_walkSucceeds ajtai Fidelity.deployedOracle_deployed a).mpr accepted)

theorem light_succeeds_iff_of_agree (o : RomModel.Oracle width fits) (a : WalkAttempt width fits)
    (light : HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light)
    (agree : ∀ x ∈ LightReverseClock.verifierPoints ajtai a.link.fold.key a,
      o.1 x = Fidelity.spongeOracle x) :
    RomModel.Succeeds ajtai (o, a) ↔ WalkSucceeds ajtai a := by
  let dep : RomModel.Oracle width fits := Fidelity.deployedOracle
  have localEq := LightReverseClock.succeeds_congr o.1 dep.1 ajtai a.link.fold.key a
    (fun c => agree _ (((LightReverseClock.verifier_points_exact ajtai a.link.fold.key a).2.2 _).mpr ⟨c, rfl⟩))
  exact (light_game_iff ajtai o a light).symm.trans
    (localEq.trans ((light_game_iff ajtai dep a light).trans
      (RomWalk.succeeds_iff_walkSucceeds ajtai Fidelity.deployedOracle_deployed a)))

theorem public_failure_or_mismatched_read (o : RomModel.Oracle width fits) (a : WalkAttempt width fits)
    (answer : IvcWalk.Answer width fits)
    (light : HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light)
    (succeeds : WalkSucceeds ajtai a) (failed : ¬WalkExtracted ajtai a answer) :
    (RomModel.Succeeds ajtai (o,a) ∧ ¬RomModel.Extracted ajtai (o,a) answer) ∨
      (¬RomModel.Succeeds ajtai (o,a) ∧
        ∃ x ∈ LightReverseClock.verifierPoints ajtai a.link.fold.key a, o.1 x ≠ Fidelity.spongeOracle x) := by
  by_cases modeled : RomModel.Succeeds ajtai (o,a)
  · exact Or.inl ⟨modeled, failed⟩
  · refine Or.inr ⟨modeled, ?_⟩
    by_contra! agrees
    exact modeled ((light_succeeds_iff_of_agree ajtai o a light agrees).mpr succeeds)

open NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint.StrongReduction

private theorem accepted_round_point (o : LightFork.Oracle width fits) (a : WalkAttempt width fits)
    (ok : (LightFork.game ajtai a.link.fold.key).Succeeds o a) :
    a.link.fold.output.1.point =
      (Test.coins o ((LightFork.game ajtai a.link.fold.key).statement a)
        ((LightFork.game ajtai a.link.fold.key).messages a)).roundPoint := by
  obtain ⟨_, _, _, accepted, _⟩ := ok
  obtain ⟨_, folded, _⟩ := (HyperNova.Construction2.BoundedDepth.accepts_iff _ _ _ _ _ _ _ _ _).mp accepted
  have eq := (LightFork.folds_eq_some ajtai folded).2.2
  exact congrArg (fun claim => claim.point) eq

section RoundCoins

variable {schedule : Schedule} {w : Nat} (statement : schedule.Statement) (messages : schedule.Messages w)

private theorem round_site_injective :
    Function.Injective (fun i => Test.point statement messages (.round i)) := by
  intro i j same
  have eq := Test.eq_of_point_eq statement messages same rfl
  exact Schedule.Challenge.round.inj eq

private theorem round_coordinate (o : Test.Point schedule w → Test.Answer) (i : Fin schedule.shape.cubeVariables) :
    RoundByRound.coordinate (Test.coins o statement messages).roundPoint i =
      Test.decodeK (Sponge.slotOf 0) (o (Test.point statement messages (.round i))) := by
  simp only [RoundByRound.coordinate, Test.coins, Schedule.coinsFrom, List.getElem_ofFn,
    Test.read_challengeAddress]
  rfl

end RoundCoins

section Fork

variable {schedule : Schedule} {w : Nat} {Out Start : Type}
  (game : Fork.Game schedule w Out Start) (a : OracleComp (Test.Point schedule w) Test.Answer Out)

theorem valid_fork_cannot_keep_both_reads
    (o fixed : Test.Point schedule w → Test.Answer) (r : Fin schedule.rhoCount → Test.Answer)
    (i : Fin schedule.rhoCount) (valid : Fork.ForkValid game a o r i) :
    let base := Fork.rhoPoint game a i o
    let rerun := Fork.forked game a o r i
    let retry := Fork.rhoPoint game a i rerun
    ¬ (Fork.readRho (o base) = Fork.readRho (fixed base) ∧
      Fork.readRho (rerun retry) = Fork.readRho (fixed retry)) := by
  dsimp only
  intro ⟨first, second⟩
  rw [valid.1.2, Fork.forked, Function.update_self] at second
  exact valid.2.1 (Fork.readRho_eq_iff _ _ |>.mp (second.trans first.symm))

end Fork

private theorem equality_mass {A : Type} [Fintype A] [DecidableEq A] (v : A) :
    (𝔼 a : A, if a = v then (1:ℝ) else 0) = 1 / (Fintype.card A : ℝ) := by
  rw [Fintype.expect_eq_sum_div_card]
  congr 1
  rw [Finset.sum_eq_single v (fun i _ ne => ite_eq_right ne) (by simp)]
  exact ite_eq_left rfl

private theorem decode_hit (v : K) :
    (𝔼 a : Test.Answer, if Test.decodeK (Sponge.slotOf 0) a = v then (1 : ℝ) else 0) =
      1 / (fieldModulus : ℝ)^2 := by
  let test := fun x : K => if x = v then (1:ℝ) else 0
  change (𝔼 a, test (Test.decodeK (Sponge.slotOf 0) a)) = _
  rw [Test.expect_decodeK, ← Test.expect_pairs]
  calc
    _ = 𝔼 w : F × F, if w = (v.1,v.2) then (1:ℝ) else 0 := by
      refine Finset.expect_congr rfl fun w _ => ?_
      obtain ⟨x,y⟩ := w
      obtain ⟨u,z⟩ := v
      simp only [test, K.mk.injEq, Prod.mk.injEq]
    _ = _ := by rw [equality_mass]; simp only [Fintype.card_prod, Fintype.card_fin, F, Nat.cast_mul, pow_two]


private theorem independent_reads {I P A : Type} [DecidableEq I] [Fintype P] [DecidableEq P]
    [Fintype A] [Nonempty A] (site : I → P) (unique : Function.Injective site)
    (pass : I → A → Bool) (δ : ℝ) (single : ∀ i, (𝔼 a : A, if pass i a then (1 : ℝ) else 0) = δ)
    (indices : Finset I) :
    (𝔼 o : P → A, if ∀ i ∈ indices, pass i (o (site i)) then (1 : ℝ) else 0) = δ ^ indices.card := by
  induction indices using Finset.induction_on with
  | empty => simp
  | @insert i s absent ih =>
    let val := fun o : P → A => if ∀ j ∈ insert i s, pass j (o (site j)) then (1 : ℝ) else 0
    change (𝔼 o, val o) = _
    rw [expect_update (site i) val, Finset.card_insert_of_notMem absent, pow_succ, ← ih, Finset.expect_mul]
    refine Finset.expect_congr rfl fun o _ => ?_
    have keep (v : A) : (∀ j ∈ insert i s, pass j (Function.update o (site i) v (site j))) ↔
        pass i v ∧ ∀ j ∈ s, pass j (o (site j)) := by
      rw [Finset.forall_mem_insert, Function.update_self]
      exact and_congr_right fun _ => forall_congr' fun j => forall_congr' fun mem => by
        rw [Function.update_of_ne (fun (eq : site j = site i) => absent ((unique eq) ▸ mem)) v o]
    by_cases rest : ∀ j ∈ s, pass j (o (site j))
    · rw [ite_eq_left rest, one_mul, ← single i]
      refine Finset.expect_congr rfl fun v _ => ?_
      unfold val
      by_cases one : pass i v
      · rw [ite_eq_left ((keep v).mpr ⟨one,rest⟩), ite_eq_left one]
      · rw [ite_eq_right (fun h => one ((keep v).mp h).1), ite_eq_right one]
    · rw [ite_eq_right rest, zero_mul]
      apply Finset.expect_eq_zero
      intro v _
      exact ite_eq_right fun h => rest ((keep v).mp h).2

theorem fixed_attempt_table_agreement (a : WalkAttempt width fits) :
    (𝔼 o : LightFork.Oracle width fits,
        if ∀ x ∈ LightReverseClock.verifierPoints ajtai a.link.fold.key a, o x = Fidelity.spongeOracle x
        then (1 : ℝ) else 0) = 1 / (fieldModulus : ℝ)^(Poseidon2.rate * 34) := by
  let pts := LightReverseClock.verifierPoints ajtai a.link.fold.key a
  obtain ⟨nodup, len, _⟩ := LightReverseClock.verifier_points_exact ajtai a.link.fold.key a
  have count : pts.toFinset.card = 34 := (List.toFinset_card_of_nodup nodup).trans len
  have card : Fintype.card Test.Answer = fieldModulus ^ Poseidon2.rate := by simp [Test.Answer, F]
  have eq := independent_reads (id : RomModel.LightPoint width fits → _) Function.injective_id
    (fun site v => decide (v = Fidelity.spongeOracle site)) (1 / (Fintype.card Test.Answer : ℝ))
    (fun site => by simpa only [decide_eq_true_eq] using equality_mass (Fidelity.spongeOracle site)) pts.toFinset
  simpa only [id_eq, List.mem_toFinset, count, card, decide_eq_true_eq, Nat.cast_pow, one_div, inv_pow, pow_mul, pts] using eq


private theorem round_point_mass {schedule : Schedule} {w : Nat} (statement : schedule.Statement)
    (messages : schedule.Messages w) (output : CubePoint K schedule.shape.cubeVariables) :
    (𝔼 o : Test.Point schedule w → Test.Answer,
      if ∀ i, RoundByRound.coordinate (Test.coins o statement messages).roundPoint i =
        RoundByRound.coordinate output i then (1:ℝ) else 0) = 1 / (fieldModulus : ℝ)^(2*schedule.shape.cubeVariables) := by
  let site := fun (i : Fin schedule.shape.cubeVariables) => Test.point statement messages (.round i)
  let pass := fun (i : Fin schedule.shape.cubeVariables) (v : Test.Answer) =>
    decide (Test.decodeK (Sponge.slotOf 0) v = RoundByRound.coordinate output i)
  have each (i : Fin schedule.shape.cubeVariables) :
      (𝔼 v : Test.Answer, if pass i v then (1:ℝ) else 0) = 1 / (fieldModulus : ℝ)^2 :=
    by simpa only [pass, decide_eq_true_eq] using decode_hit (RoundByRound.coordinate output i)
  have prob := independent_reads site (round_site_injective statement messages) pass
    (1 / (fieldModulus : ℝ)^2) each Finset.univ
  simpa only [Finset.card_univ, Fintype.card_fin, one_div, inv_pow, pow_mul, Finset.mem_univ,
    true_implies, round_coordinate, pass, site, decide_eq_true_eq] using prob

theorem fixed_light_acceptance (a : WalkAttempt width fits) :
    (𝔼 o : LightFork.Oracle width fits,
      if (LightFork.game ajtai a.link.fold.key).Succeeds o a then (1:ℝ) else 0) ≤
        1 / (fieldModulus : ℝ)^(2*cubeVariables) := by
  let game := LightFork.game ajtai a.link.fold.key
  refine le_trans ?_ (round_point_mass (game.statement a) (game.messages a) a.link.fold.output.1.point).le
  refine Finset.expect_le_expect fun o _ => ?_
  by_cases ok : game.Succeeds o a
  · have point := accepted_round_point ajtai o a ok
    rw [ite_eq_left ok, ite_eq_left (fun i => congrArg (fun p => RoundByRound.coordinate p i) point.symm)]
  · rw [ite_eq_right ok]
    split <;> norm_num

private noncomputable def roundSite (a : WalkAttempt width fits) (i : Fin cubeVariables) :
    RomModel.LightPoint width fits :=
  let game := LightFork.game ajtai a.link.fold.key
  Test.point (game.statement a) (game.messages a) (.round i)

private noncomputable def matchesSponge (pt : RomModel.LightPoint width fits) (v : Test.Answer) : Bool :=
  decide (Test.decodeK (Sponge.slotOf 0) v = Test.decodeK (Sponge.slotOf 0) (Fidelity.spongeOracle pt))

private theorem public_and_rom_match {a : WalkAttempt width fits} {o : LightFork.Oracle width fits}
    (light : HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light)
    (actual : WalkSucceeds ajtai a) (modeled : (LightFork.game ajtai a.link.fold.key).Succeeds o a)
    (i : Fin cubeVariables) : matchesSponge (roundSite ajtai a i) (o (roundSite ajtai a i)) := by
  let game := LightFork.game ajtai a.link.fold.key
  have deployed := (light_game_iff ajtai Fidelity.deployedOracle a light).mpr
    ((RomWalk.succeeds_iff_walkSucceeds ajtai Fidelity.deployedOracle_deployed a).mpr actual)
  have same := (accepted_round_point ajtai o a modeled).symm.trans
    (accepted_round_point ajtai _ a deployed)
  have coordinate := congrArg (fun p => RoundByRound.coordinate p i) same
  change decide (_ = _) = true
  apply decide_eq_true
  exact (round_coordinate (game.statement a) (game.messages a) o i).symm.trans
    (coordinate.trans (round_coordinate (game.statement a) (game.messages a) Fidelity.spongeOracle i))

theorem selected_public_and_rom_acceptance {q : Nat} {State : Type}
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer State)
    (select : State → Option (WalkAttempt width fits))
    (bounded : c.QueryBound q) (refresh : RefreshFork.Oracle width fits) :
    (𝔼 o : LightFork.Oracle width fits,
      if ∃ a, select (c.run o) = some a ∧
        HyperNova.Construction2.BoundedDepth.circuitStep a.link.fold.circuit = .light ∧
        WalkSucceeds ajtai a ∧ RomModel.Succeeds ajtai ((o,refresh), a) then (1:ℝ) else 0) ≤
      ((q+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables := by
  let sites := fun state => (select state).elim [] fun a => List.ofFn (roundSite ajtai a)
  let checked := c.thenQueries sites
  have count : checked.QueryBound (q+cubeVariables) := bounded.thenQueries fun st => by
    unfold sites
    cases select st <;> simp
  let good := matchesSponge (width := width) (fits := fits)
  have small (pt : RomModel.LightPoint width fits) :
      (𝔼 v : Test.Answer, if good pt v then (1:ℝ) else 0) ≤ 1/(fieldModulus : ℝ)^2 := by
    simpa only [good, matchesSponge, decide_eq_true_eq] using
      (decode_hit (Test.decodeK (Sponge.slotOf 0) (Fidelity.spongeOracle pt))).le
  apply le_trans _ (DistinctHits.tail_le good _ (by positivity) small count cubeVariables)
  refine Finset.expect_le_expect fun o _ => ?_
  split
  · next both =>
    obtain ⟨a, chosen, light, actual, model⟩ := both
    have win := (light_game_iff ajtai (o,refresh) a light).mpr model
    let image := (Finset.univ : Finset (Fin cubeVariables)).image (roundSite ajtai a)
    have inject : Function.Injective (roundSite ajtai a) :=
      round_site_injective ((LightFork.game ajtai a.link.fold.key).statement a)
        ((LightFork.game ajtai a.link.fold.key).messages a)
    have size : image.card = cubeVariables :=
      (Finset.card_image_of_injective _ inject).trans (by simp)
    have subset : image ⊆ DistinctHits.successes good o ∅ checked := by
      intro x hx
      obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hx
      refine Finset.mem_filter.mpr ⟨Finset.mem_sdiff.mpr ⟨List.mem_toFinset.mpr ?_, by simp⟩,
        public_and_rom_match ajtai light actual win i⟩
      apply OracleComp.mem_queries_thenQueries sites o c
      simp only [sites, chosen, Option.elim_some]
      exact List.mem_ofFn.mpr ⟨i, rfl⟩
    rw [ite_eq_left (size ▸ Finset.card_le_card subset)]
  · split <;> norm_num

theorem adaptive_public_and_rom_acceptance {q : Nat}
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    (bounded : c.QueryBound q) (refresh : RefreshFork.Oracle width fits) :
    (𝔼 o : LightFork.Oracle width fits,
      if HyperNova.Construction2.BoundedDepth.circuitStep (c.run o).link.fold.circuit = .light ∧
        WalkSucceeds ajtai (c.run o) ∧ RomModel.Succeeds ajtai ((o,refresh), c.run o) then (1:ℝ) else 0) ≤
      ((q+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables := by
  simpa only [Option.some.injEq, exists_eq_left'] using
    selected_public_and_rom_acceptance ajtai c some bounded refresh

private theorem price {queryBits count num den : ℕ} (denPos : 0 < den)
    (bound : den * (2^queryBits+count)^count < num * count.factorial * (fieldModulus^2)^cubeVariables)
    {q : ℕ} (cost : q ≤ 2^queryBits) :
    ((q+count).choose count : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables < (num:ℝ)/den := by
  let n := 2^queryBits+count
  have monotone := Nat.choose_le_choose count (Nat.add_le_add_right cost count)
  refine lt_of_le_of_lt (mul_le_mul_of_nonneg_right
    ((show ((q+count).choose count : ℝ) ≤ n.choose count by exact_mod_cast monotone).trans
      (Nat.choose_le_pow_div (α := ℝ) count n)) (by positivity)) ?_
  have fact : (0:ℝ) < count.factorial := by exact_mod_cast Nat.factorial_pos count
  have field : (0:ℝ) < fieldModulus := by exact_mod_cast (show 0 < fieldModulus by decide)
  have denReal : (0:ℝ) < den := by exact_mod_cast denPos
  rw [one_div_pow, div_mul_div_comm, mul_one, div_lt_div_iff₀ (by positivity) denReal]
  dsimp only [n]
  push_cast
  simpa only [Nat.cast_mul, Nat.cast_add, Nat.cast_pow, Nat.cast_ofNat, mul_assoc, mul_comm den _] using
    (show ((den * (2^queryBits+count)^count : ℕ) : ℝ) <
      ((num * count.factorial * (fieldModulus^2)^cubeVariables : ℕ) : ℝ) by exact_mod_cast bound)

set_option maxRecDepth 2048 in -- fixed-size: 28 PiCCS rounds at the 128-bit classical budget
theorem same_attempt_budget {q : ℕ} (calls : q ≤ 2^128) :
    ((q+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables <
      1 / (2:ℝ)^97 := by
  exact_mod_cast price (num := 1) (den := 2^97) (count := cubeVariables) (by decide) (by decide +kernel) calls

set_option maxRecDepth 2048 in -- fixed-size: 28 PiCCS rounds at the 128-bit classical budget
theorem same_attempt_half_budget {q : ℕ} (calls : q ≤ 2^127) :
    ((q+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables <
      1 / (2:ℝ)^125 := by
  exact_mod_cast price (num := 1) (den := 2^125) (count := cubeVariables) (by decide) (by decide +kernel) calls

open HyperNova.Construction2.BoundedDepth (circuitStep)
open Folding.Schedule (extractedBefore)

structure SameInputs (ideal actual : WalkAttempt width fits) : Prop where
  key : ideal.link.fold.key = actual.link.fold.key
  running : ideal.link.fold.input = actual.link.fold.input
  fresh : ideal.link.fold.fresh = actual.link.fold.fresh
  bound : extractedBefore productionGlobalParams (circuitStep ideal.link.fold.circuit) ideal.bound ≤
    extractedBefore productionGlobalParams (circuitStep actual.link.fold.circuit) actual.bound

theorem SameInputs.extracted {ideal actual : WalkAttempt width fits} (targets : SameInputs ideal actual)
    (o : RomModel.Oracle width fits) (answer : IvcWalk.Answer width fits)
    (opens : RomModel.Extracted ajtai (o,ideal) answer) : WalkExtracted ajtai actual answer := by
  have fields : WalkExtracted ajtai ideal answer := opens
  obtain ⟨⟨⟨commitment, projection, norm⟩, point, evaluations⟩, fresh⟩ := fields
  rcases targets with ⟨sameKey, running, sameFresh, tighter⟩
  refine ⟨⟨⟨?_, ?_, fun column => (norm column).trans_le tighter⟩, ?_, ?_⟩, ?_⟩
  · simpa only [← sameKey, ← running] using commitment
  · simpa only [← sameKey, ← running] using projection
  · simpa only [← sameKey, ← running] using point
  · simpa only [← sameKey, ← running] using evaluations
  · simpa only [← sameKey, ← sameFresh] using fresh


def SameOpening (a : WalkAttempt width fits) : Prop :=
  (a.link.fold.input.commitment, a.link.fold.input.publicInput) =
    (a.link.fold.fresh.commitments ⟨0, by decide⟩, a.link.fold.fresh.publicInputs ⟨0, by decide⟩)

theorem fallback_same_opening {a : WalkAttempt width fits}
    (opens : WalkExtracted ajtai a (Assumption1.fallback a)) : SameOpening a :=
  Prod.ext (opens.1.1.1.symm.trans opens.2.1.1) (opens.1.1.2.1.symm.trans opens.2.1.2.1)

theorem light_extract_fallback_of_reject (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    {n : Nat} (o : LightFork.Oracle width fits) (tape : Fin n → RomModel.Oracle width fits)
    (reject : ¬(LightFork.game ajtai key).Succeeds o (c.run o)) :
    Assumption1.lightExtract ajtai key c n o tape = Assumption1.fallback (c.run o) := by
  unfold Assumption1.lightExtract Budgeted.extract
  split
  · unfold Assumption1.lightAnswer
    exact dite_eq_right fun ok => reject ok.1
  · rfl

theorem adaptive_public_extraction {q n : Nat} (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    (bounded : c.QueryBound q) (refresh : RefreshFork.Oracle width fits)
    (tapes : LightFork.Oracle width fits → Fin n → RomModel.Oracle width fits) :
    (𝔼 o : LightFork.Oracle width fits,
      let a := c.run o
      if a.link.fold.key = key ∧ circuitStep a.link.fold.circuit = .light ∧ WalkSucceeds ajtai a ∧
        ¬SameOpening a ∧ WalkExtracted ajtai a (Assumption1.lightExtract ajtai key c n o (tapes o))
        then (1:ℝ) else 0) ≤ ((q+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables := by
  apply le_trans _ (adaptive_public_and_rom_acceptance ajtai c bounded refresh)
  refine Finset.expect_le_expect fun o _ => ?_
  dsimp only
  split
  · next success =>
      obtain ⟨sameKey, light, wins, different, opened⟩ := success
      have ideal : (LightFork.game ajtai key).Succeeds o (c.run o) := by
        by_contra dead
        rw [light_extract_fallback_of_reject ajtai key c o (tapes o) dead] at opened
        exact different (fallback_same_opening ajtai opened)
      rw [← sameKey] at ideal
      rw [ite_eq_left ⟨light, wins, (light_game_iff ajtai (o,refresh) _ light).mp ideal⟩]
  · split <;> norm_num


section Rho

open Folding Folding.PiRLC.PaperForkAlgebra
open HyperNova.Construction2.BoundedDepthFolds (freshToLight)

private theorem equal_combination {R M : Type} (ring : CommutativeRingOps R) (module : ModuleOps R M)
    (ringLaws : CommutativeRingLaws ring) (laws : ModuleLaws ring module)
    {x y : R} (diff : UnitWitness ring (ring.sub x y)) (fresh running : M)
    (same : linearCombination ring module (Light.Rlc.pair x ring.one) (Light.Rlc.pair fresh running) =
      linearCombination ring module (Light.Rlc.pair y ring.one) (Light.Rlc.pair fresh running)) :
    fresh = module.zero := by
  have cancel := coordinateIsolation ring module ringLaws laws (Light.Rlc.pair x ring.one)
    (Light.Rlc.pair y ring.one) (Light.Rlc.pair fresh running) 0 (Light.Rlc.agree_pair x y ring.one)
  have hit : module.smul (ring.sub x y) fresh = module.zero := by
    rw [same] at cancel
    exact cancel.symm.trans (laws.add_neg _)
  exact (inverseActionCancellation ring module laws _ diff fresh).symm.trans ((congrArg _ hit).trans (laws.smul_zero _))

noncomputable def rhoAddress (a : WalkAttempt width fits) : RomModel.LightPoint width fits :=
  Test.point (freshToLight a.link.fold.fresh) (LightSchedule.messages (LightFork.proofOf a.link.fold.proof)) (.rho LightFork.first)

noncomputable def rhoAt (o : LightFork.Oracle width fits) (a : WalkAttempt width fits) :=
  Fork.readRho (o (rhoAddress a))

def ZeroFresh (a : WalkAttempt width fits) : Prop :=
  a.link.fold.fresh.commitments ⟨0, by decide⟩ = (lightExtraction ajtai).commitmentModule.zero ∧
  a.link.fold.fresh.publicInputs ⟨0, by decide⟩ = (lightExtraction ajtai).publicInputModule.zero

private theorem accepted_images {key : CircuitKey width fits} {o : LightFork.Oracle width fits}
    {a : WalkAttempt width fits} (wins : (LightFork.game ajtai key).Succeeds o a) :
    let laws := lightExtraction ajtai
    let r := Light.Rlc.pair (rhoAt o a) laws.ring.one
    let fresh := a.link.fold.fresh
    let start := a.link.start.1
    (semantics ajtai).commit a.witness = linearCombination laws.ring laws.commitmentModule r
        (Light.Rlc.pair (fresh.commitments ⟨0, by decide⟩) start.commitment) ∧
      (semantics ajtai).projectPublicInput a.witness = linearCombination laws.ring laws.publicInputModule r
        (Light.Rlc.pair (fresh.publicInputs ⟨0, by decide⟩) start.publicInput) := by
  have opens := (LightFork.succeeds_holds ajtai wins).2.2.1
  exact ⟨opens.1.trans ((lightExtraction ajtai).combineCommitment_eq _ _),
    opens.2.1.trans ((lightExtraction ajtai).combinePublicInput_eq _ _)⟩

def outputImages (a : WalkAttempt width fits) :=
  ((semantics ajtai).commit a.witness, (semantics ajtai).projectPublicInput a.witness)

theorem same_inputs_images_rho {key otherKey : CircuitKey width fits} {left right : LightFork.Oracle width fits}
    {ideal actual : WalkAttempt width fits} (first : (LightFork.game ajtai key).Succeeds left ideal)
    (second : (LightFork.game ajtai otherKey).Succeeds right actual)
    (running : ideal.link.fold.input = actual.link.fold.input) (fresh : ideal.link.fold.fresh = actual.link.fold.fresh)
    (images : outputImages ajtai ideal = outputImages ajtai actual) (nonzero : ¬ ZeroFresh ajtai actual) :
    LightFork.challenge left (freshToLight ideal.link.fold.fresh) (LightFork.proofOf ideal.link.fold.proof) =
      LightFork.challenge right (freshToLight actual.link.fold.fresh) (LightFork.proofOf actual.link.fold.proof) := by
  by_contra diff
  let laws := lightExtraction ajtai
  have x := accepted_images ajtai first
  have y := accepted_images ajtai second
  dsimp only at x y
  have starts : ideal.link.start.1 = actual.link.start.1 := first.2.2.1.symm.trans (running.trans second.2.2.1)
  have commits := x.1.symm.trans ((congrArg Prod.fst images).trans y.1)
  have projections := x.2.symm.trans ((congrArg Prod.snd images).trans y.2)
  let r := rhoAt left ideal
  change linearCombination _ _ (Light.Rlc.pair r _) _ = _ at commits projections
  rw [fresh, starts] at commits projections
  have unit := LightFork.strongSet.differenceUnit (Fork.readRho_valid _) (Fork.readRho_valid _) diff
  apply nonzero
  exact ⟨equal_combination laws.ring laws.commitmentModule laws.ringLaws laws.commitmentLaws unit _ _ commits,
    equal_combination laws.ring laws.publicInputModule laws.ringLaws laws.publicInputLaws unit _ _ projections⟩

theorem fixed_output_simulation_le (actual : WalkAttempt width fits)
    (light : circuitStep actual.link.fold.circuit = .light) (accepted : WalkSucceeds ajtai actual)
    (nonzero : ¬ ZeroFresh ajtai actual) (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    {q : Nat} (bounded : c.QueryBound q) :
    (𝔼 o : LightFork.Oracle width fits, let ideal := c.run o
      if (LightFork.game ajtai key).Succeeds o ideal ∧ SameInputs ideal actual ∧
        outputImages ajtai ideal = outputImages ajtai actual then (1 : ℝ) else 0) ≤
      (q + 1) * Fork.sampleError := by
  let address := LightReverseClock.target (LightFork.game ajtai key)
  let word := Fidelity.spongeOracle (address actual)
  let bad := fun (_ : RomModel.LightPoint width fits) (_ : LightFork.Oracle width fits) =>
    {v : Test.Answer | Fork.scalar v = Fork.scalar word}
  have boundedHit := pinned_le bad (fun _ _ _ => rfl) Fork.sampleError (fun _ _ => Fork.fiber_mass_le _)
    Fork.sampleError_nonnegative bounded address
  have deployed := light_succeeds_deployed ajtai actual light accepted
  apply le_trans _ boundedHit
  refine Finset.expect_le_expect fun o _ => ?_
  dsimp only
  split
  · next lifts =>
      obtain ⟨acceptedIdeal, inputs, images⟩ := lifts
      have equal := same_inputs_images_rho ajtai acceptedIdeal deployed inputs.running inputs.fresh images nonzero
      have hit : o (address (c.run o)) ∈ bad (address (c.run o)) o :=
        (Fork.readRho_eq_iff _ _).mp equal
      rw [ite_eq_left hit]
  · split <;> norm_num

set_option maxRecDepth 2048 in -- fixed-size: five-field-word PiRLC draw and ring degree 64
theorem fixed_output_budget {q : Nat} (cost : q ≤ 2^128) :
    ((q : ℝ) + 1) * Fork.sampleError < 1 / (2 : ℝ)^20 := by
  have calls : (q : ℝ) ≤ (2 : ℝ)^128 := by exact_mod_cast cost
  have card : Folding.Nifs.NonInteractive.PiRlcSampler.scalarCount = 5^64 := rfl
  calc
    _ ≤ ((2 : ℝ)^128 + 1) * Fork.sampleError :=
      mul_le_mul_of_nonneg_right (by linarith) Fork.sampleError_nonnegative
    _ < ((2 : ℝ)^128 + 1) * (1 / (5 : ℝ)^64 + 1 / (2 : ℝ)^173) := by
      unfold Fork.sampleError
      rw [card]
      simp only [Nat.cast_pow, Nat.cast_ofNat]
      exact mul_lt_mul_of_pos_left
        (add_lt_add_of_le_of_lt le_rfl Folding.Nifs.NonInteractive.PiRlcSampler.distance_lt) (by positivity)
    _ < _ := by norm_num

theorem same_attempt_rho {key : CircuitKey width fits} {left right : LightFork.Oracle width fits}
    {a : WalkAttempt width fits} (first : (LightFork.game ajtai key).Succeeds left a)
    (second : (LightFork.game ajtai key).Succeeds right a) (nonzero : ¬ZeroFresh ajtai a) :
    LightFork.challenge left (freshToLight a.link.fold.fresh) (LightFork.proofOf a.link.fold.proof) =
      LightFork.challenge right (freshToLight a.link.fold.fresh) (LightFork.proofOf a.link.fold.proof) := by
  by_contra diff
  let laws := lightExtraction ajtai
  have x := accepted_images ajtai first
  have y := accepted_images ajtai second
  have unit := LightFork.strongSet.differenceUnit (Fork.readRho_valid _) (Fork.readRho_valid _) diff
  apply nonzero
  exact ⟨equal_combination laws.ring laws.commitmentModule laws.ringLaws laws.commitmentLaws unit _ _ (x.1.symm.trans y.1),
    equal_combination laws.ring laws.publicInputModule laws.ringLaws laws.publicInputLaws unit _ _ (x.2.symm.trans y.2)⟩


theorem nonzero_fork_cannot_share_verifier (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    (o fixed : LightFork.Oracle width fits) (retries : Fin (LightSchedule.schedule width fits).rhoCount → Test.Answer)
    (wins : Fork.Succeeds (LightFork.game ajtai key) c o)
    (fork : Fork.ForkValid (LightFork.game ajtai key) c o retries LightFork.first)
    (nonzero : ¬ZeroFresh ajtai (c.run o)) :
    let retry := Fork.forked (LightFork.game ajtai key) c o retries LightFork.first
    ¬ ((LightFork.game ajtai key).Succeeds fixed (c.run o) ∧ (LightFork.game ajtai key).Succeeds fixed (c.run retry)) := by
  dsimp only
  intro ⟨base, other⟩
  have same := LightFork.freshToLight_injective fork.identifies.1
  have second : ¬ZeroFresh ajtai (c.run (Fork.forked (LightFork.game ajtai key) c o retries LightFork.first)) := by
    simpa only [ZeroFresh, same] using nonzero
  exact valid_fork_cannot_keep_both_reads (LightFork.game ajtai key) c o fixed retries LightFork.first fork
    ⟨same_attempt_rho ajtai wins base nonzero, same_attempt_rho ajtai fork.succeeds other second⟩

private theorem light_of_game (key : CircuitKey width fits) {a : WalkAttempt width fits}
    {o : LightFork.Oracle width fits} (ideal : (LightFork.game ajtai key).Succeeds o a) :
    circuitStep a.link.fold.circuit = .light := by
  have verified := (HyperNova.Construction2.BoundedDepth.accepts_iff _ _ _ _ _ _ _ _ _).mp ideal.2.2.2.1
  cases h : circuitStep a.link.fold.circuit with
  | light => rfl
  | refresh =>
      have rejected := verified.2.1
      change LightFork.folds ajtai o (circuitStep a.link.fold.circuit) _ _ _ _ = some _ at rejected
      rw [h] at rejected
      exact nomatch rejected

private theorem public_game_of_ideal (key : CircuitKey width fits) {a : WalkAttempt width fits}
    {o : LightFork.Oracle width fits} (ideal : (LightFork.game ajtai key).Succeeds o a)
    (publicOk : WalkSucceeds ajtai a) : (LightFork.game ajtai key).Succeeds Fidelity.spongeOracle a := by
  have eq : a.link.fold.key = key := ideal.1
  subst key
  exact (light_game_iff ajtai Fidelity.deployedOracle a (light_of_game ajtai _ ideal)).mpr
    ((RomWalk.succeeds_iff_walkSucceeds ajtai Fidelity.deployedOracle_deployed a).mpr publicOk)

theorem nonzero_fork_cannot_have_both_public_folds (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    (o : LightFork.Oracle width fits) (retries : Fin (LightSchedule.schedule width fits).rhoCount → Test.Answer)
    (wins : Fork.Succeeds (LightFork.game ajtai key) c o)
    (fork : Fork.ForkValid (LightFork.game ajtai key) c o retries LightFork.first)
    (nonzero : ¬ZeroFresh ajtai (c.run o)) :
    ¬ (WalkSucceeds ajtai (c.run o) ∧
      WalkSucceeds ajtai (c.run (Fork.forked (LightFork.game ajtai key) c o retries LightFork.first))) := by
  rintro ⟨base, retry⟩
  exact nonzero_fork_cannot_share_verifier ajtai key c o Fidelity.spongeOracle retries wins fork nonzero
    ⟨public_game_of_ideal ajtai key wins base, public_game_of_ideal ajtai key fork.succeeds retry⟩


private theorem map_recovered {R S T : Type} (ring : CommutativeRingOps R)
    (source : ModuleOps R S) (target : ModuleOps R T) (laws : ModuleLaws ring target)
    (f : S → T) (linear : PiRLC.PaperForkExtraction.LinearMapLaws source target f)
    (rho : R) (output fresh : S) (running : T)
    (image : f output = linearCombination ring target (Light.Rlc.pair rho ring.one) (Light.Rlc.pair (f fresh) running)) :
    f (source.sub output (source.smul rho fresh)) = running := by
  rw [linear.map_sub, linear.map_smul, image, Light.Rlc.linearCombination_pair, laws.one_smul, laws.add_zero]
  exact Light.Rlc.sub_add_cancel_left ring target laws _ _

noncomputable def runningFromFreshAt (a : WalkAttempt width fits) (word : Test.Answer)
    (fresh : Terminal.Witness (logicalWidth := width) (publicFits := fits)) :=
  let module := (lightExtraction ajtai).assignmentModule
  module.sub a.witness (module.smul (Fork.readRho word) fresh)

noncomputable def runningFromFresh (a : WalkAttempt width fits)
    (fresh : Terminal.Witness (logicalWidth := width) (publicFits := fits)) :=
  runningFromFreshAt ajtai a (Fidelity.spongeOracle (rhoAddress a)) fresh

theorem peeled_opening {key : CircuitKey width fits} {o : LightFork.Oracle width fits}
    {a : WalkAttempt width fits} (won : (LightFork.game ajtai key).Succeeds o a)
    (fresh : Terminal.Witness (logicalWidth := width) (publicFits := fits))
    (opens : (semantics ajtai).commit fresh = a.link.fold.fresh.commitments ⟨0,by decide⟩)
    (short : (semantics ajtai).normBounded 2 fresh) :
    let prior := runningFromFreshAt ajtai a (o (rhoAddress a)) fresh
    (semantics ajtai).commit prior = a.link.start.1.commitment ∧
      (semantics ajtai).normBounded (a.bound + 128) prior := by
  let laws := lightExtraction ajtai
  obtain ⟨image,_⟩ := accepted_images ajtai won
  rw [← opens] at image
  exact ⟨map_recovered laws.ring laws.assignmentModule laws.commitmentModule laws.commitmentLaws _
    laws.commitMap (rhoAt o a) _ _ _ image,
    (lightExtractionNormLaw ajtai).sub_bound a.bound (rhoAt o a) a.witness fresh (Fork.readRho_valid _)
      (LightFork.succeeds_holds ajtai won).2.2.1.2.2 short⟩

theorem straight_line_light_iff (a : WalkAttempt width fits)
    (fresh : Terminal.Witness (logicalWidth := width) (publicFits := fits))
    (light : circuitStep a.link.fold.circuit = .light) (accepted : WalkSucceeds ajtai a) :
    WalkExtracted ajtai a (runningFromFresh ajtai a fresh, fresh) ↔
      IvcWalk.FreshHolds ajtai a.link.fold.key a.link.fold.fresh fresh ∧
      (semantics ajtai).evaluations (a.link.fold.key.system ajtai) (runningFromFresh ajtai a fresh)
        a.link.fold.input.point = #[a.link.fold.input.evaluations] := by
  constructor
  · intro opens
    exact ⟨opens.2, opens.1.2.2⟩
  rintro ⟨valid, evaluations⟩
  let laws := lightExtraction ajtai
  let rho := rhoAt Fidelity.spongeOracle a
  have verified := light_succeeds_deployed ajtai a light accepted
  have peeled := peeled_opening ajtai verified fresh valid.1.1 valid.1.2.2
  have eq : a.link.fold.input = a.link.start.1 := accepted.2.1
  have project := (accepted_images ajtai verified).2
  have pFresh : (semantics ajtai).projectPublicInput fresh = a.link.fold.fresh.publicInputs ⟨0,by decide⟩ := valid.1.2.1
  rw [← eq, ← pFresh] at project
  refine ⟨⟨⟨peeled.1.trans (congrArg (fun s => s.commitment) eq.symm),?_,?_⟩, trivial, evaluations⟩,valid⟩
  · exact map_recovered laws.ring laws.assignmentModule laws.publicInputModule laws.publicInputLaws _ laws.publicInputMap rho _ _ _ project
  · rw [light]
    exact peeled.2

private theorem image_from_pair {R A B : Type} (ring : CommutativeRingOps R)
    (source : ModuleOps R A) (target : ModuleOps R B) (ringLaws : CommutativeRingLaws ring)
    (laws : ModuleLaws ring target) (f : A → B) (linear : PiRLC.PaperForkExtraction.LinearMapLaws source target f)
    {r s : R} (u : UnitWitness ring (ring.sub r s)) (first second : A) (fresh running : B)
    (left : f first = linearCombination ring target (Light.Rlc.pair r ring.one) (Light.Rlc.pair fresh running))
    (right : f second = linearCombination ring target (Light.Rlc.pair s ring.one) (Light.Rlc.pair fresh running)) :
    f (source.smul u.inverse (source.sub first second)) = fresh := by
  rw [linear.map_smul, linear.map_sub, left, right,
    coordinateIsolation ring target ringLaws laws _ _ _ 0 (Light.Rlc.agree_pair r s ring.one)]
  exact inverseActionCancellation ring target laws _ u fresh

noncomputable def freshFromWords (actual ideal : WalkAttempt width fits) (u v : Test.Answer)
    (changed : Fork.readRho u ≠ Fork.readRho v) :=
  let laws := lightExtraction ajtai
  let unit := LightFork.strongSet.differenceUnit (Fork.readRho_valid u) (Fork.readRho_valid v) changed
  laws.assignmentModule.smul unit.inverse (laws.assignmentModule.sub actual.witness ideal.witness)

noncomputable def freshFromPair (actual ideal : WalkAttempt width fits) (o : LightFork.Oracle width fits)
    (changed : rhoAt Fidelity.spongeOracle actual ≠ rhoAt o ideal) :=
  freshFromWords ajtai actual ideal (Fidelity.spongeOracle (rhoAddress actual)) (o (rhoAddress ideal)) changed

theorem freshFromPair_of_common_running (a b : WalkAttempt width fits) (o : LightFork.Oracle width fits)
    (changed : rhoAt Fidelity.spongeOracle a ≠ rhoAt o b)
    (z : Terminal.Witness (logicalWidth := width) (publicFits := fits))
    (common : runningFromFresh ajtai a z = runningFromFreshAt ajtai b (o (rhoAddress b)) z) :
    freshFromPair ajtai a b o changed = z := by
  let laws := lightExtraction ajtai
  let old := runningFromFresh ajtai a z
  have restore (w : WalkAttempt width fits) (word : Test.Answer) :
      w.witness = linearCombination laws.ring laws.assignmentModule
        (Light.Rlc.pair (Fork.readRho word) laws.ring.one) (Light.Rlc.pair z (runningFromFreshAt ajtai w word z)) := by
    rw [Light.Rlc.linearCombination_pair, laws.assignmentLaws.one_smul, laws.assignmentLaws.add_zero]
    funext i
    change w.witness i = _ + (w.witness i + -_)
    abel
  have left := restore a (Fidelity.spongeOracle (rhoAddress a))
  have right := restore b (o (rhoAddress b))
  rw [← common] at right
  let unit := LightFork.strongSet.differenceUnit (Fork.readRho_valid _) (Fork.readRho_valid _) changed
  exact image_from_pair laws.ring laws.assignmentModule laws.assignmentModule laws.ringLaws laws.assignmentLaws
    id ⟨fun _ _ => rfl, fun _ _ => rfl⟩ unit a.witness b.witness z old left right

theorem pair_extract_iff (actual ideal : WalkAttempt width fits) (o : LightFork.Oracle width fits)
    (changed : rhoAt Fidelity.spongeOracle actual ≠ rhoAt o ideal)
    (light : circuitStep actual.link.fold.circuit = .light) (accepted : WalkSucceeds ajtai actual)
    (other : (LightFork.game ajtai ideal.link.fold.key).Succeeds o ideal)
    (running : ideal.link.fold.input = actual.link.fold.input) (sameFresh : ideal.link.fold.fresh = actual.link.fold.fresh) :
    let z := freshFromPair ajtai actual ideal o changed
    let old := runningFromFresh ajtai actual z
    WalkExtracted ajtai actual (old, z) ↔
      (semantics ajtai).normBounded productionGlobalParams.b z ∧
      (semantics ajtai).ccsSatisfied (freshStatement actual.link.fold.key.relation actual.link.fold.fresh).constraintSystem z ∧
      (semantics ajtai).evaluations (actual.link.fold.key.system ajtai) old actual.link.fold.input.point =
        #[actual.link.fold.input.evaluations] := by
  intro z old
  have dep := (light_game_iff ajtai Fidelity.deployedOracle actual light).mpr
    ((RomWalk.succeeds_iff_walkSucceeds ajtai Fidelity.deployedOracle_deployed actual).mpr accepted)
  have x := accepted_images ajtai dep
  have y := accepted_images ajtai other
  dsimp only at x y
  let r := rhoAt Fidelity.spongeOracle actual
  let s := rhoAt o ideal
  change _ = linearCombination _ _ (Light.Rlc.pair s _) _ ∧ _ = linearCombination _ _ (Light.Rlc.pair s _) _ at y
  have origins : ideal.link.start.1 = actual.link.start.1 := other.2.2.1.symm.trans (running.trans accepted.2.1)
  rw [sameFresh, origins] at y
  let laws := lightExtraction ajtai
  let u := LightFork.strongSet.differenceUnit (Fork.readRho_valid _) (Fork.readRho_valid _) changed
  have cm := image_from_pair laws.ring laws.assignmentModule laws.commitmentModule laws.ringLaws laws.commitmentLaws
    _ laws.commitMap u actual.witness ideal.witness _ _ x.1 y.1
  have pubInput := image_from_pair laws.ring laws.assignmentModule laws.publicInputModule laws.ringLaws laws.publicInputLaws
    _ laws.publicInputMap u actual.witness ideal.witness _ _ x.2 y.2
  rw [straight_line_light_iff ajtai actual z light accepted]
  exact ⟨fun h => ⟨h.1.1.2.2, h.1.2, h.2⟩,
    fun ⟨norm, rows, evals⟩ => ⟨⟨⟨cm, pubInput, norm⟩, rows⟩, evals⟩⟩

end Rho

section JointHits

open HyperNova.Construction2.BoundedDepthFolds (freshToLight)

noncomputable def jointGame (key : CircuitKey width fits) :=
  {LightFork.game ajtai key with Succeeds := fun o a => (LightFork.game ajtai key).Succeeds o a ∧ WalkSucceeds ajtai a}

theorem joint_rho_fiber_le (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    (p : RomModel.LightPoint width fits) (o : LightFork.Oracle width fits) :
    mass (lineSet (fun x t => Fork.Hits (jointGame ajtai key) c LightFork.first x t ∧ ¬ZeroFresh ajtai (c.run t)) p o) ≤
      Fork.sampleError := by
  apply le_trans _ (Fork.fiber_mass_le (Fork.scalar (Fidelity.spongeOracle p)))
  apply mass_mono
  rintro v ⟨⟨⟨modeled, deployed⟩, site⟩, nonzero⟩
  have agree := same_attempt_rho ajtai modeled (public_game_of_ideal ajtai key modeled deployed) nonzero
  change Fork.readRho ((Function.update o p v) (Fork.rhoPoint (jointGame ajtai key) c LightFork.first
    (Function.update o p v))) = Fork.readRho (Fidelity.spongeOracle (Fork.rhoPoint (jointGame ajtai key) c
      LightFork.first (Function.update o p v))) at agree
  rw [site, Function.update_self] at agree
  exact (Fork.readRho_eq_iff _ _).mp agree

private noncomputable def contextOf (p : RomModel.LightPoint width fits) :
    Option ((LightSchedule.schedule width fits).Statement × (LightSchedule.schedule width fits).Messages 8) :=
  if present : ∃ sm : (LightSchedule.schedule width fits).Statement × (LightSchedule.schedule width fits).Messages 8,
      Test.point sm.1 sm.2 (.rho LightFork.first) = p then some present.choose else none

private theorem context_at (sm : (LightSchedule.schedule width fits).Statement ×
    (LightSchedule.schedule width fits).Messages 8) :
    contextOf (Test.point sm.1 sm.2 (.rho LightFork.first)) = some sm := by
  unfold contextOf
  split
  · next h =>
      obtain ⟨st, msg⟩ := Fork.rhoPoint_identifies LightFork.first h.choose_spec
      exact congrArg some (Prod.ext st msg)
  · next no => exact (no ⟨sm,rfl⟩).elim

private noncomputable def priorRounds (p : Option (RomModel.LightPoint width fits)) : List (RomModel.LightPoint width fits) := do
  let pt ← p.toList
  let (st,msg) ← (contextOf pt).toList
  (List.ofFn fun i : Fin cubeVariables => Test.point st msg (.round i))

private theorem priorRounds_at (key : CircuitKey width fits) (a : WalkAttempt width fits) :
    priorRounds (some (LightReverseClock.target (LightFork.game ajtai key) a)) = List.ofFn (roundSite ajtai a) := by
  let game := LightFork.game ajtai key
  let sm := (game.statement a, game.messages a)
  change priorRounds (some (Test.point sm.1 sm.2 (.rho LightFork.first))) = _
  simp only [priorRounds, context_at sm, Option.toList_some, List.bind_eq_flatMap,
    List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rfl

private theorem priorRounds_length (p : Option (RomModel.LightPoint width fits)) :
    (priorRounds p).length ≤ cubeVariables := by
  cases p with
  | none => simp [priorRounds]
  | some pt =>
    cases found : contextOf pt with
    | none => simp [priorRounds, found]
    | some sm => simp [priorRounds, found]

private def querySite {P A Out : Type} : Nat → OracleComp P A Out → OracleComp P A (Option P)
  | _, .done _ => .done none
  | 0, .query p _ => .done (some p)
  | i+1, .query p next => .query p fun v => querySite i (next v)

private theorem querySite_run {P A Out : Type} (o : P → A) (i : Nat) (c : OracleComp P A Out) :
    (querySite i c).run o = (c.queries o)[i]? := by
  induction i generalizing c with
  | zero => cases c <;> rfl
  | succ i ih => cases c with
    | done => rfl
    | query p next => exact ih (next (o p))

private theorem querySite_bound {P A Out : Type} (i : Nat) (c : OracleComp P A Out) :
    (querySite i c).QueryBound i := by
  induction i generalizing c with
  | zero => cases c <;> exact .done _ 0
  | succ i ih => cases c with
    | done => exact .done _ _
    | query p next => exact .query _ _ i fun v => ih (next v)


private theorem live_rounds (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    (p : RomModel.LightPoint width fits) (o : LightFork.Oracle width fits)
    (live : mass (lineSet (Fork.Hits (jointGame ajtai key) c LightFork.first) p o) ≠ 0) :
    ∃ a, LightReverseClock.target (LightFork.game ajtai key) a = p ∧
      ∀ i, matchesSponge (roundSite ajtai a i) (o (roundSite ajtai a i)) := by
  have witness : ∃ v, Fork.Hits (jointGame ajtai key) c LightFork.first p (Function.update o p v) := by
    by_contra! none
    exact live (Finset.expect_eq_zero fun v _ => ite_eq_right (none v))
  obtain ⟨v, ⟨first, actual⟩, eq⟩ := witness
  let a := c.run (Function.update o p v)
  have who : a.link.fold.key = key := first.1
  have site : LightReverseClock.target (LightFork.game ajtai key) a = p := eq
  refine ⟨a, site, fun i => ?_⟩
  have notPivot : roundSite ajtai a i ≠ p := by
    rw [← site]
    intro same
    have impossible := Test.eq_of_point_eq ((LightFork.game ajtai key).statement a) ((LightFork.game ajtai key).messages a)
      (challenge := .round i) (other := .rho LightFork.first) same rfl
    cases impossible
  have model : (LightFork.game ajtai a.link.fold.key).Succeeds (Function.update o p v) a := who ▸ first
  simpa only [Function.update_of_ne notPivot] using
    public_and_rom_match ajtai (light_of_game ajtai _ model) actual model i

private def liveQuery (hit : RomModel.LightPoint width fits → LightFork.Oracle width fits → Prop)
    {Out : Type} (c : OracleComp (RomModel.LightPoint width fits) Test.Answer Out) (i : Nat)
    (o : LightFork.Oracle width fits) : Prop :=
  ∃ p, (c.queries o)[i]? = some p ∧ mass (lineSet hit p o) ≠ 0

private theorem live_query_le (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits)) (i : Nat) :
    let game := jointGame ajtai key
    (𝔼 o, if liveQuery (Fork.Hits game c LightFork.first) (Fork.normalized game c) i o then (1:ℝ) else 0) ≤
      ((i+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables := by
  let g := jointGame ajtai key
  let atSite := querySite i (Fork.normalized g c)
  let checked := atSite.thenQueries priorRounds
  let good := matchesSponge (width := width) (fits := fits)
  have cost : checked.QueryBound (i+cubeVariables) := (querySite_bound i _).thenQueries priorRounds_length
  have small (pt : RomModel.LightPoint width fits) :
      (𝔼 v : Test.Answer, if good pt v then (1:ℝ) else 0) ≤ 1/(fieldModulus : ℝ)^2 := by
    simpa only [good, matchesSponge, decide_eq_true_eq] using (decode_hit (Test.decodeK (Sponge.slotOf 0) (Fidelity.spongeOracle pt))).le
  apply le_trans _ (DistinctHits.tail_le good _ (by positivity) small cost cubeVariables)
  refine Finset.expect_le_expect fun o _ => ?_
  split
  · next reached =>
      obtain ⟨p, atIndex, live⟩ := reached
      obtain ⟨a, rfl, matched⟩ := live_rounds ajtai key c p o live
      let image := (Finset.univ : Finset (Fin cubeVariables)).image (roundSite ajtai a)
      have inject : Function.Injective (roundSite ajtai a) :=
        round_site_injective ((LightFork.game ajtai a.link.fold.key).statement a) ((LightFork.game ajtai a.link.fold.key).messages a)
      have size : image.card = cubeVariables := (Finset.card_image_of_injective _ inject).trans (by simp)
      have sub : image ⊆ DistinctHits.successes good o ∅ checked := by
        intro p hp
        obtain ⟨j, _, rfl⟩ := Finset.mem_image.mp hp
        refine Finset.mem_filter.mpr ⟨Finset.mem_sdiff.mpr ⟨List.mem_toFinset.mpr ?_, by simp⟩,matched j⟩
        apply OracleComp.mem_queries_thenQueries
        change roundSite ajtai a j ∈ priorRounds ((querySite i (Fork.normalized g c)).run o)
        rw [querySite_run, atIndex, priorRounds_at]
        exact List.mem_ofFn.mpr ⟨j,rfl⟩
      rw [ite_eq_left (size ▸ Finset.card_le_card sub)]
  · split <;> norm_num


private theorem reachable_le_positions (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    {q : Nat} (bounded : c.QueryBound q) :
    let game := jointGame ajtai key
    let hit := Fork.Hits game c LightFork.first
    FreshQueries.reachableCount hit ≤ ∑ i : Fin (q+1),
      (𝔼 o, if liveQuery hit (Fork.normalized game c) i o then (1:ℝ) else 0) := by
  dsimp only
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_le_expect fun o _ => ?_
  let game := jointGame ajtai key
  let hit := Fork.Hits game c LightFork.first
  let checked := Fork.normalized game c
  let live := Finset.univ.filter fun p => mass (lineSet hit p o) ≠ 0
  let positions := Finset.univ.filter fun i : Fin (q+1) => liveQuery hit checked i o
  have cost : checked.QueryBound (q+1) := Fork.normalized_bound game c bounded
  have sub : live.image some ⊆ positions.image (fun i : Fin (q+1) => (checked.queries o)[i.val]?) := by
    intro x present
    obtain ⟨p, member, rfl⟩ := Finset.mem_image.mp present
    have nonzero := (Finset.mem_filter.mp member).2
    have read := queried_of_mass hit (Fork.hits_queried game c LightFork.first) p o nonzero
    obtain ⟨i, atIndex⟩ := List.mem_iff_getElem?.mp read
    have short : i < (checked.queries o).length := (List.getElem?_eq_some_iff.mp atIndex).choose
    let j : Fin (q+1) := ⟨i, short.trans_le (cost.queries_length_le o)⟩
    exact Finset.mem_image.mpr ⟨j,Finset.mem_filter.mpr ⟨Finset.mem_univ _, p, atIndex, nonzero⟩,atIndex⟩
  have count : live.card ≤ positions.card :=
    (Finset.card_image_of_injective live (Option.some_injective _)).ge.trans
      ((Finset.card_le_card sub).trans Finset.card_image_le)
  calc
    _ = ∑ p, if p ∈ live then (1:ℝ) else 0 := by
      refine Finset.sum_congr rfl fun p _ => ?_
      change (if mass (lineSet hit p o) = 0 then (0:ℝ) else 1) = _
      by_cases zero : mass (lineSet hit p o) = 0 <;> simp [live, zero]
    _ = (live.card : ℝ) := by simp
    _ ≤ (positions.card : ℝ) := by exact_mod_cast count
    _ = _ := by simp [positions, liveQuery, hit, checked, game]

theorem joint_reachable_le (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    {q : Nat} (bounded : c.QueryBound q) :
    FreshQueries.reachableCount (Fork.Hits (jointGame ajtai key) c LightFork.first) ≤
      ((q+cubeVariables+1).choose (cubeVariables+1) : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables := by
  apply le_trans (reachable_le_positions ajtai key c bounded)
  calc
    _ ≤ ∑ i : Fin (q+1), ((i.val+cubeVariables).choose cubeVariables : ℝ) *
        (1/(fieldModulus : ℝ)^2)^cubeVariables :=
      Finset.sum_le_sum fun i _ => live_query_le ajtai key c i.val
    _ = _ := by
      rw [← Finset.sum_mul]
      congr 1
      rw [Fin.sum_univ_eq_sum_range (fun j => ((j+cubeVariables).choose cubeVariables : ℝ)) (q+1)]
      exact_mod_cast Nat.sum_range_add_choose q cubeVariables


theorem joint_reachable_budget (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    {q : Nat} (bounded : c.QueryBound q) (cost : q ≤ 2^128) :
    FreshQueries.reachableCount (Fork.Hits (jointGame ajtai key) c LightFork.first) < 2^26 := by
  apply lt_of_le_of_lt (joint_reachable_le ajtai key c bounded)
  have priced := price (num := 2^26) (den := 1) (count := cubeVariables+1) (by decide) (by decide +kernel) cost
  rw [Nat.add_assoc]
  norm_num only [Nat.cast_one, div_one, Nat.cast_pow, Nat.cast_ofNat] at priced
  exact_mod_cast priced

theorem joint_reachable_half_budget (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    {q : Nat} (bounded : c.QueryBound q) (cost : q ≤ 2^127) :
    FreshQueries.reachableCount (Fork.Hits (jointGame ajtai key) c LightFork.first) < 1/8 := by
  apply lt_of_le_of_lt (joint_reachable_le ajtai key c bounded)
  simpa only [Nat.add_assoc, Nat.cast_ofNat, Nat.cast_one] using
    price (num := 1) (den := 8) (count := cubeVariables+1) (by decide) (by decide +kernel) cost


noncomputable def offPublicGame (key : CircuitKey width fits) :=
  {LightFork.game ajtai key with Succeeds := fun o a => (LightFork.game ajtai key).Succeeds o a ∧ ¬WalkSucceeds ajtai a}

theorem ideal_reachable_le (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    {q : Nat} (bounded : c.QueryBound q) :
    FreshQueries.reachableCount (Fork.Hits (LightFork.game ajtai key) c LightFork.first) ≤
      ((q+cubeVariables+1).choose (cubeVariables+1) : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables +
        FreshQueries.reachableCount (Fork.Hits (offPublicGame ajtai key) c LightFork.first) := by
  apply le_trans _ (add_le_add_left (joint_reachable_le ajtai key c bounded) _)
  unfold FreshQueries.reachableCount
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun o _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun p _ => ?_
  split
  · split <;> split <;> norm_num
  · next live =>
      have someValue : ∃ v, Fork.Hits (LightFork.game ajtai key) c LightFork.first p (Function.update o p v) := by
        by_contra! none
        exact live (Finset.expect_eq_zero fun v _ => ite_eq_right (none v))
      obtain ⟨v, ideal, eq⟩ := someValue
      by_cases publicOK : WalkSucceeds ajtai (c.run (Function.update o p v))
      · have hit : v ∈ lineSet (Fork.Hits (jointGame ajtai key) c LightFork.first) p o := ⟨⟨ideal,publicOK⟩,eq⟩
        rw [ite_eq_right (Fork.mass_ne_zero hit)]
        split <;> norm_num
      · have hit : v ∈ lineSet (Fork.Hits (offPublicGame ajtai key) c LightFork.first) p o := ⟨⟨ideal,publicOK⟩,eq⟩
        rw [ite_eq_right (Fork.mass_ne_zero hit)]
        split <;> norm_num

theorem accepted_public_fork_requires_off_public_hit (key : CircuitKey width fits)
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (WalkAttempt width fits))
    (o : LightFork.Oracle width fits) (retries : Fin (LightSchedule.schedule width fits).rhoCount → Test.Answer)
    (wins : Fork.Succeeds (LightFork.game ajtai key) c o)
    (fork : Fork.ForkValid (LightFork.game ajtai key) c o retries LightFork.first)
    (publicOK : WalkSucceeds ajtai (c.run o)) (nonzero : ¬ZeroFresh ajtai (c.run o)) :
    let p := Fork.rhoPoint (LightFork.game ajtai key) c LightFork.first o
    retries LightFork.first ∈ lineSet (Fork.Hits (offPublicGame ajtai key) c LightFork.first) p o :=
  ⟨⟨fork.succeeds, fun ok => nonzero_fork_cannot_have_both_public_folds ajtai key c o retries wins fork nonzero ⟨publicOK,ok⟩⟩,fork.1.2⟩

end JointHits


section Coupling

variable {Draw : Type} [Fintype Draw]
  (actual : Draw → Option (WalkAttempt width fits))
  (ideal : Draw → Option (RomModel.Oracle width fits × WalkAttempt width fits))
  (answer : Draw → IvcWalk.Answer width fits)

theorem public_failure_le :
    (𝔼 d, if ∃ a, actual d = some a ∧ WalkSucceeds ajtai a ∧ ¬WalkExtracted ajtai a (answer d)
      then (1:ℝ) else 0) ≤
    (𝔼 d, if ∃ a, actual d = some a ∧ WalkSucceeds ajtai a ∧ ¬WalkExtracted ajtai a (answer d) ∧
      ¬ ∃ r, ideal d = some r ∧ RomModel.Succeeds ajtai r ∧ SameInputs r.2 a then (1:ℝ) else 0) +
    (𝔼 d, if ∃ r, ideal d = some r ∧ RomModel.Succeeds ajtai r ∧ ¬RomModel.Extracted ajtai r (answer d)
      then (1:ℝ) else 0) := by
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun d _ => ?_
  split
  · next failed =>
      obtain ⟨a, selected, wins, miss⟩ := failed
      by_cases covered : ∃ r, ideal d = some r ∧ RomModel.Succeeds ajtai r ∧ SameInputs r.2 a
      · obtain ⟨⟨o,b⟩, chosen, modeled, targets⟩ := covered
        rw [ite_eq_left (show ∃ r, ideal d = some r ∧ RomModel.Succeeds ajtai r ∧
          ¬RomModel.Extracted ajtai r (answer d) from
          ⟨_, chosen, modeled, fun opens => miss (targets.extracted ajtai o _ opens)⟩)]
        split <;> norm_num
      · rw [ite_eq_left (show ∃ a, actual d = some a ∧ WalkSucceeds ajtai a ∧
          ¬WalkExtracted ajtai a (answer d) ∧
          ¬ ∃ r, ideal d = some r ∧ RomModel.Succeeds ajtai r ∧ SameInputs r.2 a from
          ⟨_, selected, wins, miss, covered⟩)]
        split <;> norm_num
  · split <;> split <;> norm_num

end Coupling


section Visits

open StepRelation TerminalBridge

variable {relation : ProductionKey.LogicalRelation width fits} (keys : Fin 2 → CircuitKey width fits)
  {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth width ≤ 2 ^ cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)

theorem selected_visit_and_rom_acceptance (keysShaped : ∀ k, (keys k).digest.length = 4) {q : Nat}
    (c : OracleComp (RomModel.LightPoint width fits) Test.Answer (IvcWalk.Visit width fits))
    (bounded : c.QueryBound q) (refresh : RefreshFork.Oracle width fits) :
    (𝔼 o : LightFork.Oracle width fits, if LightVisit.Light (c.run o) ∧
      IvcWalk.Relaxed ajtai keys (c.run o) ∧ ¬IvcWalk.WalkCollision ajtai keys exports (c.run o) ∧
      ∃ a, IvcWalk.attemptOf ajtai keys exports (c.run o) = some a ∧
        RomModel.Succeeds ajtai ((o,refresh),a) then (1:ℝ) else 0) ≤
      ((q+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables := by
  apply le_trans _ (selected_public_and_rom_acceptance ajtai c (IvcWalk.attemptOf ajtai keys exports)
    bounded refresh)
  refine Finset.expect_le_expect fun o _ => ?_
  split
  · next visited =>
      obtain ⟨light, relaxed, safe, a, selected, modeled⟩ := visited
      have circuit := ((LightVisit.step_light ajtai keys exports keysShaped _ light relaxed safe).1 a selected).1
      have wins := IvcWalk.attempt_succeeds_of_relaxed ajtai keys exports keysShaped _ relaxed safe selected
      rw [ite_eq_left ⟨a, selected, by rw [circuit]; rfl, wins, modeled⟩]
  · split <;> norm_num



abbrev FreshWitness (width : Nat) (fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth width) :=
  Terminal.Witness (logicalWidth := width) (publicFits := fits)

noncomputable def witnessAnswer (v : IvcWalk.Visit width fits) (w : FreshWitness width fits) : IvcWalk.Answer width fits :=
  match IvcWalk.attemptOf ajtai keys exports v with
  | none => (w,w)
  | some a => (runningFromFresh ajtai a w,w)

noncomputable def witnessAnswers (v : IvcWalk.Visit width fits) : List (FreshWitness width fits) → List (IvcWalk.Answer width fits)
  | [] => []
  | w :: tail =>
      let z := witnessAnswer ajtai keys exports v w
      z :: witnessAnswers (IvcWalk.back ajtai keys exports v z) tail

private theorem witnessAnswers_length (v : IvcWalk.Visit width fits) (tape : List (FreshWitness width fits)) :
    (witnessAnswers ajtai keys exports v tape).length = tape.length := by
  induction tape generalizing v with
  | nil => rfl
  | cons _ _ ih => simp [witnessAnswers, ih]

def WitnessChecks (a : WalkAttempt width fits) (w : FreshWitness width fits) : Prop :=
  IvcWalk.FreshHolds ajtai a.link.fold.key a.link.fold.fresh w ∧
    (semantics ajtai).evaluations (a.link.fold.key.system ajtai) (runningFromFresh ajtai a w)
      a.link.fold.input.point = #[a.link.fold.input.evaluations]

noncomputable def WitnessChecksFrom (v : IvcWalk.Visit width fits) : List (FreshWitness width fits) → Prop
  | [] => True
  | w :: tail =>
      (∀ a, IvcWalk.attemptOf ajtai keys exports v = some a → circuitStep a.link.fold.circuit = .light ∧ WitnessChecks ajtai a w) ∧
        WitnessChecksFrom (IvcWalk.back ajtai keys exports v (witnessAnswer ajtai keys exports v w)) tail

private theorem checked_witness_rows (v : IvcWalk.Visit width fits) (tape : List (FreshWitness width fits))
    (checked : WitnessChecksFrom ajtai keys exports v tape) :
    let answers := witnessAnswers ajtai keys exports v tape
    ∀ j < answers.length, ¬ HyperNova.ReverseStages.StageFails (IvcWalk.attemptOf ajtai keys exports)
      (IvcWalk.back ajtai keys exports) (WalkSucceeds ajtai) (WalkExtracted ajtai) v answers j := by
  induction tape generalizing v with
  | nil => simp [witnessAnswers]
  | cons w tail ih =>
    dsimp only
    intro j inside
    cases j with
    | zero =>
      rintro ⟨a,z,found,given,wins,failed⟩
      change IvcWalk.attemptOf ajtai keys exports v = some a at found
      have good := checked.1 a found
      have same : z = (runningFromFresh ajtai a w,w) := by
        change some (witnessAnswer ajtai keys exports v w) = some z at given
        simpa [witnessAnswer, found] using (Option.some.inj given).symm
      rw [same] at failed
      exact failed ((straight_line_light_iff ajtai a w good.1 wins).mpr good.2)
    | succ k =>
      change ¬ HyperNova.ReverseStages.StageFails _ _ _ _ _ (_ :: _) (k+1)
      rw [HyperNova.ReverseStages.stageFails_cons]
      exact ih _ checked.2 k (by simpa [witnessAnswers] using inside)

theorem checked_light_trail (keysShaped : ∀ k, (keys k).digest.length = 4)
    (control : AppState → AppWitness → Fin 2) (out : IvcSecurity.Output width fits)
    (accepted : Terminal.HoldsFor ajtai keys step control out.1 out.2) (tape : List (FreshWitness width fits))
    (depth : out.1.iteration ≤ tape.length + 1) (checked : WitnessChecksFrom ajtai keys exports (IvcWalk.initial out) tape) :
    IvcWalk.Leads exports.program out.1 (IvcWalk.trail ajtai keys exports (IvcWalk.initial out)
      (witnessAnswers ajtai keys exports (IvcWalk.initial out) tape)) ∨
      ∃ j ≤ tape.length, j < out.1.iteration ∧ IvcWalk.WalkCollision ajtai keys exports
        (HyperNova.ReverseStages.visitAfter (IvcWalk.back ajtai keys exports) (IvcWalk.initial out)
          ((witnessAnswers ajtai keys exports (IvcWalk.initial out) tape).take j)) := by
  let v := IvcWalk.initial out
  let answers := witnessAnswers ajtai keys exports v tape
  have len : answers.length = tape.length := witnessAnswers_length ajtai keys exports v tape
  apply or_iff_not_imp_right.mpr
  intro clear
  exact IvcWalk.walk_leads_at_base ajtai keys exports keysShaped answers v
    (IvcWalk.initial_relaxed ajtai keys control out accepted) (by change out.1.iteration ≤ answers.length + 1; rw [len]; exact depth)
    (fun j bound active collision => clear ⟨j, len ▸ bound, active, collision⟩)
    (checked_witness_rows ajtai keys exports v tape checked)

theorem checked_light_history (keysShaped : ∀ k, (keys k).digest.length = 4)
    (control : AppState → AppWitness → Fin 2) (out : IvcSecurity.Output width fits)
    (accepted : Terminal.HoldsFor ajtai keys step control out.1 out.2) (tape : List (FreshWitness width fits))
    (depth : out.1.iteration ≤ tape.length + 1) (checked : WitnessChecksFrom ajtai keys exports (IvcWalk.initial out) tape) :
    IvcWalk.Reaches exports.program out.1 ∨
      ∃ j ≤ tape.length, j < out.1.iteration ∧ IvcWalk.WalkCollision ajtai keys exports
        (HyperNova.ReverseStages.visitAfter (IvcWalk.back ajtai keys exports) (IvcWalk.initial out)
          ((witnessAnswers ajtai keys exports (IvcWalk.initial out) tape).take j)) := by
  apply (checked_light_trail ajtai keys exports keysShaped control out accepted tape depth checked).imp_left
  exact fun leads => IvcWalk.reaches_of_leads _ _ _ leads (IvcWalk.trail_lengths ajtai keys exports _ _)

open PublicReverseHistory PublicReverseProgram

variable {w tries : Nat} (seed : Seed w width fits)
  (tapes : Nat → Fin tries → RomModel.Oracle width fits) (eta : Nebula.EtaOracle.Oracle)

private def replayRead (p : LightReverseClock.Draw width fits tries) :=
  LightReverseProgram.tableRead tapes p.1 p.2

noncomputable def publicSample (d : Nat) (o : RomModel.Oracle width fits) :=
  (program ajtai keys exports seed d (fun _ => (none : LightReverseClock.TableId tries))).run
    (Joint.answers (fun p => (replayRead tapes p).run (RomModel.answers o)) eta)


private def foldedSeed := (Joint.leftProgram eta seed).map start

noncomputable def publicStage (dummy : WalkAttempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits) :=
  LightReverseProgram.stageAdversary ajtai (keys 0) tapes (foldedSeed seed eta)
    (fun _ => target ajtai keys exports) (fun _ => record) dummy d refresh

theorem publicStage_bound {q : Nat} (bounded : seed.QueryBound q) (dummy : WalkAttempt width fits)
    (d : Nat) (refresh : RefreshFork.Oracle width fits) :
    (publicStage ajtai keys exports seed tapes eta dummy d refresh).QueryBound (LightReverseClock.nestedFreshCap d tries q) :=
  LightReverseProgram.stageAdversary_bound ajtai (keys 0) tapes _ _ _ dummy d refresh ((Joint.left_bound bounded eta).map start)

private theorem sample_history (dummy : WalkAttempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    publicSample ajtai keys exports seed tapes eta d o =
      LightReverseProgram.historyValue ajtai (keys 0) dummy (fun r => (foldedSeed seed eta).run (RomModel.answers r))
        (fun _ => target ajtai keys exports) (fun _ => record) (fun j i => (tapes j i).1) d o := by
  unfold publicSample
  rw [history_value ajtai keys exports seed _ eta dummy]
  simp only [foldedSeed, OracleComp.run_map, Joint.left_run]
  rfl

theorem publicStage_run (dummy : WalkAttempt width fits) (d : Nat) (o : RomModel.Oracle width fits) :
    (publicStage ajtai keys exports seed tapes eta dummy d o.2).run o.1 =
      (target ajtai keys exports (publicSample ajtai keys exports seed tapes eta d o)).getD
        (LightReverseProgram.rejectingAttempt dummy) := by
  rw [publicStage, LightReverseProgram.stageAdversary, OracleComp.run_map, RomModel.run_restrictLight o,
    LightReverseProgram.primaryHistory_run ajtai (keys 0) tapes _ _ _ dummy, sample_history ajtai keys exports seed tapes eta dummy]

theorem selected_stage_answer (dummy : WalkAttempt width fits) (d : Nat) (o : RomModel.Oracle width fits)
    {a : WalkAttempt width fits} (active : target ajtai keys exports (publicSample ajtai keys exports seed tapes eta d o) = some a) :
    publicSample ajtai keys exports seed tapes eta (d+1) o =
      advance (publicSample ajtai keys exports seed tapes eta d o)
        (Assumption1.lightExtract ajtai (keys 0) (publicStage ajtai keys exports seed tapes eta dummy d o.2) tries o.1 (tapes d)) := by
  rw [sample_history ajtai keys exports seed tapes eta dummy d] at active
  rw [sample_history ajtai keys exports seed tapes eta dummy (d+1), sample_history ajtai keys exports seed tapes eta dummy d]
  exact LightReverseProgram.historyValue_extract ajtai (keys 0) tapes _ _ _ dummy a d o active


private theorem target_shape {s : NebulaSecurity.Sample w width fits} {a : WalkAttempt width fits}
    (chosen : target ajtai keys exports s = some a) :
    a.link.fold.key = keys 0 ∧ circuitStep a.link.fold.circuit = .light := by
  have shaped := (Option.filter_eq_some_iff.mp chosen).2
  have both : a.link.fold.circuit = 0 ∧ a.link.fold.key = keys 0 := of_decide_eq_true shaped
  exact ⟨both.2, by rw [both.1]; rfl⟩

theorem public_stage_loss_floor {q : Nat} (bounded : seed.QueryBound q)
    (dummy : WalkAttempt width fits) (d : Nat) (refresh : RefreshFork.Oracle width fits) :
    let s := fun (o : LightFork.Oracle width fits) j => publicSample ajtai keys exports seed tapes eta j (o,refresh)
    let n := LightReverseClock.nestedFreshCap d tries q
    (𝔼 o, if ∃ a, target ajtai keys exports (s o d) = some a ∧ WalkSucceeds ajtai a ∧ ¬SameOpening a then (1:ℝ) else 0) ≤
      (𝔼 o, if StageLoss ajtai keys exports (s o d) (s o (d+1)) then (1:ℝ) else 0) +
        ((n+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables := by
  intro s n
  let c := publicStage ajtai keys exports seed tapes eta dummy d refresh
  have small := adaptive_public_extraction ajtai (keys 0) c
    (publicStage_bound ajtai keys exports seed tapes eta bounded dummy d refresh) refresh (fun _ => tapes d)
  apply le_trans _ (add_le_add_right small _)
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun o _ => ?_
  dsimp only
  split
  · next hit =>
      obtain ⟨a, selected, actual, different⟩ := hit
      have shape := target_shape ajtai keys exports selected
      have produced : c.run o = a := by
        change (publicStage ajtai keys exports seed tapes eta dummy d (o,refresh).2).run (o,refresh).1 = a
        rw [publicStage_run]
        change (target ajtai keys exports (s o d)).getD _ = a
        rw [selected]; rfl
      let z := Assumption1.lightExtract ajtai (keys 0) c tries o (tapes d)
      have advanced : s o (d+1) = advance (s o d) z :=
        selected_stage_answer ajtai keys exports seed tapes eta dummy d (o,refresh) selected
      by_cases opens : WalkExtracted ajtai a z
      · have opened : (c.run o).link.fold.key = keys 0 ∧ circuitStep (c.run o).link.fold.circuit = .light ∧
            WalkSucceeds ajtai (c.run o) ∧ ¬SameOpening (c.run o) ∧ WalkExtracted ajtai (c.run o) z :=
          produced ▸ ⟨shape.1,shape.2,actual,different,opens⟩
        rw [ite_eq_left opened]
        split <;> norm_num
      · have loss : StageLoss ajtai keys exports (s o d) (s o (d+1)) := ⟨a,z,selected,advanced,actual,opens⟩
        rw [ite_eq_left loss]
        split <;> norm_num
  · split <;> split <;> norm_num

theorem clear_history_and_rom_acceptance (keysShaped : ∀ k, (keys k).digest.length = 4)
    {q : Nat} (bounded : seed.QueryBound q) (refresh : RefreshFork.Oracle width fits) (d : Nat) :
    let H := LightReverseClock.nestedFreshCap d tries q
    (𝔼 o : LightFork.Oracle width fits,
      let s := fun j => publicSample ajtai keys exports seed tapes eta j (o,refresh)
      let v := cursor ajtai keys exports (s d)
      if LightVisit.Light (s 0).2.1 ∧ IvcWalk.Relaxed ajtai keys (s 0).2.1 ∧
        Clear ajtai keys exports s d ∧ ¬IvcWalk.WalkCollision ajtai keys exports v ∧
        ∃ a, target ajtai keys exports (s d) = some a ∧ RomModel.Succeeds ajtai ((o,refresh),a)
        then (1:ℝ) else 0) ≤ ((H+cubeVariables).choose cubeVariables : ℝ) * (1/(fieldModulus : ℝ)^2)^cubeVariables := by
  dsimp only
  let source := fun _ : RomModel.Point width fits => (none : LightReverseClock.TableId tries)
  let raw := Joint.leftProgram eta (program ajtai keys exports seed d source)
  let replay := raw.interpret (replayRead tapes)
  let current := (RomModel.restrictLight refresh replay).map (cursor ajtai keys exports)
  have rawBound := Joint.left_bound (program_bound ajtai keys exports seed bounded d source) eta
  have unit (p : LightReverseClock.Draw width fits tries) : (replayRead tapes p).QueryBound 1 := by
    rcases p with ⟨_ | ⟨j,i⟩, p⟩
    · exact .query _ _ 0 fun _ => .done _ 0
    · exact .done _ 1
  have replayBound : replay.QueryBound (LightReverseClock.nestedFreshCap d tries q) := by
    simpa only [Nat.mul_one] using rawBound.interpret unit
  have cost := (RomModel.restrictLight_bound replayBound refresh).map (cursor ajtai keys exports)
  apply le_trans _ (selected_visit_and_rom_acceptance ajtai keys exports keysShaped current cost refresh)
  refine Finset.expect_le_expect fun o _ => ?_
  have value : current.run o = cursor ajtai keys exports (publicSample ajtai keys exports seed tapes eta d (o,refresh)) := by
    simp only [current, OracleComp.run_map, RomModel.run_restrictLight (o,refresh), replay,
      OracleComp.run_interpret, raw, Joint.left_run, publicSample, source]
  rw [value]
  split
  · next actual =>
      obtain ⟨light, relaxed, clear, safe, a, selected, modeled⟩ := actual
      let entries := fun p => (replayRead tapes p).run (RomModel.answers (o,refresh))
      have path := PublicReverseProgram.path ajtai keys exports seed entries eta source
      have initialEq := (path.initial_data 0).2.1
      change LightVisit.Light ((program ajtai keys exports seed 0 source).run (Joint.answers entries eta)).2.1 at light
      change IvcWalk.Relaxed ajtai keys ((program ajtai keys exports seed 0 source).run (Joint.answers entries eta)).2.1 at relaxed
      rw [initialEq] at light relaxed
      obtain ⟨live, held, _⟩ := path.clear_cursor ajtai keys exports keysShaped light relaxed d clear
      have actualTarget := lightAttempt_of_safe ajtai keys exports keysShaped _ live held safe
      exact le_of_eq (ite_eq_left (show LightVisit.Light _ ∧ IvcWalk.Relaxed ajtai keys _ ∧
        ¬IvcWalk.WalkCollision ajtai keys exports _ ∧ ∃ b, IvcWalk.attemptOf ajtai keys exports _ = some b ∧
          RomModel.Succeeds ajtai ((o,refresh),b) from
        ⟨live, held, safe, a, actualTarget.symm.trans selected, modeled⟩)).symm
  · split <;> norm_num

end Visits

end NightstreamFPrime.Export.BoundedDepth.PublicFoldOracle
