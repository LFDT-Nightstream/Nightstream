import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Path

/-! # Retry exhaustion for a fixed file under raw fold challenge replies -/

namespace ProtogaLattice.Exec.IVC.HistoryRawRetry

open AdaptiveFoldGame HistoryFoldFork HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryRawPath HistoryByteSubmission
  HistoryCausalFile HistoryJointOracle HistoryPathFeed HistoryAddressResume HistoryCheckpointBytes InteractiveGame OracleComp OracleSpec
open Finset Fintype
open scoped BigOperators

local notation "Q" => Params.v1Modulus
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths
set_option maxRecDepth 5000

theorem tuple_injective : Function.Injective (stackTuple (q := Q) (r := 2) (N := 64) (ℓ₀ := 6) (ℓ₁ := 19) (ℓ₂ := 3)) := by
  rintro ⟨_,_,_,_,_,_,_,_,_⟩ ⟨_,_,_,_,_,_,_,_,_⟩ h
  simpa only [stackTuple,Prod.mk.injEq,RqC.toRq_injective.eq_iff,StackChallenges.mk.injEq,and_assoc] using h

variable (a : Application) (seed : List UInt8) (f : File a seed) (b : Blocks)

noncomputable def replyOracle (y : Path) := HistoryRawPath.oracle a seed f y.1.1 (liftWords b y)
noncomputable def hash (y : Path) := LaneReplyFork.withOracle (a.lane seed).xof (replyOracle a seed f b y)

theorem challenges (y : ↥paths) :
    laneChallenges (hash a seed f b y.val) (fileStatement a seed f) f.proof =
      laneChallenges (pathHash a seed f y.val) (fileStatement a seed f) f.proof := by
  apply tuple_injective
  exact ((realized a seed f (frontOf y).val (liftWords b y.val)).1.trans (lift_path b y)).trans
    (realizes a seed f y.val y.property).symm

theorem check_fixed (y : ↥paths) (w : HistoryCheckpointGame.W a seed) :
    checkedUnder a seed (hash a seed f b y.val) f w ↔ verifierAt a seed f y.val w := by
  exact ((decision_iff a seed f w _).symm.trans (by rw [challenges a seed f b y])).trans
    (decision_iff a seed f w (pathHash a seed f y.val))

variable (A : Submitter a seed)

noncomputable def witness (y : Path) : HistoryCheckpointGame.W a seed :=
  evalWithAnswerFn (answer (replyOracle a seed f b y)) (witnessProgram a seed A)

noncomputable def plan : Plan a seed := fun f => strategy a seed f (witness a seed f b A)

open Classical in
noncomputable def rawMatch (z : FrontSample × RingTape) : Bool :=
  (evalWithAnswerFn (answer (HistoryRawPath.oracle a seed f z.1.val z.2)) (checked a seed A)).any
    (fun row => decide (HistoryAdaptiveFork.checkpoint a seed row.1 = HistoryAdaptiveFork.checkpoint a seed f ∧ row.1.running = f.running))

noncomputable def replayMatches (y : ↥paths) : Bool :=
  rawMatch a seed f A (tapeEmbedding (b,y))

theorem passes (cap : f.folds < 64) (y : ↥paths) (hit : replayMatches a seed f b A y = true) :
    Retry.acceptsPath a seed f (plan a seed b A f) y = true := by
  classical
  let H := replyOracle a seed f b y.val
  cases raw : evalWithAnswerFn (answer H) (checked a seed A) with
  | none =>
    change (evalWithAnswerFn (answer H) (checked a seed A)).any _ = true at hit
    rw [raw] at hit
    contradiction
  | some row =>
    change (evalWithAnswerFn (answer H) (checked a seed A)).any _ = true at hit
    rw [raw,Option.any_some,decide_eq_true_eq] at hit
    obtain ⟨got,ok⟩ := (returned a seed H A row).mp raw
    have good := (same_verification a seed f hit.1.symm cap _ row.2 ok).resolve_right (fun neq => neq.1 hit.2.symm)
    have w : witness a seed f b A y.val = row.2 := by
      change evalWithAnswerFn (answer H) (witnessProgram a seed A) = _
      simp only [witnessProgram,evalWithAnswerFn_map,got,Option.map_some,Option.getD_some]
    have checkedFile := (check_fixed a seed f b y row.2).1 good
    rw [← w] at checkedFile
    have pass := (HistoryCausalFile.accepts_iff a seed f (witness a seed f b A) y.val y.property).1 checkedFile
    exact decide_eq_true pass.2

noncomputable def mass (slack : ℕ) : ℝ := 𝔼 bits, if replayMatches a seed f b A (Retry.draw slack bits) then 1 else 0

theorem mass_le (cap : f.folds < 64) (slack : ℕ) :
    mass a seed f b A slack ≤ 1 - Retry.rejects (Retry.acceptsPath a seed f (plan a seed b A f) ∘ Retry.draw slack) := by
  have sum : mass a seed f b A slack + Retry.rejects (Retry.acceptsPath a seed f (plan a seed b A f) ∘ Retry.draw slack) ≤ 1 := by
    unfold mass Retry.rejects
    rw [← expect_add_distrib,← Fintype.expect_const (ι := Retry.Bits slack) (1:ℝ)]
    apply expect_le_expect
    intro bits _
    cases yes : replayMatches a seed f b A (Retry.draw slack bits)
    · simp only [Bool.false_eq_true,ite_false,zero_add]; split <;> norm_num
    · simp [Function.comp_apply,passes a seed f b A cap _ yes]
  linarith

def blocksOf (t : RingTape) : Blocks := fun i => (HistoryFoldFork.wordEquiv.symm (t i)).elim Prod.fst (fun _ => ⟨0,by decide⟩)

theorem blocks_lift (y : Path) : blocksOf (liftWords b y) = b := by
  funext i
  simp [blocksOf,liftWords]

theorem match_lift (z : Blocks × ↥paths) :
    rawMatch a seed f A (tapeEmbedding z) = replayMatches a seed f z.1 A z.2 := rfl

noncomputable def exhausted (slack n : ℕ) (z : FrontSample × RingTape) (rs : Retry.Tape (Retry.Bits slack) n) : Bool :=
  rawMatch a seed f A z && (Retry.search
    (Retry.acceptsPath a seed f (plan a seed (blocksOf z.2) A f) ∘ Retry.draw slack) n rs).1.isNone

theorem search_empty {B : Type} [Fintype B] [Nonempty B] (test : B → Bool) (n : ℕ) :
    (𝔼 rs, if (Retry.search test n rs).1.isNone then (1:ℝ) else 0) = (Retry.rejects test)^n := by
  have eq := Retry.failure test (fun _ => false) n
  have zero : Retry.badMass test (fun _ => false) = 0 := by simp [Retry.badMass,Retry.miss]
  rw [zero,zero_mul,add_zero] at eq
  refine Eq.trans (expect_congr rfl ?_) eq
  intro rs _
  cases (Retry.search test n rs).1 <;> rfl

theorem complete_exhaustion (cap : f.folds < 64) (slack n : ℕ) :
    (𝔼 y : ↥paths, 𝔼 rs : Retry.Tape (Retry.Bits slack) n,
      if exhausted a seed f A slack n (tapeEmbedding (b,y)) rs then (1:ℝ) else 0) ≤ 1/((n:ℝ)+1) + 1/2^slack := by
  let check := Retry.acceptsPath a seed f (plan a seed b A f) ∘ Retry.draw slack
  let r := Retry.rejects check
  let t (y : ↥paths) : ℝ := if replayMatches a seed f b A y then 1 else 0
  have per (y : ↥paths) : (𝔼 rs : Retry.Tape (Retry.Bits slack) n,
      if exhausted a seed f A slack n (tapeEmbedding (b,y)) rs then (1:ℝ) else 0) = t y * r^n := by
    have undo : blocksOf (tapeEmbedding (b,y)).2 = b := blocks_lift b y.val
    cases yes : replayMatches a seed f b A y <;>
      simp only [exhausted,match_lift,undo,yes,Bool.false_and,Bool.true_and,Bool.false_eq_true,
        ite_false,ite_true,t,zero_mul,one_mul,Fintype.expect_const,search_empty]
    rfl
  simp_rw [per]
  rw [← expect_mul]
  have bias := sampleSet_bias paths_nonempty PathIndex.unrank slack t
    (fun y => by dsimp [t]; split <;> norm_num) (fun y => by dsimp [t]; split <;> norm_num)
  change |mass a seed f b A slack - (𝔼 y, t y)| ≤ _ at bias
  have succ : mass a seed f b A slack ≤ 1-r := mass_le a seed f b A cap slack
  have p0 : 0 ≤ mass a seed f b A slack := expect_nonneg fun _ _ => by split <;> norm_num
  have hi : r ≤ 1 := by linarith
  have lo : 0 ≤ r := expect_nonneg fun _ _ => by split <;> norm_num
  have p : (𝔼 y, t y) ≤ (1-r)+1/2^slack := by linarith [(abs_le.mp bias).1]
  calc
    _ ≤ ((1-r)+1/2^slack) * r^n := mul_le_mul_of_nonneg_right p (pow_nonneg lo _)
    _ ≤ _ := by
      rw [add_mul]
      exact add_le_add (weighted_exhaustion lo hi n) (mul_le_of_le_one_right (by positivity) (pow_le_one₀ lo hi))

open Classical in
theorem event_upper {U V : Type} [Fintype U] [Fintype V] (g : V → U) (event : U → Bool)
    {d : ℚ} (gap : |frequency (fun u => event u = true) - frequency ((fun u => event u = true) ∘ g)| < d) :
    (frequency (fun u => event u = true) : ℝ) ≤ (𝔼 v, if event (g v) then (1:ℝ) else 0) + (d : ℝ) := by
  classical
  have bound := (Rat.cast_lt (K := ℝ)).2 gap
  have eq : (frequency ((fun u => event u = true) ∘ g) : ℝ) = 𝔼 v, if event (g v) then (1:ℝ) else 0 := by
    simp only [frequency,Fintype.expect_eq_sum_div_card,Rat.cast_div,Rat.cast_natCast,sum_boole,Function.comp_def]
  rw [Rat.cast_abs,Rat.cast_sub,eq] at bound
  linarith only [(abs_lt.mp bound).2]

open Classical in
theorem average_raw_event {R : Type} [Fintype R] [Nonempty R] (test : FrontSample × RingTape → R → Bool)
    {bound : ℝ} (perBlock : ∀ b : Blocks, (𝔼 y : ↥paths, 𝔼 rs, if test (tapeEmbedding (b,y)) rs then (1:ℝ) else 0) ≤ bound) :
    (𝔼 rs, (frequency (fun z => test z rs = true) : ℝ)) ≤ bound + 1/2^169 := by
  classical
  let : Nonempty Blocks := ⟨fun _ => ⟨0,by decide⟩⟩
  let hit (z : Blocks × ↥paths) (rs : R) : ℝ :=
    if test (tapeEmbedding z) rs then 1 else 0
  have per (rs : R) :
      (frequency (fun z => test z rs = true) : ℝ) ≤ (𝔼 z, hit z rs) + 1/2^169 := by
    have upper := event_upper tapeEmbedding (fun z => test z rs)
      (raw_gap (fun z => test z rs = true))
    simpa only [Rat.cast_div,Rat.cast_pow,Rat.cast_one,Rat.cast_ofNat,hit] using upper
  refine (expect_le_expect fun rs _ => per rs).trans ?_
  rw [expect_add_distrib,Fintype.expect_const,expect_comm]
  refine add_le_add ?_ le_rfl
  rw [← univ_product_univ,expect_product]
  apply expect_le univ_nonempty
  intro b _
  exact perBlock b

open Classical in
theorem uniform_exhaustion (cap : f.folds < 64) (slack n : ℕ) :
    (𝔼 rs : Retry.Tape (Retry.Bits slack) n, (frequency (fun z => exhausted a seed f A slack n z rs = true) : ℝ)) ≤
       1/((n:ℝ)+1) + 1/2^slack + 1/2^169 := by
  exact average_raw_event _ fun b => complete_exhaustion a seed f b A cap slack n

end ProtogaLattice.Exec.IVC.HistoryRawRetry
