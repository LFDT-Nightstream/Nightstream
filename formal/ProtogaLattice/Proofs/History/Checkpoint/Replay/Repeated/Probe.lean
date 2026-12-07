import ProtogaLattice.Proofs.History.Checkpoint.Replay.Repeated.Opening
import ProtogaLattice.Proofs.History.Checkpoint.Selection.Application

/-! # Final challenges reachable by transcript-only replays of the deployed failed-row producer -/

namespace ProtogaLattice.Exec.IVC.CheckpointRepeatedProbe
open Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryByteSubmission
  HistoryAddressResume CheckpointSavedPair CheckpointSavedPrediction CheckpointFailedPrediction
  CheckpointPermutation CheckpointChosenApplication CheckpointHistoryReplay LaneCost HistoryChainSoundness
  CheckpointFinalBlock InteractiveGame OracleSpec OracleComp

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges stackPaths Params.nega64ChallengeSet PathIndex.unrank
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world
local notation "Row" => Submission k.app seed

def freeze (p : Block → Block) : QueryImpl Mixed (OracleComp HistoryAddressResume.Spec) where
  toFun
    | .inl q => liftM (HistoryAddressResume.Spec.query q)
    | .inr b => pure (p b)

theorem freeze_run {α : Type} (p : Block → Block) (A : OracleComp Mixed α) (H : CheckpointSupport.Oracle) :
    evalWithAnswerFn (HistoryAddressResume.answer H) (simulateQ (freeze p) A) =
      evalWithAnswerFn (mixedAnswers H p) A := by
  rw [evalWithAnswerFn_simulateQ]
  apply congrArg (fun impl => evalWithAnswerFn impl A)
  ext q
  cases q with
  | inl t => simp [freeze,mixedAnswers,HistoryAddressResume.answer]
  | inr b => rfl

private theorem drive_fixed (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (p : Block → Block)
    (H G : CheckpointSupport.Oracle) (d : ℕ) (stage : CheckpointReachedPair.Stage k)
    (t : CheckpointCheckedHistory.Coins limits tries d) (r : CheckpointSavedOpening.Frame k) :
    let C := CheckpointSavedOpening.drive k limits caps tries d stage t r
    evalWithAnswerFn (mixedAnswers H p) C = evalWithAnswerFn (mixedAnswers G p) C := by
  induction d generalizing stage r with
  | zero => rfl
  | succ d ih =>
    obtain ⟨b,rest⟩ := t
    simp only [CheckpointSavedOpening.drive,evalWithAnswerFn_bind,CheckpointReachedPath.embed_run]
    apply ih

variable (A : Raw) (v : Kind14Arguments.Arguments) (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
variable (bits : CheckpointCheckedSeeded.Coins limits tries)
local notation "B" => CheckpointChosenApplication.replay A v
local notation "F" => CheckpointFailedPrediction.producer k B limits caps tries bits

theorem fixed (p : Equiv.Perm Block) (H : CheckpointSupport.Oracle) :
    evalWithAnswerFn (HistoryAddressResume.answer H) (simulateQ (freeze p) F) = (raw k F).run p := by
  rw [freeze_run,raw_value,(mixed k.app seed p F).1]
  let stage := CheckpointClearHistory.start k (CheckpointClearFileProducer.producer k B)
  let G := Duplex.oracle ⟨p⟩ (tag k.app seed)
  have initial (J : CheckpointSupport.Oracle) :
      evalWithAnswerFn (mixedAnswers J p) stage =
        (InitialHistoryRecord.record ⟨k,CheckpointClearFileProducer.claim k (project v (A.run p))⟩).2 := by
    unfold stage CheckpointClearHistory.start CheckpointClearFileProducer.producer CheckpointChosenApplication.replay
    erw [evalWithAnswerFn_map (β := CheckpointReachedPair.State k),evalWithAnswerFn_map,evalWithAnswerFn_map]
    rw [show simulateQ direct (CheckpointPermutation.lift A) = CheckpointReachedPath.embed A from rfl,CheckpointReachedPath.embed_run]
  simp only [CheckpointFailedPrediction.producer,evalWithAnswerFn_map,CheckpointSavedOpening.run,evalWithAnswerFn_bind]
  rw [initial H,initial G,drive_fixed k limits caps tries p H G]

theorem pinned_challenge (r : Row) (returned : (raw k F).run pinned = some r)
    (inv : Invariant 64 (InitialHistoryRecord.record
      ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned).steps ≤ 64)
    (b : HistoryRawPath.Blocks) (y : ↥paths) (l : Leaf)
    (hit : CheckpointPathProbe.probe k.app seed (simulateQ (freeze pinned) F) b r.1 y = some l) :
    y.val.2.2.2 = (CheckpointFinalEntry.decode (finalWords (pinned (finalInput k.app seed r.1 pinned)))).toRq := by
  classical
  let H := HistoryRawRetry.replyOracle k.app seed r.1 b y.val
  have same := (fixed k A v limits caps tries bits pinned H).trans returned
  have pair := CheckpointPathProbe.checked k.app seed _ b r.1 y l hit
  have pass := of_decide_eq_true pair.1
  have bl := path_bounded k.app seed r.1 _ y.val y.property pass
  rw [←pair.2] at bl
  have good := (checked_return k B limits caps tries bits inv depth r returned).2
  change ((evalWithAnswerFn (HistoryAddressResume.answer H) (simulateQ (freeze pinned) F)).bind _) = some l at hit
  rw [show evalWithAnswerFn (HistoryAddressResume.answer H) (simulateQ (freeze pinned) F) = some r from same,
    Option.bind_some] at hit
  split at hit
  · cases Option.some.inj hit
    exact fixed_vector_challenge k _ _ bl good.2 rfl good.1
  · cases hit

open Finset Fintype HistoryFoldCollision
open scoped BigOperators Classical

set_option maxRecDepth 4000 in
private theorem final_atom (c : Math.NegaQ Params.v1Modulus 64) :
    (𝔼 y : ↥paths, if y.val.2.2.2 = c then (1:ℝ) else 0) ≤ 1/(5^64) := by
  let C := Params.nega64ChallengeSet.C
  let front := stackPaths fieldChallenges 6 25 3 ×ˢ C
  let slice := front ×ˢ C ×ˢ C ×ˢ ({c} : Finset _)
  have subset : (paths.filter (fun y => y.2.2.2 = c)) ⊆ slice := by
    intro y hy
    have pair : y ∈ paths ∧ y.2.2.2 = c := by simpa only [mem_filter] using hy
    obtain ⟨inside,eq⟩ := pair
    rw [PathIndex.path_set] at inside
    change y ∈ front ×ˢ C ×ˢ C ×ˢ C at inside
    simp only [mem_product] at inside
    exact mem_product.mpr ⟨inside.1,mem_product.mpr ⟨inside.2.1,mem_product.mpr ⟨inside.2.2.1,mem_singleton.mpr eq⟩⟩⟩
  have count := card_le_card subset
  have scale : (paths.filter (fun y => y.2.2.2 = c)).card * 5^64 ≤ paths.card := by
    apply (Nat.mul_le_mul_right _ count).trans_eq
    rw [PathIndex.path_set]
    change slice.card * 5^64 = (front ×ˢ C ×ˢ C ×ˢ C).card
    simp only [slice,card_product,card_singleton,mul_one,C,Cycle.count]
    ring
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole,RetryBlocks.selected_card paths (fun y => y.2.2.2 = c),Fintype.card_coe]
  have pos : 0 < (paths.card : ℝ) := by exact_mod_cast paths_nonempty.card_pos
  apply (div_le_div_iff₀ pos (by positivity)).mpr
  rw [one_mul]
  exact_mod_cast scale

set_option maxRecDepth 4000 in
theorem third_probe_miss (r : Row) (returned : (raw k F).run pinned = some r)
    (inv : Invariant 64 (InitialHistoryRecord.record
      ⟨k,CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned⟩))
    (depth : (CheckpointClearHistory.original k (CheckpointClearFileProducer.producer k B) pinned).steps ≤ 64)
    (b : HistoryRawPath.Blocks) (slack : ℕ) :
    1 - (1/(5^64) + 1/2^slack) ≤ Retry.rejects (CheckpointPredecessor.pathAccepts k.app seed
      (simulateQ (freeze pinned) F) b r.1 slack) := by
  let c := (CheckpointFinalEntry.decode (finalWords (pinned (finalInput k.app seed r.1 pinned)))).toRq
  let score := fun y : ↥paths => if y.val.2.2.2 = c then (1:ℝ) else 0
  have bias := sampleSet_bias paths_nonempty PathIndex.unrank slack score
    (fun y => by dsimp only [score]; split <;> norm_num) (fun y => by dsimp only [score]; split <;> norm_num)
  have per (coin : Retry.Bits slack) : 1 - score (Retry.draw slack coin) ≤
      (if CheckpointPredecessor.pathAccepts k.app seed (simulateQ (freeze pinned) F) b r.1 slack coin then (0:ℝ) else 1) := by
    unfold CheckpointPredecessor.pathAccepts
    cases hit : CheckpointPathProbe.probe k.app seed (simulateQ (freeze pinned) F) b r.1 (Retry.draw slack coin) with
    | none => simp only [Option.isSome_none,Bool.false_eq_true,ite_false,score]; split <;> norm_num
    | some l =>
      have eq := pinned_challenge k A v limits caps tries bits r returned inv depth b _ l hit
      simp only [Option.isSome_some,ite_true,score,show (Retry.draw slack coin).val.2.2.2 = c from eq,sub_self,le_refl]
  have avg := expect_le_expect (s := univ) (fun coin _ => per coin)
  rw [expect_sub_distrib,Fintype.expect_const] at avg
  change |(𝔼 coin : Retry.Bits slack, score (Retry.draw slack coin)) - (𝔼 y, score y)| ≤ 1/2^slack at bias
  have atom : (𝔼 y, score y) ≤ 1/(5^64) := final_atom c
  unfold Retry.rejects
  linarith [(abs_le.mp bias).2]


open CheckpointKernelCheck
open scoped Matrix

theorem fixed_third_kernel (f : File k.app seed) (l v : Leaf) (z : Math.NegaQ Params.v1Modulus 64)
    (bl : Bounded k.app seed f l) (bv : Bounded k.app seed f v) (live : f.fresh.1 ≠ 0)
    (distinct : v.1 ≠ l.1) (mem : z ∈ Params.nega64ChallengeSet.C) :
    kernel k.app seed (difference l v (z,l.2)) = false := by
  apply Bool.eq_false_iff.mpr
  intro got
  have win := (kernel_iff k.app seed _).mp got
  let M := k.lane.key.map RqC.toRq
  let d := (z-l.1) • (v.2-l.2)
  have vec : (fun j => (difference l v (z,l.2) j).toRq) = d := by
    funext j
    simp only [difference,RqC.toRq_ofRq,d,Pi.add_apply,Pi.smul_apply,Pi.sub_apply,smul_eq_mul]
    ring
  change Relations.IsMSISSolution _ M _ _ at win
  rw [vec] at win
  by_cases same : z = l.1
  · exact win.1 (by simp [d,same])
  have unit := Params.nega64ChallengeSet.isUnit_sub _ mem _ bl.1 same
  have slope := Params.nega64ChallengeSet.isUnit_sub _ bv.1 _ bl.1 distinct
  have img := win.2.1
  change M *ᵥ ((z-l.1) • (v.2-l.2)) = 0 at img
  rw [Matrix.mulVec_smul,Matrix.mulVec_sub,bv.2.1,bl.2.1,add_sub_add_left_eq_sub,←sub_smul] at img
  apply live
  funext j
  have hj := congrFun img j
  change (z-l.1)*((v.1-l.1)*(f.fresh.1 j).toRq) = 0 at hj
  have zero := unit.mul_right_inj.mp (hj.trans (mul_zero _).symm)
  exact RqC.toRq_injective ((slope.mul_right_inj.mp (zero.trans (mul_zero _).symm)).trans RqC.toRq_zero.symm)

theorem fixed_third_trial (r : Row) (returned : (raw k F).run pinned = some r)
    (l u : Leaf) (bl : Bounded k.app seed r.1 l) (bu : Bounded k.app seed r.1 u)
    (live : r.1.fresh.1 ≠ 0) (distinct : u.1 ≠ l.1) (saved : l.2 = fun j => (r.2 j).toRq)
    (b : HistoryRawPath.Blocks) (y : ↥paths) :
    CheckpointKernelRetry.trial k.app seed (simulateQ (freeze pinned) F) b r.1 l u y = none := by
  have same := (fixed k A v limits caps tries bits pinned (HistoryRawRetry.replyOracle k.app seed r.1 b y.val)).trans returned
  change ((evalWithAnswerFn _ (simulateQ (freeze pinned) F)).bind _) = none
  rw [same,Option.bind_some]
  change (if kernel k.app seed (difference l u (y.val.2.2.2,fun j => (r.2 j).toRq)) then _ else _) = _
  rw [←saved,fixed_third_kernel k r.1 l u _ bl bu live distinct (HistoryRawPath.parts y.val y.property).2.2.2.2]
  rfl

open CheckpointRepeatedOpening CheckpointRepeatedFork CheckpointBlockExposure CheckpointBlockFamily
  CheckpointBlockVisits CheckpointBlockVisit RoK.SelectedCheckpoint

theorem retry_then_frozen (r : Row) (returned : (raw k F).run pinned = some r) (x : Block)
    (s : Site Block (Option Row))
    (found : (locate x (forward (simulateQ (lower k.app seed) F)) []).run (RoK.PermQuery.answer pinned) = .found s)
    (first : compatible k x s.before pinned r) (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before)
    (old : RoK.Agrees pinned s.before) (fresh : x ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5)
    (n : ℕ) (xs : Retry.Tape (UnusedWords (key x s.before ⟨pinned,old⟩) s.before) n) (q : Equiv.Perm Block) (u : Row)
    (hit : CheckpointBlockChosen.attempt ⟨pinned,old⟩ fresh room (CheckpointRepeatedFork.read k x s.next s.before) n xs = some (q,u)) :
    let l := openingAt k x pinned r
    let v' := openingAt k x q u
    CheckpointRepeatedOpening.digestCollision k r u ∨
      ∀ (b : HistoryRawPath.Blocks) (y : ↥paths),
        CheckpointKernelRetry.trial k.app seed (simulateQ (freeze pinned) F) b r.1 l v' y = none := by
  intro l v'
  obtain ⟨_,other,_,_,diff⟩ := alternative k F pinned x s found old fresh room n xs q u hit
  rcases distinct_openings k pinned q x s.before r u first other unique diff with collision | ⟨_,_,bounded,_⟩
  · exact Or.inl collision
  · exact Or.inr (fixed_third_trial k A v limits caps tries bits r returned l v' first.2.2.1.2 bounded
      first.2.2.1.1 (fun eq => diff (RqC.toRq_injective eq)) rfl)

end ProtogaLattice.Exec.IVC.CheckpointRepeatedProbe
