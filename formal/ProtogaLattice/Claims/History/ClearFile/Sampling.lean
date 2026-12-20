import ProtogaLattice.Proofs.History.Checkpoint.Replay.CachedLoss
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Prefix

/-! # Fixed-permutation word sampling and average clear-file replay loss -/

namespace ProtogaLattice.Claims.ClearFile

open Exec.IVC AdaptiveFoldGame CheckpointBlockChosen CheckpointPermutation
  Protocols.IVC CheckpointChosenApplication CheckpointReachedPair CheckpointWordCredit
  CheckpointBlockVisit CheckpointSiteLaw CheckpointUniformWords Kind14Work
open scoped BigOperators

theorem replacement_preserves_prefix {h : CheckpointBlockVisits.History}
    (x : Block) (p : Completion h) (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Params.v1Modulus^5)
    (y : ↥(CheckpointBlockFamily.available (key x h p) h)) :
    RoK.Agrees (replacement x p y.val) h ∧
      replacement x p y.val x = CheckpointFinalBlock.withFinal (p.val x) y.val :=
  CheckpointUniformWords.preserved x p fresh room y

theorem uniform_word_transfer {α : Type} {h : CheckpointBlockVisits.History}
    (x : Block) (p : Completion h) (read : World → Option α)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    (slack : ℕ) (score : Option (Option (World × α)) → ℝ)
    (lo : ∀ v, 0 ≤ score v) (hi : ∀ v, score v ≤ 1) :
    |(𝔼 bits, score (proposal p fresh room read slack bits)) -
      (𝔼 y, score (probe x p read y))| ≤
      1/2^slack + h.length / (Params.v1Modulus:ℝ)^5 :=
  CheckpointUniformWords.transfer x p read fresh room slack score lo hi

theorem sampling_allowance (n : ℕ) (short : n ≤ 2^109) :
    448 * ((1:ℝ)/2^128 + n / (Params.v1Modulus:ℝ)^5) ≤ 1/2^119 :=
  CheckpointUniformWords.sampling_budget n short

attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable (w : ℕ) (k : LaneCost.KeyInput) (raw : Raw) (v : Kind14Arguments.Arguments)
  (d : ℕ) (bits : CheckpointCheckedHistory.Coins (fun _ => single) (fun _ => 7) d)

theorem capped_replay_trace :
    ((checkedTrace k (afterBatches w k raw v d bits)).trace
      (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤ w + d * (7*w) + 69615 :=
  Kind14Work.checked_prefix w k raw v d bits

theorem reached_sampling_error (work : w ≤ 2^100) (depth : d ≤ 64) (f : FoldClaim k.lane.types)
    (pending : CheckpointCheckedStage.fileOf k
      (stateAt k (afterBatches w k raw v d bits) CheckpointDeployedWorld.world).2 = some f)
    (accepted : f.Accepted k.lane.scheme (k.app.relation (List.ofFn k.seed))) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (finalAddress k f)
        (checkedTrace k (afterBatches w k raw v d bits)) []).run
        (RoK.PermQuery.answer CheckpointDeployedWorld.world) = .found s ∧
      ∃ (agree : RoK.Agrees CheckpointDeployedWorld.world s.before)
        (fresh : finalAddress k f ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
      448 * |openingCredit k f single s agree fresh room - uniformHit k f s agree| ≤ 1/2^119 :=
  Kind14Work.reached_credit w k raw v d bits work depth f pending accepted

theorem pending_replay_cutoff
    (path : CheckpointReplayGrowth.PendingPath k single w d (firstStage w k raw v) bits)
    (over : w < 2^d * min w (raw.trace CheckpointDeployedWorld.world).length)
    (f : FoldClaim k.lane.types)
    (pending : CheckpointCheckedStage.fileOf k
      (stateAt k (afterBatches w k raw v d bits) CheckpointDeployedWorld.world).2 = some f)
    (nonzero : f.fresh.1 ≠ 0) :
    CheckpointCheckedStage.loss k (afterBatches w k raw v d bits) single w 7 = 1 :=
  Kind14Work.cutoff_obstruction w k raw v d bits path over f pending nonzero

open CheckpointReplayCache CheckpointHistoryReplay CheckpointBlockWork

theorem cached_batch (stage : Stage k) (c : Limits) (L : ℕ) (p : World) (n : ℕ)
    (t : AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile.Retry.Tape c.Tape n) :
    stateAt k (CheckpointReplayCache.advance k stage c L n t) p =
      stateAt k (CheckpointCheckedStage.next k stage c (allowance k stage L p) n t) p :=
  CheckpointReplayCache.advance_value k stage c L p n t

theorem cached_history (c : Limits) (L : ℕ) (A : CheckpointClearHistory.Producer k)
    (S : ℕ) (h : MixedBound A S)
    (accepted : clearAccepts k.app (List.ofFn k.seed)
      (CheckpointClearHistory.original k A CheckpointDeployedWorld.world))
    (t : BatchTape c 64) :
    let last := drive k c L 64 (CheckpointClearHistory.start k A) t
    let final := stateAt k last CheckpointDeployedWorld.world
    let claim := CheckpointClearHistory.original k A CheckpointDeployedWorld.world
    MixedBound last (S + 448 * L) ∧ final.2.1 = claim ∧
      ∀ e, final.2.2 = .done e →
        e.Valid k.lane.scheme (k.app.relation (List.ofFn k.seed)) claim ∧
          Reached k.app (List.ofFn k.seed) claim (.done e) :=
  CheckpointReplayCache.history k c L A S h accepted t

theorem cached_history_loss (c : Limits) (L : ℕ) (one : c.inner = 1)
    (A : CheckpointClearHistory.Producer k)
    (accepted : clearAccepts k.app (List.ofFn k.seed)
      (CheckpointClearHistory.original k A CheckpointDeployedWorld.world)) :
    let start := CheckpointClearHistory.start k A
    pendingRate k c L 64 start ≤ 2/5 + cachedExcess k c L 64 start :=
  CheckpointReplayCache.history_loss k c L one A accepted

theorem average_replay_bound {a : ℕ → ℕ} {A : Run a} (w : ℕ) (src : ReplaySource A) :
    (evidenceChance 32 A falseFile : ℝ) ≤ overrun (seven w single) src +
      5/3 * (averageExcess w src + state (seven w single) src +
        accumulator (seven w single) src + kernel (seven w single) src) :=
  Kind14Work.from_average w src

theorem average_replay_work (w : ℕ) (p : ReporterPrices) (target : ℚ) (δ hash acc sis : ℝ)
    (machines : AverageMachines w p δ)
    (hs : Hard stateTest (p.state (450*w + 330)) hash)
    (ha : Hard accumulatorTest (p.accumulator (450*w)) acc)
    (hk : Hard kernelTest (p.kernel (450*w + 330)) sis)
    (small : δ + 5/3 * (hash + acc + sis) < target) :
    ((w+1 : ℕ) : ℕ∞) ≤ tableWorkFactor target :=
  Kind14Work.average_work w p target δ hash acc sis machines hs ha hk small

end ProtogaLattice.Claims.ClearFile
