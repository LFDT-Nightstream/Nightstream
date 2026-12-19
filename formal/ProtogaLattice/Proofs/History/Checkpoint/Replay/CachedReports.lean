import ProtogaLattice.Proofs.History.Checkpoint.Replay.CachedFrame

/-! # Three primitive reports from the same cached terminal and saved opening -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayCache
open Protocols.IVC AdaptiveFoldGame CheckpointHistoryReplay CheckpointPermutation CheckpointReachedPair
  CheckpointBlockWork HistoryChainSoundness LaneCost CheckpointCheckedFiles CheckpointPrimitiveReports
  CheckpointChosenApplication CheckpointReachedAccumulator
open CheckpointSavedOpening (Frame remembers)
open CheckpointPairOracle (Calls)
open CheckpointTargetCollision (Wins ofSaved saved_wins)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

inductive Branch where
  | state | accumulator | kernel

def Branch.extra : Branch → ℕ
  | .state => 330
  | _ => 0

variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "kernelWin" => keySolutionWins 17 (2^19) Params.v1.chainMSIS

noncomputable def render (header : List Bool) (fr : Frame k) : Branch → Calls (List Bool)
  | .state => (fun out => hashBytes (out.map fun e => (⟨k,e⟩ : Evidence))) <$>
      evidence k (CheckpointCheckedHistory.result fr.1.2)
  | .accumulator => .pure ((fr.2.map fun a => FoldProjectionMachine.frame header
      ((CanonicalStageWire.foldClaim k.app seed).encode (ofSaved k a))).getD [])
  | .kernel => .pure (match fr.1.2 with
      | .done (.broken v) => seedBits (RqC.encodeVec v)
      | _ => [])

theorem render_bound (header : List Bool) (fr : Frame k) (br : Branch) :
    (render k header fr br).QueryBound br.extra := by
  cases br with
  | state => exact (evidence_calls k _).map
  | accumulator | kernel => exact .pure _ _

def ReportsTarget (header bytes : List Bool) : Prop :=
  ∃ r, bytes = FoldProjectionMachine.frame header
    ((CanonicalStageWire.foldClaim k.app seed).encode r) ∧ Wins k r

variable (A : CheckpointClearHistory.Producer k)
local notation "root" => CheckpointClearHistory.original k A pinned

theorem terminal_cases (header : List Bool) (fr : Frame k)
    (original : fr.1.1 = root) (saved : remembers k fr)
    (absent : ∀ ws, ¬(Extraction.history ws).Valid k.lane.scheme (k.app.relation seed) root)
    (e : Extraction k.lane.types) (done : fr.1.2 = .done e)
    (valid : e.Valid k.lane.scheme (k.app.relation seed) root)
    (reached : Reached k.app seed root (.done e)) (safe : counterSafe (.done e)) :
    atDomain .state seed ((render k header fr .state).run pinned) ∨
      ReportsTarget k header ((render k header fr .accumulator).run pinned) ∨
      kernelWin seed ((render k header fr .kernel).run pinned) := by
  cases e with
  | history ws => exact (absent ws valid).elim
  | broken v =>
    right; right
    simp only [render,done,RoK.OracleComp.run]
    exact ⟨v,vectorRoundtrip (by decide) v,Eq.mp (v1Break_eq k.app seed v) valid⟩
  | collision x y =>
    cases domain : (spongePair k.lane x y).domain with
    | state =>
      left
      have win := spongePair_wins k.lane rfl rfl rfl rfl x y safe.1 safe.2 valid.1 valid.2
      have keyed := KeyedStateHash.keyed_reached k.app seed _ _ reached
      rw [render,RoK.OracleComp.run_map,done,CheckpointCheckedHistory.result,evidence_value]
      exact ⟨⟨_,(pairEncoding.canonical ..).2 rfl,spongePair_width _ k.app x y,win,
        KeyedStateHash.spongePair_key k.app _ x y keyed⟩,_,(pairEncoding.canonical ..).2 rfl,domain⟩
    | accumulator =>
      right; left
      unfold remembers at saved
      rw [done,original] at saved
      obtain ⟨f,W,w,stored,src⟩ := saved
      have late : 2 ≤ x.iteration := by
        have pos := src.1
        by_contra! early
        obtain ⟨ws,ok⟩ := base_opening k root x y ⟨f,W,w,src⟩ safe domain (by omega)
        exact absent ws ok
      refine ⟨_,?_,saved_wins k root x y f W w src safe valid domain late⟩
      rw [render,stored]
      rfl

variable (c : Limits) (L : ℕ) (t : BatchTape c 64)
local notation "first" => CheckpointClearHistory.start k A
local notation "final" => stateAt k (drive k c L 64 first t) pinned

noncomputable def report (header : List Bool) (br : Branch) : Calls (List Bool) :=
  (capture k c L A t).bind fun fr => render k header fr br

theorem report_bound (header : List Bool) (br : Branch) (S : ℕ) (h : MixedBound A S) :
    (report k A c L t header br).QueryBound (S + 448 * L + br.extra) := by
  apply (capture_bound k c L A S h t).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  exact fun _ _ => render_bound ..

attribute [local irreducible] drive capture
theorem outcome (header : List Bool) (S : ℕ) (h : MixedBound A S)
    (accepted : clearAccepts k.app seed root)
    (absent : ∀ ws, ¬(Extraction.history ws).Valid k.lane.scheme (k.app.relation seed) root) :
    (CheckpointCheckedStage.fileOf k (final).2).isSome ∨
    atDomain .state seed ((report k A c L t header .state).run pinned) ∨
    ReportsTarget k header ((report k A c L t header .accumulator).run pinned) ∨
    kernelWin seed ((report k A c L t header .kernel).run pinned) := by
  obtain ⟨_,original,terminal⟩ := history k c L A S h accepted t
  obtain ⟨same,saved⟩ := capture_value k c L A accepted t
  cases eq : (final).2.2 with
  | fold =>
    left
    change (StageProjection.split (_, (final).2.2)).2.isSome
    rw [eq]
    rfl
  | done e =>
    right
    obtain ⟨valid,path⟩ := terminal e eq
    have len := ClearVerifierDepth.accepted_steps k.app seed _ accepted
    have safe := reachedCounterSafe k.app seed _ (len.trans_lt (by decide : 64 < Params.v1Modulus)) path
    simp only [report,RoK.OracleComp.run_bind]
    exact terminal_cases k A header _ ((congrArg Prod.fst same).trans original) saved absent e
      ((congrArg Prod.snd same).trans eq) valid path safe

end ProtogaLattice.Exec.IVC.CheckpointReplayCache
