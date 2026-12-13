import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalVisit

/-! # Select the initial visit from the verified row and its forward log alone -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
  CheckpointBlockExposure CheckpointBlockWork
open CheckpointBlockChosen (World Producer checkedProgram escape)
open CheckpointPairOracle (of_lowered lower_law)
open CheckpointInitialBlock (rawInput absorbedOps)
open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint
open Lazy
open CheckpointFullOutput (Hist blockCodec)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)
local notation "B" => CheckpointPairOracle.lower P
variable (p : World)
local notation "history" => RoK.OracleComp.trace B p

local notation "root" => Duplex.rootOf (tag a seed)

noncomputable def findVisit (log : Hist Block) (r : Submission a seed) : Option VisitKey × ℕ :=
  let index := logIndex root log
  if index.2.1 then (none,index.2.2) else
    let addr := LocalIndex.follow blockCodec block_fits index.1.replies log.length (CheckpointInitialBlock.program a seed r.1)
    let spent := index.2.2 + addr.2
    match addr.1 with
    | none => (none,spent)
    | some state =>
      let x := state.1.block
      let found := prior x [] log
      (some (x,found.1),spent+found.2)

noncomputable def indexed (row : Option (Submission a seed) × Hist Block) : Option VisitKey × ℕ :=
  match row.1 with
  | none => (none,0)
  | some r => findVisit a seed row.2 r

local notation "address" => CheckpointInitialBlock.program a seed
local notation "idx" => logIndex root history

theorem address_reads (r : Submission a seed) (hit : result A (environment a seed p) = some r) :
    (LocalIndex.follow blockCodec block_fits (idx).1.replies (history).length (address r.1)).1 =
      some ((address r.1).run p) := by
  have sub := initial_sublog a seed A p r hit
  exact LocalIndex.follow_trace _ _ _ _ p (log_index a seed A p).1
    (address r.1) (fun _ he => List.mem_reverse.mpr (sub.subset he)) _ sub.length_le

attribute [local irreducible] logIndex LocalIndex.follow result

theorem indexed_cost (row : Option (Submission a seed) × Hist Block) :
    (indexed a seed row).2 ≤ 5388 * row.2.length := by
  obtain ⟨_|r,log⟩ := row
  · exact Nat.zero_le _
  have price := index_cost root log
  have reads := LocalIndex.follow_cost blockCodec block_fits (logIndex root log).1.replies
    log.length (address r.1)
  simp only [indexed,findVisit]
  split
  · omega
  split
  · omega
  next state _ =>
    have bound := prior_cost state.1.block [] log
    omega

theorem find_visit (r : Submission a seed) (hit : result A (environment a seed p) = some r) :
    (findVisit a seed history r).1 = selected a seed A p := by
  have test := (log_index a seed A p).2
  simp only [findVisit]
  split
  next bad => simp [selected,paidKey,acceptedEvent,test.mp bad]
  next clean =>
    rw [address_reads a seed A p r hit]
    let x := rawInput a seed r.1 p
    change some (x,(prior x [] history).1) = _
    rw [scanned_visit]
    exact ((select_iff a seed A p _).mpr ⟨r,hit,mt test.mpr clean,rfl⟩).symm

theorem indexed_run :
    (indexed a seed ((B).run p,history)).1 = selected a seed A p := by
  rw [checked_row]
  cases e : result A (environment a seed p) with
  | none => simp [indexed,selected,paidKey,acceptedEvent,e]
  | some r => exact find_visit a seed A p r e

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
