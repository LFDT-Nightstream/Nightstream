import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalHistory

/-! # Recover the first visit and its reversed prior history by scanning the recorded calls -/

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

open _root_.OracleComp _root_.OracleSpec

def prior {S : Type} [DecidableEq S] (x : S) : Hist S → Hist S → Hist S × ℕ
  | _,[] => ([],0)
  | acc,(y,z)::xs =>
    if y = x then (acc,1) else
      let rest := prior x ((y,z)::acc) xs
      (rest.1,rest.2+1)

theorem prior_cost {S : Type} [DecidableEq S] (x : S) (acc xs : Hist S) :
    (prior x acc xs).2 ≤ xs.length := by
  induction xs generalizing acc with
  | nil => simp [prior]
  | cons e xs ih =>
    obtain ⟨y,z⟩ := e
    rw [prior,List.length_cons]
    split
    · exact Nat.succ_le_succ (Nat.zero_le _)
    · exact Nat.succ_le_succ (ih _)

theorem prior_locate {α : Type} (D : OracleComp PermSpec α) (p : World) (x : Block) (acc : Hist Block) :
    (prior x acc ((CheckpointPairOracle.lower (forward D)).trace p)).1 =
      match (locate x (forward D) acc).run (answer p) with
      | .found s => s.before
      | _ => [] := by
  induction D using OracleComp.inductionOn generalizing acc with
  | pure => rfl
  | query_bind y k ih =>
    change (prior x acc ((y,p y)::(CheckpointPairOracle.lower (forward (k (p y)))).trace p)).1 =
      match (locate x (.query (.inl y) (fun z => forward (k z))) acc).run (answer p) with
      | .found s => s.before
      | _ => []
    by_cases same : y = x
    · rw [prior,locate,ite_eq_left same,ite_eq_left same]
      rfl
    · rw [prior,locate,ite_eq_right same,ite_eq_right same]
      exact ih _ _

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)
local notation "B" => CheckpointPairOracle.lower P
variable (p : World)
local notation "history" => RoK.OracleComp.trace B p

theorem scanned_visit (x : Block) : (x,(prior x [] history).1) = visitKey a seed A p x := by
  rw [visitKey,inspect,ite_eq_right (by simp),prior_locate]
  cases (locate x P []).run (answer p) <;> rfl

local notation "Q" => Params.v1Modulus
abbrev Capacity := Fin 4 → Fin Q
def capacityCode : Fin (Q^4) ≃ Capacity := finFunctionFinEquiv.symm
theorem capacity_fits : Q^4 ≤ 2^256 := by decide +kernel

def logIndex (root : Capacity) :=
  LocalIndex.scan blockCodec block_fits capacityCode capacity_fits root LocalIndex.empty

local notation "root" => Duplex.rootOf (tag a seed)

theorem log_index :
    let idx := logIndex root history
    LocalIndex.Matches blockCodec block_fits capacityCode capacity_fits p idx.1 (history).reverse ∧
      (idx.2.1 = true ↔ escape a seed A p) := by
  have valid : RoK.Agrees p history := fun _ he => (RoK.OracleComp.eq_of_mem_trace he).symm
  have out := LocalIndex.scan_spec blockCodec block_fits capacityCode capacity_fits root p
    (LocalIndex.empty_matches _ _ _ _ p) (by simp [RoK.Agrees]) history valid
  rw [forward_entries] at out
  simpa only [List.append_nil,logIndex,escape] using out

theorem index_cost (c : Capacity) (log : Hist Block) :
    (logIndex c log).2.2 ≤ 4362 * log.length :=
  LocalIndex.scan_cost _ _ _ _ _ _ _

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
