import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmPrefix
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmObserver

/-! # Seed, producer bits, framed consumed prefixes and the ordered forward log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "observer" => watchConfirmed F slack m n N d L B s h
local notation "entries" => outcome F slack m n N d L B s h ticks
open PhysicalBitProgram FoldProjectionMachine
open Rows.Sampler (prefixes refillWord plan_prefix plan_value)

noncomputable def reads (x : Trial b width) :=
  let A := F x.1 x.2.1
  prefixes A.1 (List.ofFn x.1) A.2 slack m n N d L B s h x.2.2.1 x.2.2.2

local notation "used" => reads F slack m n N d L B s h

noncomputable def prefixInput (x : Trial b width) :=
  frame (used x).1 (frame (used x).2
    (seedBits (List.ofFn x.1) ++ List.ofFn x.2.1 ++ logBits ((observer x.1 x.2.1 x.2.2.2).val.trace x.2.2.1)))

noncomputable def readPrefix (b B s h : ℕ) (xs : List Bool) : Option (Trial b (randomWidth B s h)) := do
  let rest := Split.snd xs
  let ys := Split.snd rest
  let z ← takeSeed ys
  let (t,bs) ← takeWord b (ys.drop 256)
  let log ← readLog (bs.length / 2048) bs
  return (z,t,extend log,refillWord B s h (Split.fst xs) (Split.fst rest))

local notation "input" => prefixInput F slack m n N d L B s h

theorem prefix_size (x : Trial b width) :
    (input x).length = 2 * (used x).1.length + 1 +
      (2 * (used x).2.length + 1 + (256 + b + (logBits ((observer x.1 x.2.1 x.2.2.2).val.trace x.2.2.1)).length)) := by
  simp only [prefixInput,FramedMSIS.frame_length,List.length_append,List.length_ofFn,seedBits_length]

theorem read_prefix (z : Seed) (t : Word b) (p : World) (w : Word width) :
    let xs := used (z,t,p,w)
    readPrefix b B s h (input (z,t,p,w)) =
      some (z,t,extend ((observer z t w).val.trace p),refillWord B s h xs.1 xs.2) := by
  simp only [readPrefix,prefixInput,List.append_assoc,(seed_prefix z _).1,(seed_prefix z _).2,
    word_prefix,Split.fst_frame,Split.snd_frame,log_size,Nat.mul_div_cancel_left _ (by decide : 0 < 2048),
    log_roundtrip,Option.bind_eq_bind,Option.bind_some]
  rfl

noncomputable def recoverPrefix (xs : List Bool) := (readPrefix b B s h xs).map entries

attribute [local irreducible] confirmPlan confirmedRun result refillWord prefixes
theorem prefix_reconstruct (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks)
    (x : Trial b width) :
    recoverPrefix F slack m n N d L B s h ticks (input x) = some (entries x) := by
  obtain ⟨z,t,p,w⟩ := x
  rw [recoverPrefix,read_prefix,watch_trace F slack m n N d L B s h budget]
  let P := confirmPlan (F z t).1 (List.ofFn z) (F z t).2 slack m n N d L B s h
  let xs := used (z,t,p,w)
  let u := refillWord B s h xs.1 xs.2
  have eq : (P u).run p = (P w).run p ∧ (P u).trace p = (P w).trace p :=
    plan_prefix _ _ _ slack m n N d L B s h p w
  have same := congrArg Prod.fst (record_extend (P u) p)
  simp only [Lazy.record,eq.2] at same
  have replay := same.trans eq.1
  simp only [P,u,xs,plan_value _ _ _ slack m n N d L B s h _ _ (budget z t) ticks enough] at replay
  simp only [Option.map_some,outcome,replay]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
