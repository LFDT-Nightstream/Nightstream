import ProtogaLattice.Proofs.Compression.Akita.Registered.ExactRestoration
import ProtogaLattice.Proofs.Compression.Akita.Registered.Equations

/-! # Restoration of a statement returned by the registered byte verifier -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit CompressedSchedule Compression Compression.Verifier Compression.Game
  Compress Compress.Lane CompressSetup BatchHistory AkitaRegisteredJoin AdaptiveFoldGame Protocols.IVC
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC verifyRegisteredBits
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "lanes" => v1Runs h8 seed B spans
local notation "cfg" => (setup h8 B spans)
local notation "view" => statements h8 seed B spans
local notation "verify" => verifyRegisteredBits st h8 seed B spans cfg rfl rfl key false
  (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)) 0 budget

theorem capacity_draws (steps : Fin k → ℕ) (legal : ∀ c, 0 < steps c ∧ steps c ≤ 64)
    {row : ℕ × ℕ} (found : pick (List.ofFn steps) = some row) :
    0 < k ∧ k ≤ 32 ∧ drawCount steps = k*27 + (row.1+28) ∧ drawCount steps ≤ 922 := by
  have enough := (runs_capacity steps legal).mp (Option.isSome_of_eq_some found)
  have runs : k ≤ 32 := by
    have h := enough.2
    rw [claim_count] at h
    split at h <;> omega
  have width : row.1 ≤ 30 := by
    have mem : row ∈ CompressedSchedule.rows := by
      unfold pick at found
      split at found
      · contradiction
      · exact List.mem_of_find?_eq_some found
    simp only [CompressedSchedule.rows,List.mem_cons,List.not_mem_nil,or_false] at mem
    rcases mem with rfl|rfl|rfl|rfl|rfl|rfl <;> decide
  have eq : drawCount steps = k*27 + (row.1+28) := by
    simp only [drawCount,layout,widths,found,Option.getD_some]
  exact ⟨enough.1,runs,eq,by omega⟩

theorem admitted_runs {bits : List Bool} {r : Runs lanes} (accepted : verify bits = some r) :
    (∀ c, (r c).Pre) ∧ 0 < k ∧ k ≤ 32 ∧ drawCount (stepsOf r) ≤ 922 := by
  obtain ⟨_,bs,_,_,_,_,_,_,_,_,octets,_⟩ := registered_runs_verified st h8 seed B spans cfg
    rfl rfl key false _ 0 budget bits r accepted
  rw [← seedBits_readOctets octets] at accepted
  obtain ⟨f,read,_,rfl⟩ := (verified_iff h8 B spans st key budget bs r).mp accepted
  have found := (selected st read).1
  unfold RegisteredReplay.read at read
  split at read
  · have pre := CompressedVerifiedFile.read_pre st h8 seed B spans key _ bs f
      (Option.filter_eq_some_iff.mp read).1
    have legal := legal_steps h8 B spans (f.runs st h8 seed B spans) pre
    obtain ⟨pos,limit,_,room⟩ := capacity_draws (stepsOf (f.runs st h8 seed B spans))
      (fun c => ⟨(pre c).1,legal c⟩) found
    exact ⟨pre,pos,limit,room⟩
  · contradiction

def HasWitnesses (r : Runs lanes) : Prop :=
  ∀ c, ∃ W w, laneDecide ((lanes) c).lay ((lanes) c).idx ((lanes) c).bits
    ((lanes) c).dk.cs ((lanes) c).key (runBound lanes (stepsOf r) c)
    (r c).running W = true ∧ FreshOK ((lanes) c) (r c).fresh w

theorem submitted_iff {bits : List Bool} {r : Runs lanes} (accepted : verify bits = some r)
    {Q : ℕ} (room : 922 ≤ Q) (limit : Q ≤ 2^100) :
    (∃ s, prob s (restore (cfg).game Q []) (fun out => view out = some r) ≥ 1-1/2^47) ↔
      HasWitnesses h8 B spans r := by
  obtain ⟨pre,_,runs,cap⟩ := admitted_runs h8 B spans st key budget accepted
  rw [threshold h8 B spans (by omega) r Q limit]
  exact ⟨fun h c => (h.2 c).2, fun witness => ⟨cap.trans room,fun c => ⟨pre c,witness c⟩⟩⟩

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
