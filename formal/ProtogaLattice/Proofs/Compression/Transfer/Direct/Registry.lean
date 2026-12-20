import ProtogaLattice.Proofs.Compression.Akita.Registered.Layout
import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Loss

/-! # The pinned registry and the final witnesses on a decoded file -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredLayout

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss AkitaRegisteredJoin
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey ScheduledFile.pinnedSeed
  CompressedTranscript.key30Bytes AkitaRegisteredCubic.verify

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "cfg" => (setup h8 B spans)
local notation "plan" => AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1)

noncomputable def registry : Registry e k :=
  ⟨h8,seed,B,spans,st,cfg,rfl,rfl,rfl,key,AkitaRegisteredCubic.verify false plan 0 budget⟩

local notation "K" => (registry h8 B spans st key budget)

variable {raw : List Bool} {f : File st}

theorem registry_pre (ok : (K).decode raw = some f) :
    ∀ c, (f.runs st h8 seed B spans c).Pre := by
  obtain ⟨bs,_,checked⟩ := Option.bind_eq_some_iff.mp ok
  exact read_pre st h8 seed B spans key _ bs f (Option.filter_eq_some_iff.mp checked).1

theorem registry_clear {W V : Table} (ok : (K).decode raw = some f)
    (opens : (K).OpeningsAgree f W V) (outside : (K).ReplayOutside f W V) :
    (K).setup.Clear ((K).outcome f W) := by
  obtain ⟨bs,_,checked⟩ := Option.bind_eq_some_iff.mp ok
  exact witnesses st h8 seed B spans cfg rfl rfl rfl key (K).verifyOpening bs f checked
    (well_formed h8 B spans _) (fun _ => (by change 2^25 < Params.v1Modulus; decide))
    (fun _ => le_rfl) W V (fun _ => opens) outside

end ProtogaLattice.Exec.IVC.Lane.RegisteredLayout
