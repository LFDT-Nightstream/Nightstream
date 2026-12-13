import ProtogaLattice.Proofs.Compression.Transfer.Direct.DrawComparison

/-! # Bounding replay draws before the final named-value and aggregate checks -/

namespace ProtogaLattice.Exec.IVC.Lane.TableRead

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss Compression.Game
  ReplayWork BatchHistory Protocols.IVC AdaptiveFoldGame RegisteredLayout CompressedSchedule
open scoped Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC Duplex.hash LaneIVC.pp deriveKey ScheduledFile.pinnedSeed
  CompressedTranscript.key30Bytes AkitaRegisteredCubic.verify
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → CompressedPrefix.Statement)
  (key : CompressedTranscript.Key) (budget : ℕ) (source : ClaimSource k) (A : Solver) (H : ℕ) (X : Readback A)

local notation "seed" => ScheduledFile.pinnedSeed
local notation "K" => (registry h8 B spans st key budget)
local notation "cfg" => (setup h8 B spans)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "pp" => (fun c => LaneIVC.ppElems (v1Runs h8 seed B spans c))

def preliminary (t : X.Tape) (p : Observation) : Prop :=
  ∃ s, A.cut H source.read t.1 = some s ∧
    ∃ f, RegisteredReplay.read s.statements pp key budget s.file = some f ∧
      evaluations h8 B spans s.statements key f (witness A X t) (inverse A X t) ∧
      recorded (registry h8 B spans s.statements key budget) f (witness A X t) (inverse A X t) p

private theorem risk {bs : List UInt8} {f : File st}
    (read : RegisteredReplay.read st pp key budget bs = some f) (W V : Table)
    (p : Observation) (occurs : recorded K f W V p) : p.risk ≤ 1/2^120 := by
  let r := f.runs st h8 seed B spans
  let d := f.path st h8 seed B spans cfg rfl rfl
  rcases occurs with ⟨c,hc⟩|ha
  · exact fresh_risk h8 seed B spans cfg r _ f.arg c (d.fresh c) p hc
  obtain ⟨picked,main,count⟩ := selected st read
  have row : widths (List.ofFn ns) = f.row := by rw [widths,picked]; rfl
  have base : CompressedVerifiedFile.read st key pp bs = some f := by
    unfold RegisteredReplay.read at read
    split at read
    · exact (Option.filter_eq_some_iff.mp read).1
    · contradiction
  have pre := read_pre st h8 seed B spans key pp bs f base
  have legal : ∀ c, 0 < stepsOf r c ∧ stepsOf r c ≤ 64 :=
    fun c => ⟨(pre c).1,legal_steps h8 B spans r pre c⟩
  have cap := capacity_draws (stepsOf r) legal picked
  have fit := (premises h8 B spans (cap.2.1.trans (by decide))).2 (stepsOf r)
    (fun c => ⟨(pre c).1,(pre c).2.1⟩)
  exact (aggregate_risk f.arg d.aggregate ((cfg).vf (stepsOf r)) rfl
    (Replay.statement h8 seed B spans cfg r f.arg d) _ _ fit.wf
    (main.trans (congrArg Prod.fst row.symm)) count p ha).trans fit.error_le

theorem preliminary_risk (t : X.Tape) (p : Observation)
    (seen : preliminary h8 B spans key budget source A H X t p) : p.risk ≤ 1/2^120 := by
  obtain ⟨s,_,f,read,_,hit⟩ := seen
  exact risk h8 B spans s.statements key budget read _ _ p hit

end ProtogaLattice.Exec.IVC.Lane.TableRead
