import K30ChangeSubmittedPages
import K30ChangeTerminalPassed
import K30ChangeOpeningRaw

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (workZeros foldWorkBits setBits)
open Wire Wire.Opening
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

namespace Parsed

variable (p : Parsed) (b : Setup) (a : Seed) (s : Supply) (u : Compact.Answers)
local notation "ans" => (extend u)
local notation "last" => (challenges ans)
local notation "msg" => (p.message b a s ans (p.lastT s u) (p.lastE u) p.response)
local notation "inputPages" => (Opening.pages s p.opening msg ans)

def Terminal : Prop :=
  ans 734 none ∈ workZeros (Replay.CodeSlot E) (foldWorkBits 5 (setBits true 64)) ∧
  (∀ i, Replay.CodeSlot.kept64 (ans 734 (some (terminalIndex i))) = some (last i)) ∧
  p.payload = some p.zs ∧
  AkitaTerminalCheck.traceEval (RingChecks.prepared p.opening ans)
    (RingChecks.nativeResponse p.opening last) (AkitaTerminalCheck.ringZ p.zs) =
      scalarAt p.opening 734 "tensor.final_claims"

def OpeningChecks : Prop :=
  RawChecks s (p.requests b a s ans) p.opening ans (p.lastT s u) (p.lastE u) p.response ∧
    p.Terminal u

theorem terminal (ok : p.Terminal u) :
    FinalChecks s msg ans last :=
  RingChecks.finalChecks s (p.requests b a s ans) p.opening ans last p.zs
    ok.1 ok.2.1 ok.2.2.1 ok.2.2.2

theorem controlled (ok : p.OpeningChecks b a s u) : Controlled s inputPages msg ans :=
  (controlled_iff s (p.requests b a s ans) p.opening ans
    (p.lastT s u) (p.lastE u) p.response).mpr ok.1

theorem accepted_opening (point : Path E (Word (b.programs.deploy a) (Body b)) maxStages)
    (seen : PresentedAt (decoder (b.programs.deploy a) (reader b)).read
      (decoder (b.programs.deploy a) (reader b)).data point inputPages msg ans)
    (ok : p.OpeningChecks b a s u) :
    ((packet (b.programs.deploy a) (reader b) s).root s).accept point :=
  Opening.checked s _ _ seen (p.controlled b a s u ok)
    (terminalPassed seen (p.terminal b a s u ok.2))

end Parsed

variable (b : Setup) (a : Seed) (s : Supply)

def Verifies (v : Compact.Reading Parsed) : Prop :=
  v.packet.check b a (extend v.answers) = true ∧
  (v.packet.opening.atStage 641).digest.size = 32 ∧
  (v.packet.opening.atStage 734).digest.size = 32 ∧
  v.e = v.packet.tagE ∧ v.t = v.packet.tagT ∧
  v.packet.OpeningChecks b a s v.answers

theorem matched {v : Compact.Reading Parsed} (ok : Verifies b a s v) :
    Compact.Consistent (config b a s) v :=
  consistent b a s v ok.2.2.2.1 ok.2.2.2.2.1

def verify : Option (Compact.Reading Parsed) → Prop
  | none => False
  | some v => Verifies b a s v

noncomputable def output : Option (Compact.Reading Parsed) →
    Change.Submission (b.programs.deploy a) Lane.Change.Ends (Body b)
  | none => padding b a
  | some v => v.packet.submission b a s v.answers

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.terminal
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.controlled
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.accepted_opening
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.matched
