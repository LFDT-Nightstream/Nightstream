import K30ChangeSerializedInput
import K30ChangePrefixLocal
import K30ChangeOpeningCausality
import K30ChangeReadPages
import K30ChangeSetupKey

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane CompressedArgument
open NightstreamFPrime.Spec.Compression.Akita
open Wire
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes

noncomputable section

abbrev Body (b : Setup) :=
  (Prefix.Page (b.programs.deploy (fun _ => 0)) × Opening.Page) × UInt64

def reader (b : Setup) : Extract.Reader (Body b) where
  message M _ body j :=
    if body.1.1.isSome then (Prefix.reader (b.programs.deploy (fun _ => 0))).message M body.1.1 j
    else Opening.reader.message M body.1.2 j
  nonce body := Opening.reader.nonce body.1.2

def padding (b : Setup) (a : Seed) :
    Change.Submission (b.programs.deploy a) Lane.Change.Ends (Body b) where
  state := ⟨fun _ => 0, fun _ _ => ⟨[], [], by decide, by decide⟩,
    fun _ => ⟨0, 0, laneInitAcc, (0, 0)⟩⟩
  data _ := (Readers.Message.zero _, ((none, Opening.pack Opening.blank 0), 0))

theorem padding_rejected (b : Setup) (a : Seed) :
    ¬∀ c, ((padding b a).state.steps c).toNat = (b.programs.deploy a).steps c :=
  fun h => (by decide : (0 : ℕ) ≠ 3) (h 0)

def replies (answers : Opening.Replies) : Prefix.Replies :=
  fun i => Extract.view (answers i.val)

namespace Parsed

variable (p : Parsed) (b : Setup) (a : Seed) (s : Supply) (answers : Opening.Replies)
  (t : Opening.LastT) (e : Opening.LastE) (z : Opening.Response)

local notation "D" => (b.programs.deploy a)

def file := Prefix.oracleFile D (b.roots p.last) p.x (replies answers) 0

def state := Wire.state D p.last (p.file b a answers)

def requests : Opening.Requests :=
  Wire.requests D (SetupRows.replayKey D s) (p.file b a answers)

def message := Opening.semantic (p.requests b a s answers) p.opening answers t e z

def pages (k : ℕ) : Word D (Body b) :=
  let m := p.message b a s answers t e z
  ⟨signals D (p.state b a answers), visible m k,
    ((Prefix.page D (p.file b a answers) k, Opening.pages s p.opening m answers k),
      p.opening.nonce k)⟩

def proof : Change.Submission D Lane.Change.Ends (Body b) where
  state := p.state b a answers
  data i :=
    let w := p.pages b a s answers t e z i.val
    (w.opening,w.body)

theorem stream_eq (k : ℕ) (le : k ≤ 735) :
    stream D (p.proof b a s answers t e z) k = p.pages b a s answers t e z k := by
  unfold stream
  rw [dite_eq_left (by omega)]
  rfl

open Classical in
def check : Bool := decide (Prefix.Checks D (p.file b a answers))

theorem checked (ok : p.check b a answers = true) : Prefix.Checks D (p.file b a answers) := by
  classical
  exact of_decide_eq_true ok

end Parsed

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.padding_rejected
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.stream_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.checked
