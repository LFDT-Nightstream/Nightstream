import K30ChangeSerializedPresented
import K30ChangeSerializedRoots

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

namespace Parsed

variable (p : Parsed) (b : Setup) (a : Seed) (s : Supply) (answers : Opening.Replies)
  (t : Opening.LastT) (e : Opening.LastE) (z : Opening.Response)

local notation "D" => (b.programs.deploy a)

local notation "file₀" => (p.file b a answers)
local notation "msg₀" => (p.message b a s answers t e z)

variable (point : K30.Path CompressedArgument.E (Change.Word (b.programs.deploy a) (Body b)) K30.maxStages)
  (recorded : ∀ k < 735, point.reply k = some (answers k))
  (released : ∀ k ≤ 735, point.wire k = p.pages b a s answers t e z k)

include recorded released in
theorem ran (ok : p.check b a answers = true) :
    let pkt := packet D (reader b) s
    pkt.track.Ran (pkt.root s).commit (pkt.root s).value (pkt.root s).place point := by
  refine Prefix.ran D file₀ (SetupRows.replayKey D s) (reader b) s point
    (Prefix.extend (replies answers)) (p.checked b a answers ok)
    (Prefix.oracleAnswers _ _ _ _ _) (recordedPrefix b a answers point recorded)
    (p.acceptsPrefix b a s answers t e z point released) ?_ ?_ ?_ ?_
  · rw [released 0 (by decide)]
    rfl
  · intro g
    rw [released 165 (by decide), released _ (by split <;> decide)]
    exact commits msg₀ g
  · intro g
    rw [released 165 (by decide)]
    exact congrArg Prod.fst (p.roots b a s answers t e z g)
  · intro g
    rw [released 165 (by decide)]
    exact congrArg Prod.snd (p.roots b a s answers t e z g)

include recorded released in
theorem accepted {raw : Serialized.Submission} (read : parse b raw = some p)
    (ok : p.check b a answers = true) :
    let pkt := packet D (reader b) s
    let st := (p.proof b a s answers t e z).state
    b.registration.guard a st ∧ (∀ c, (st.steps c).toNat = (D).steps c) ∧
    (∀ c, (st.names c).stateLink) ∧
    pkt.track.Ran (pkt.root s).commit (pkt.root s).value (pkt.root s).place point ∧
    pkt.track.bound (point.take 0) 0 =
      (view (D).row).registeredKey (supply (D).row s) pkt.track.layer.key ∧
    Opening.PresentedAt (decoder D (reader b)).read (decoder D (reader b)).data point
      (Opening.pages s p.opening msg₀ answers) msg₀ answers := by
  obtain ⟨evidence, _, _, key, _, decoded⟩ := parsed read
  refine ⟨admitted evidence a file₀, fun _ => rfl,
    Prefix.oracleStateLink D _ _ (replies answers) 0 p.last decoded,
    p.ran b a s answers t e z point recorded released ok, SetupRows.bound D s (reader b) point ?_,
    p.presented b a s answers t e z point recorded released⟩
  rw [released 0 (by decide)]
  exact p.registered b a s answers t e z

end Parsed

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.ran
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.accepted
