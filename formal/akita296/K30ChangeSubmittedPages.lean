import K30ChangeCompactAnswers
import K30ChangeSerializedCompact
import K30ChangeTerminalRingSemantic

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

def extend (a : Compact.Answers) : Opening.Replies :=
  fun k => if h : k < 735 then a ⟨k,h⟩ else a 0

theorem extend_val (a : Compact.Answers) (k : ℕ) (h : k < 735) : extend a k = a ⟨k,h⟩ :=
  dite_eq_left h

def challenges (answers : Opening.Replies) : Opening.Challenge :=
  fun i => (Replay.CodeSlot.kept64 (answers 734 (some (terminalIndex i)))).getD 0

def digest (bs : ByteArray) : Compact.DigestValue :=
  fun i => (bs.data[i.val]?.getD 0).toFin

namespace Parsed

variable (p : Parsed) (b : Setup) (a : Seed) (s : Supply) (u : Compact.Answers)
local notation "D" => (b.programs.deploy a)
local notation "ans" => (extend u)
local notation "c₇" => (challenges ans)

def payload := AkitaTerminalCheck.payload (p.opening.atStage 735).payload.data.toList
def zs := p.payload.getD []

noncomputable def lastT := RingChecks.lastT s p.opening ans c₇ p.zs
noncomputable def lastE := RingChecks.lastE p.opening ans c₇ p.zs
noncomputable def response := RingChecks.response p.zs

noncomputable def submission :=
  p.proof b a s ans (p.lastT s u) (p.lastE u) p.response

noncomputable def page (k : ℕ) := stream D (p.submission b a s u) k

theorem page_eq (k : ℕ) (le : k ≤ 735) :
    p.page b a s u k =
      p.pages b a s ans (p.lastT s u) (p.lastE u) p.response k :=
  p.stream_eq b a s ans _ _ _ k le

def tagE := digest (p.opening.atStage 734).digest
def tagT := digest (p.opening.atStage 641).digest

theorem erased (v : Compact.Answers) (j : ℕ) (hj : j < 735)
    (same : ∀ i : Compact.Index, i.val < j → u i = v i) :
    Compact.erase j (p.page b a s u j) = Compact.erase j (p.page b a s v j) := by
  rw [p.page_eq b a s u j hj.le, p.page_eq b a s v j hj.le]
  apply p.erased_pages_eq _ _ _ _ _ _ _ j _ hj
  intro k hk
  rw [extend_val u k (hk.trans hj), extend_val v k (hk.trans hj)]
  exact same ⟨k,_⟩ hk

end Parsed

variable (b : Setup) (a : Seed) (s : Supply)

noncomputable def config : Compact.Config (b.programs.deploy a) (Body b) Submission Parsed where
  parse := parse b
  pages p := p.page b a s
  e := Parsed.tagE
  t := Parsed.tagT

theorem causal : Compact.Causal (config b a s) := by
  intro p k u v h
  refine Compact.masked_congr _ _ k.val (by unfold maxStages; omega) ?_ (fun _ => rfl) (fun _ => rfl)
  intro j hj
  exact p.erased b a s u v j (lt_of_le_of_lt hj k.isLt) (fun i hi => h i (lt_of_lt_of_le hi hj))

theorem consistent (v : Compact.Reading Parsed)
    (e : v.e = v.packet.tagE) (t : v.t = v.packet.tagT) :
    Compact.Consistent (config b a s) v := by
  refine ⟨e, t, ?_, ?_⟩
  · intro j hj lo
    change Compact.eOf (v.packet.page b a s v.answers j) =
      Compact.eOf (v.packet.page b a s v.answers 735)
    rw [Parsed.page_eq _ _ _ _ _ j (by omega), Parsed.page_eq _ _ _ _ _ 735 le_rfl,
      Parsed.eOf _ _ _ _ _ _ _ _ _ lo, Parsed.eOf _ _ _ _ _ _ _ _ _ (by decide)]
  · intro j hj lo
    change Compact.tOf (v.packet.page b a s v.answers j) =
      Compact.tOf (v.packet.page b a s v.answers 735)
    rw [Parsed.page_eq _ _ _ _ _ j (by omega), Parsed.page_eq _ _ _ _ _ 735 le_rfl,
      Parsed.tOf _ _ _ _ _ _ _ _ _ lo, Parsed.tOf _ _ _ _ _ _ _ _ _ (by decide)]

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.extend_val
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.page_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.erased
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.causal
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.consistent
