import K30ChangeSerializedPages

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

local notation "F" => (p.file b a answers)
local notation "R" => (p.requests b a s answers)
local notation "M" => (p.message b a s answers t e z)

theorem sizes (g : Fin 3) :
    (R g).point.length = (Opening.profile g).numVars := by
  have witness : (F).arg.rounds.1.val = 29 := p.x.witness
  have key : (F).arg.keyRounds.1.val = 25 := p.x.keyCount
  unfold requests
  rw [request_eq _ _ _ rfl]
  have span : CompressedTranscript.tableSpan (List.ofFn
      (CompressedPrefix.Statement.steps ∘ statements (b.roots p.last))) = 27 := by
    unfold CompressedTranscript.tableSpan
    refine Eq.trans (congrArg (Nat.clog 2) ?_) (Nat.clog_pow 2 27 (by decide))
    change 4 * 2^25 = 2^27
    decide
  simp only [RegisteredReplay.requests, span]
  fin_cases g
  · change (List.ofFn (F).draws.zeta ++ Compression.Algebra.rowPoint 5 (F).draws.omega).length = 30
    rw [List.length_append, List.length_ofFn, Compression.Algebra.rowPoint_length, key]
  · change (List.ofFn (F).draws.rho).length = 29
    rw [List.length_ofFn, witness]
  · change ((List.ofFn (F).draws.rho).take 27 ++ List.ofFn (F).draws.column ++
      List.replicate 0 (0 : E)).length = 29
    rw [List.length_append, List.length_append, List.length_take, List.length_ofFn,
      List.length_ofFn, List.length_replicate, witness]
    decide

theorem roots (g : Fin 3) :
    ((M).row g).result = ((R g).point,(R g).value) :=
  Opening.semantic_root _ _ _ _ _ _ g (p.sizes b a s answers g)

theorem registered : (M).commit 0 = SetupRows.key D s := by
  unfold message requests
  rw [request_eq _ _ _ rfl]
  rw [Opening.semantic_key]
  change SetupRows.unpack ((CompressedProfile.read CompressedProfile.key30
    (SetupRows.replayKey D s).commitment.2.val).getD 0) = _
  rw [SetupRows.registeredKey]
  exact SetupRows.unpack_words _

end Parsed

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.sizes
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.roots
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.Parsed.registered
