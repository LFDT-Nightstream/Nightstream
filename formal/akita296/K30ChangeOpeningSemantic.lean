import K30ChangeOpeningRows

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

open K30V29W29
open Fresh24.W24Link.CanonicalData (unpack_result)

variable (req : Requests) (raw : Written) (answers : Replies)
  (lastT : LastT) (lastE : LastE) (z : Response)

def offloadRow (g : Fin 2) : Readers.Packed E (level₁.opening g) := by
  match g with
  | ⟨0,_⟩ => exact packedAt raw answers 228 23 "stage3.prefix_evaluation" (level₁.opening 0)
  | ⟨1,_⟩ => exact packedAt raw answers 200 28 "witness_evaluation" (level₁.opening 1)

def semantic : Msg where
  commit := rootCommitment req
  opening := Replay.payloadOf root.chain _ _ (raw.atStage 165).fields
  row := rootRow req
  weight := drawBatch answers 165 3
  commit₁ := Replay.payloadOf (level₁.shape 1).chain _ _ (raw.atStage 167).fields
  opening₁ := Replay.payloadOf level₁.chain _ _ (raw.atStage 251).fields
  row₁ := offloadRow raw answers
  weight₁ := drawBatch answers 251 2
  fold i :=
    let l := Readers.level .v29w29 i
    ⟨Replay.payloadOf l.shape.chain _ _ (raw.atStage (commitAt i)).fields,
     Replay.payloadOf l.opening.chain _ _ (raw.atStage (openAt i)).fields,
     foldRow raw answers i⟩
  state := terminalT raw lastT
  last := (tensorAt raw answers 717 16 Key30.terminal).1
  scale := tensorScale answers 717 16
  partials := terminalE raw lastE
  response := z

local notation "m" => semantic req raw answers lastT lastE z

theorem semantic_key :
    (m).commit 0 = rings ((CompressedProfile.read CompressedProfile.key30 (req 0).commitment).getD 0) :=
  rfl

theorem semantic_root (g : Fin 3) (size : (req g).point.length = (profile g).numVars) :
    ((m).row g).result = ((req g).point,(req g).value) := by
  apply unpack_result
  exact size.trans (by fin_cases g <;> rfl)

theorem semantic_offload :
    ((m).row₁ 0).result = (coords answers 228 23,scalarAt raw 251 "stage3.prefix_evaluation") ∧
    ((m).row₁ 1).result = (coords answers 200 28,scalarAt raw 228 "witness_evaluation") := by
  constructor
  · apply unpack_result
    exact List.length_ofFn
  · apply unpack_result
    exact List.length_ofFn

theorem semantic_terminal :
    (m).state = terminalT raw lastT ∧
    (m).partials = terminalE raw lastE ∧
    (m).response = z ∧
    (m).last.tensor (m).scale =
      (tensorPoint answers 717 16,tensorScale answers 717 16,scalarAt raw 734 "tensor.final_claims") := by
  refine ⟨rfl,rfl,rfl,?_⟩
  have eq : (m).last.result = (tensorPoint answers 717 16,scalarAt raw 734 "tensor.final_claims") := by
    apply unpack_result
    exact List.length_ofFn
  have coords := congrArg Prod.fst eq
  simp only [Fresh24.W24Link.Row.result, Fresh24.W24Link.Row.coords, List.ofFn_zero, List.nil_append] at coords
  unfold Fresh24.W24Link.Row.tensor
  rw [coords]
  rfl

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.offloadRow
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_key
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_root
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_offload
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_terminal
