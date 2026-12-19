import W22CausalCellsPath
import W22CausalCellsNeeds

/-! Adapted from SuperNeo #296, 68b0b0d, Replay/CausalCells.lean and
Replay/CausalSegments.lean (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.W22.Native.CausalCells

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract (Same)
open Replayer
open Fresh24.W24Link.Work (state)

noncomputable section

variable (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  (layout : pub.layout = Registered.layout) (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

local notation "atOp" => state pub proof messages
local notation "atFold" => foldState pub proof messages

include layout scripted replayed

theorem foldPasses (l : Fin 6) : (foldRunIn pub (atFold l) l (fold22 l)).isSome = true := by
  have at_ : FusedAt pub.ops l (fold22 l) (fusedIndex pub.layout l) := by
    rw [layout]
    exact ((script22 (layout ▸ scripted)).2.2.2 l).1
  obtain ⟨r, a, e, shape⟩ := at_.shape
  have ran := foldRunIn_of_run pub proof messages (channelStart pub) (channelStart_fresh pub)
    (channelStart_empty pub) _ _ _ l (fold22 l) shape (replay_ran pub proof messages replayed at_.at_)
  exact Option.isSome_iff_exists.mpr ⟨_, ran⟩

theorem localPath_fold (l : Fin 6) :
    localPath E pub (atOp (last l)) l =
      foldMoves pub proof messages E l ++ trailing E (atOp (last l)) l := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have checked := checkedFold l
  simp only [checkFold, held, Bool.and_eq_true, decide_eq_true_eq] at checked
  obtain ⟨⟨⟨le, freed⟩, rounds⟩, _⟩ := checked
  have free := joined_frees erased _ _ _ _ freed
  have eq : atFold l = atOp (fused l) := by rw [foldState, layout]; rfl
  have ok := before_of_replay pub proof messages replayed (last l)
  have ran := foldPasses layout scripted replayed l
  unfold foldMoves
  rw [eq] at ran ⊢
  exact (foldPathIn_final E pub (s := atOp (fused l)) (t := atOp (last l)) l (fold22 l)
    (foldSetup pub l) (fold22 l).vars (fold22 l).batch (trailing E (atOp (last l)) l) ran
    (fun k hk => same_between pub proof messages pub.ops le ok (frees_writes free hk))
    (fun k hk => roundsIn_of_checked erased (List.all_eq_true.mp rounds k hk) ok)).symm

omit replayed in
private theorem tensorState_eq (stage : Option TraceStage) :
    tensorState pub proof messages stage = atOp (last (previousLevel stage)) := by
  unfold tensorState tensorEndIndex
  cases stage with
  | none =>
    have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
      rw [script_erase (layout ▸ scripted)]; rfl
    rw [size_skeleton erased]
    rfl
  | some st => rw [layout]; cases st <;> rfl

theorem localPath_joined (stage : Option TraceStage) :
    localPath E pub (atOp (last (previousLevel stage))) (previousLevel stage) =
      joinedMoves pub proof messages E stage := by
  let l := previousLevel stage
  have pos : 1 < l.val := by cases stage with
    | none => decide
    | some st => cases st <;> decide
  have erased : pub.ops.toList.map Op.erase = skeleton (layout22 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have generated : script Registered.layout pub.plan = .ok pub.ops := layout ▸ scripted
  have framed : ∃ t, TensorFrame pub.ops l ((fold22 l).vars - 1)
      (fusedIndex pub.layout l) t (tensorEndIndex pub stage) := by
    rw [layout]
    unfold l
    cases stage with
    | none => exact ⟨1389, terminalFrame generated⟩
    | some stage =>
      rw [tensorEndIndex, layout]
      exact ⟨stage.tensorIndex, tensorFrame generated stage⟩
  obtain ⟨t, frame⟩ := framed
  have passed : (tensorOn (tensorState pub proof messages stage) l ((fold22 l).vars - 1)).isSome = true :=
    tensor_passes frame (fun _ found => (replay_step_ok pub proof messages replayed found).2)
  have checked := checkedFold l
  simp only [checkFold, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at checked
  have same := roundsIn_of_checked erased (checked.2.resolve_left (Nat.not_le.mpr pos))
    (before_of_replay pub proof messages replayed (last l))
  rw [localPath_fold E layout scripted replayed]
  unfold joinedMoves
  dsimp only
  refine congrArg _ ?_
  change trailing E (atOp (last l)) l = tensorMoves E _ l _
  rw [trailing, ite_eq_right (Nat.not_le.mpr pos)]
  rw [tensorState_eq layout scripted] at passed ⊢
  change _ = tensorPath E ((fold22 l).vars - 1) _ _ _ _ _ _ _
  rw [tensorPath_full E _ _ _ _ _ _ _ _ passed]
  unfold tensorAt Fresh24.W24Link.Work.state
  rw [← same]

theorem localPath_final (l : Fin 6) :
    localPath E pub (atOp (last l)) l = stageMoves pub proof messages E l := by
  match l with
  | 0 =>
    rw [localPath_fold E layout scripted replayed]
    exact List.append_nil _
  | 1 =>
    rw [localPath_fold E layout scripted replayed]
    exact List.append_nil _
  | 2 => exact localPath_joined E layout scripted replayed (some .third)
  | 3 => exact localPath_joined E layout scripted replayed (some .fourth)
  | 4 => exact localPath_joined E layout scripted replayed (some .fifth)
  | 5 => exact localPath_joined E layout scripted replayed none

#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.localPath_final
#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.foldPasses
#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.localPath_fold
#audit_axioms ProtogaLattice.Akita.W22.Native.CausalCells.localPath_joined

end
end ProtogaLattice.Akita.W22.Native.CausalCells
