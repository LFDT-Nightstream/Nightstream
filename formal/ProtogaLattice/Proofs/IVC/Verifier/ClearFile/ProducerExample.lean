import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ChangedOpening
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ReplyBit
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ReplyVariation
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ProducerRate

/-! # A one-query machine can change an opening while preserving the original statement -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer

open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointChosenTape
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
open scoped Classical BigOperators
local notation "fixed" => CheckpointDeployedWorld.world

open Kind14Verifier
open InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Responsive (Inert Fork fork_iff)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] word firstBit
set_option maxRecDepth 4096

private theorem branch (ask : Block) (f : Bool → List Bool) (fits : ∀ b, (f b).length ≤ 8205993688) :
    ∃ A : Run (fun _ => 0), TabulatedControl.Admits bitProfile (fun _ => 0) A ∧
    ∀ (z : Seed) (t : Tape (fun _ => 0)) (P : World),
      (original A 1 z t).trace P = [(ask,P ask)] ∧
      (original A 1 z t).run P = f (firstBit (P ask)) := by
  obtain ⟨A,adm,run⟩ := reply_bit (word ask) f (word_length ask) fits
  refine ⟨A,adm,fun z t P => ?_⟩
  have initial (r : Fin 0 → Bool) := (run _ (input_length z) r).1
  have next (r : Fin 0 → Bool) : A (seedBits (List.ofFn z) ++ word (P ask)) r = f (firstBit (P ask)) := by
    conv_lhs => rw [first_cons (P ask)]
    exact (run _ (input_length z) r).2 _ _
  simp only [original,play,initial,read_word,RoK.OracleComp.trace,RoK.OracleComp.run,next,and_self]

private theorem changed_projection (v w : Kind14Arguments.Arguments)
    (cells : w.block = v.block) (spans : w.spans = v.spans) (diff : w.file ≠ v.file) :
    project v (Kind14Arguments.encoding.encode w) ≠ project v (Kind14Arguments.encoding.encode v) := by
  have read (a : Kind14Arguments.Arguments) :=
    (Kind14Arguments.encoding.canonical (Kind14Arguments.encoding.encode a) a).mpr rfl
  simp only [project,read,Option.bind_some,cells,spans,and_self,ite_true,Option.getD_some]
  exact fun eq => diff (congrArg CheckpointClearFileProducer.Arguments.file eq)

private theorem different_project (z : Seed) :
    project (emptyArguments z (fun _ => 0)) (changedBytes z) ≠
      project (emptyArguments z (fun _ => 0)) (positiveBytes z) := by
  refine changed_projection (emptyArguments z (fun _ => 0)) (changedArguments z) rfl rfl ?_
  change (changedArguments z).file ≠ (positiveSubmission z).file
  obtain ⟨file,other,first,second,diff,_⟩ := changed_files z
  rw [first,second]
  exact fun eq => diff (Option.some.inj eq)

attribute [local irreducible] positiveBytes changedBytes

theorem responsive (z : Seed) (ask : Block) :
    ∃ (A : Run (fun _ => 0)) (P : World),
      TabulatedControl.Admits bitProfile (fun _ => 0) A ∧
      ∀ t : Tape (fun _ => 0), let D := original A 1 z t;
        D.trace fixed = [(ask,fixed ask)] ∧ D.run fixed = positiveBytes z ∧
        D.trace P = [(ask,P ask)] ∧ D.run P = changedBytes z ∧
        Fork D (emptyArguments z (fun _ => 0)) := by
  let f := fun b : Bool => if b = firstBit (fixed ask) then positiveBytes z else changedBytes z
  have fits (b) : (f b).length ≤ 8205993688 := by
    unfold f
    split
    · exact (positive_size _).le
    · exact (changed_size _).le
  obtain ⟨A,adm,run⟩ := branch ask f fits
  obtain ⟨P,diff⟩ := alternative ask
  refine ⟨A,P,adm,fun t => ?_⟩
  have left := run z t fixed
  have right := run z t P
  simp only [f,ite_true] at left
  simp only [f,ite_eq_right diff] at right
  refine ⟨left.1,left.2,right.1,right.2,(fork_iff ..).mpr ?_⟩
  intro stable
  have same := stable P
  rw [left.2,right.2] at same
  exact different_project z same

theorem ignores_answer (z : Seed) (ask : Block) :
    ∃ A : Run (fun _ => 0), TabulatedControl.Admits bitProfile (fun _ => 0) A ∧
      ∀ t : Tape (fun _ => 0), let D := original A 1 z t;
        D.trace fixed = [(ask,fixed ask)] ∧ D.run fixed = positiveBytes z ∧ Inert D := by
  obtain ⟨A,adm,run⟩ := branch ask (fun _ => positiveBytes z) (fun _ => (positive_size z).le)
  refine ⟨A,adm,fun t => ⟨(run z t fixed).1,(run z t fixed).2,?_⟩⟩
  intro v _ fork
  apply (fork_iff ..).mp fork
  intro P
  rw [(run z t fixed).2,(run z t P).2]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer
