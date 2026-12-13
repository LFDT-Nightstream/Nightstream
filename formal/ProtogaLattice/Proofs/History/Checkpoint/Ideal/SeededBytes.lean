import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FalseTransfer
import ProtogaLattice.Proofs.History.Checkpoint.Selection.Tape
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Price

/-! # Replaying the exact kind-14 bytes written by a seeded machine -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Seeded
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointBlockWork CheckpointVerifierBudget
  Finset Fintype
open CheckpointBlockChosen (World)
open Kind14History (Seed)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] drive Lost Reports Failed
set_option maxRecDepth 4096

def submitBytes (s : Kind14History.Submission) : Submit :=
  pure ⟨s.steps,s.start,s.finish,s.file⟩

variable (z : Seed) (s : Kind14History.Submission)
local notation "K" => s.key z
local notation "B" => submitBytes s
local notation "fixed" => CheckpointDeployedWorld.world

theorem constant : ConstantInput K B := fun _ => rfl

theorem zero_calls : MixedBound B 0 :=
  OracleComp.isQueryBound_pure ..

theorem same_file (p : World) :
    CheckpointClearFileProducer.submission (K).app (input K B p) = s := rfl

variable (bs : List Bool) (c : Profile)

def Miss (t : Tapes c.width) (p : World) :=
  match Kind14Arguments.decode bs with
  | none => False
  | some v => Lost (v.key z) c (root (v.key z) (submitBytes v)) t p

def FalseMiss (t : Tapes c.width) (p : World) :=
  Kind14Work.falseFile (List.ofFn z) bs ∧ Miss z bs c t p

theorem decode_loss (read : Kind14Arguments.decode bs = some s) (t : Tapes c.width) (p : World) :
    FalseMiss z bs c t p ↔ FalseLoss K c B t p := by
  unfold FalseMiss Miss FalseLoss
  rw [read]
  apply and_congr_left
  intro _
  constructor
  · rintro ⟨q,v,salt,hit,ok,absent⟩
    cases List.ofFn_injective salt
    cases Option.some.inj (hit.symm.trans read)
    exact ⟨ok,absent⟩
  · rintro ⟨ok,absent⟩
    exact ⟨z,s,rfl,read,ok,absent⟩

theorem always_missed (read : Kind14Arguments.decode bs = some s)
    (ok : Kind14Verifier.verifyV1 K s.steps s.start s.finish s.file = some ())
    (pos : 0 < s.steps.toNat) (t : Tapes c.width) :
    Miss z bs c t fixed := by
  rw [Miss,read]
  exact constant_loss K c B t (constant z s) ok pos

theorem pinned_iff (t : Tapes c.width) :
    FalseMiss z bs c t fixed ↔ Kind14Work.falseFile (List.ofFn z) bs := by
  refine ⟨And.left,fun bad => ⟨bad,?_⟩⟩
  obtain ⟨q,v,salt,read,ok,absent⟩ := bad
  cases List.ofFn_injective salt
  exact always_missed z v bs c read ok
    (false_positive_length (v.key z) (input (v.key z) (submitBytes v) fixed) ⟨ok,absent⟩) t

attribute [local irreducible] idealRate

theorem small_miss :
    idealRate (Miss z bs long) < 1/2^100 := by
  unfold Miss
  cases Kind14Arguments.decode bs with
  | none =>
    simp only [idealRate,indicator,ite_false,Fintype.expect_const]
    norm_num
  | some v =>
    exact long_loss (v.key z) (submitBytes v) (monoBudget _ (zero_calls v) (by decide +kernel))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Seeded
