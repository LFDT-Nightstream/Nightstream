import K30ChangeOpeningControl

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

variable {B : Type} {R : B → Type} {Stmt Brk Wit Weak W Result Source : Type}
  (T : Tier B R Stmt Brk Wit Weak W Coord (Replay.CodeSlot E) Result Source)
  [∀ b, Zero (R b)]

def checkLevel (x : Front × Tail) (answers : Replies) (w : W) (source : Source) (result : Result) :
    Prop :=
  let reply := answers T.start
  reply none ∈ workZeros (Replay.CodeSlot E) T.foldBits ∧
    (∀ b, (T.decode b (reply (T.block b))).isSome) ∧
    (∀ i < T.costs.length, answers (T.start + 1 + i) none ∈
      workZeros (Replay.CodeSlot E) (T.bits.getD i 0)) ∧
    run x answers T.finish
      (T.check w (fun b => (T.decode b (reply (T.block b))).getD 0) source)
      (T.start+1) 0 = some result

theorem checkLevel_sound {p : Path E W maxStages} {data : W → Msg}
    {x : Front × Tail} {m : Msg} {answers : Replies} {source : Source} {result : Result}
    (a : PresentedAt T.read data p x m answers) (lo : 166 ≤ T.start) (hi : T.finish ≤ 734)
    (ok : checkLevel T x answers (p.wire T.start) source result) :
    T.finish ≤ p.rest.length ∧ T.Decodes p ∧ T.game source p = .pure result := by
  have le : T.start + 1 ≤ T.finish := Nat.le_add_right _ _
  obtain ⟨work,sparse,bits,done⟩ := ok
  have reply := a.recorded T.start (by omega)
  refine ⟨hi.trans (Nat.le_trans (by decide) a.length), ⟨⟨_,reply,work,sparse⟩,?_,?_⟩,?_⟩
  · intro i bound r hr
    have lt : T.start + 1 + i < T.finish := Nat.add_lt_add_left bound _
    rw [a.recorded _ (by omega)] at hr
    cases Option.some.inj hr
    exact bits _ bound
  · rw [a.counts T.start lo (by omega)]
    exact nonce_bound _
  · have ch : T.challenge p = fun b => (T.decode b (answers T.start (T.block b))).getD 0 := by
      funext b
      unfold Tier.challenge challengeAt
      rw [reply]
      rfl
    unfold Tier.game
    rw [ch]
    exact run_eq a hi (by omega : 167 ≤ T.start + 1) le done

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.checkLevel
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.checkLevel_sound
