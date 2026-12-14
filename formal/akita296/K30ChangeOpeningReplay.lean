import K30ChangeOpeningTiers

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

def claims : Reader Msg where
  message _ _ _ _ := Classical.arbitrary _
  nonce _ := 0

def weights (answers : Replies) (k n : ℕ) (w : Fin n → E) : Prop :=
  answers k none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits n) ∧
    w = sample (Coord → Replay.CodeSlot E) (Fin n → E) (Extract.view (answers k))

structure Controlled (s : Supply) (x : Front × Tail) (m : Msg) (answers : Replies) : Prop where
  root : weights answers 165 3 m.weight
  offload : weights answers 251 2 m.weight₁
  level₀ : checkLevel (tier₀ s claims id) x answers (visible m 166) (fun _ => 0)
    (some ((m.row₁ 1).result, (m.row₁ 0).result))
  level₁ : checkLevel (tier₁ s claims id) x answers (visible m 252) (fun _ => 0)
    (some (Fresh24.W24Link.Row.result (m.fold 0).row))
  level₂ : checkLevel (tier₂ s claims id) x answers (visible m 308) (fun _ => 0)
    (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 1).row) (Prod.snd (m.fold 1).row)))
  level₃ : checkLevel (tier₃ s claims id) x answers (visible m 380) (fun _ => 0)
    (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 2).row) (Prod.snd (m.fold 2).row)))
  level₄ : checkLevel (tier₄ s claims id) x answers (visible m 465) (fun _ => 0)
    (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 3).row) (Prod.snd (m.fold 3).row)))
  level₅ : checkLevel (tier₅ s claims id) x answers (visible m 546) (fun _ => 0)
    (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 4).row) (Prod.snd (m.fold 4).row)))
  level₆ : checkLevel (tier₆ s claims id) x answers (visible m 640) (fun _ => 0)
    (some (m.last.tensor m.scale))

variable {W : Type} (s : Supply) (read : Reader W) (data : W → Msg)
    {x : Front × Tail} {m : Msg} {answers : Replies} {p : Path E W maxStages}

theorem replay₀ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    251 ≤ p.rest.length ∧ (tier₀ s read data).Decodes p ∧
      (tier₀ s read data).game (fun _ => 0) p = .pure (some ((m.row₁ 1).result, (m.row₁ 0).result)) := by
  refine checkLevel_sound (tier₀ s read data) a (by exact le_rfl) (by change 251 ≤ 734; decide) ?_
  change checkLevel (tier₀ s claims id) x answers (data (p.wire 166)) (fun _ => 0) (some ((m.row₁ 1).result, (m.row₁ 0).result))
  rw [a.released _ (by decide)]
  exact ok.level₀

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.claims
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.weights
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.Controlled
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.replay₀
