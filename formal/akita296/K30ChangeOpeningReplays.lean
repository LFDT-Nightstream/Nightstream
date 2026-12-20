import K30ChangeOpeningReplay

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

variable {W : Type} (s : Supply) (read : Reader W) (data : W → Msg)
    {x : ℕ → Page} {m : Msg} {answers : Replies} {p : Path E W maxStages}

theorem replay₁ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    308 ≤ p.rest.length ∧ (tier₁ s read data).Decodes p ∧
      (tier₁ s read data).game (fun _ => 0) p = .pure (some (Fresh24.W24Link.Row.result (m.fold 0).row)) := by
  refine checkLevel_sound (tier₁ s read data) a (by change 166 ≤ 252; decide)
    (by change 308 ≤ 734; decide) ?_
  change checkLevel (tier₁ s claims id) x answers (data (p.wire 252)) (fun _ => 0)
    (some (Fresh24.W24Link.Row.result (m.fold 0).row))
  rw [a.released _ (by decide)]
  exact ok.level₁

theorem replay₂ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    380 ≤ p.rest.length ∧ (tier₂ s read data).Decodes p ∧
      (tier₂ s read data).game (fun _ => 0) p = .pure (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 1).row) (Prod.snd (m.fold 1).row))) := by
  refine checkLevel_sound (tier₂ s read data) a (by change 166 ≤ 308; decide)
    (by change 380 ≤ 734; decide) ?_
  change checkLevel (tier₂ s claims id) x answers (data (p.wire 308)) (fun _ => 0)
    (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 1).row) (Prod.snd (m.fold 1).row)))
  rw [a.released _ (by decide)]
  exact ok.level₂

theorem replay₃ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    465 ≤ p.rest.length ∧ (tier₃ s read data).Decodes p ∧
      (tier₃ s read data).game (fun _ => 0) p = .pure (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 2).row) (Prod.snd (m.fold 2).row))) := by
  refine checkLevel_sound (tier₃ s read data) a (by change 166 ≤ 380; decide)
    (by change 465 ≤ 734; decide) ?_
  change checkLevel (tier₃ s claims id) x answers (data (p.wire 380)) (fun _ => 0)
    (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 2).row) (Prod.snd (m.fold 2).row)))
  rw [a.released _ (by decide)]
  exact ok.level₃

theorem replay₄ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    546 ≤ p.rest.length ∧ (tier₄ s read data).Decodes p ∧
      (tier₄ s read data).game (fun _ => 0) p = .pure (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 3).row) (Prod.snd (m.fold 3).row))) := by
  refine checkLevel_sound (tier₄ s read data) a (by change 166 ≤ 465; decide)
    (by change 546 ≤ 734; decide) ?_
  change checkLevel (tier₄ s claims id) x answers (data (p.wire 465)) (fun _ => 0)
    (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 3).row) (Prod.snd (m.fold 3).row)))
  rw [a.released _ (by decide)]
  exact ok.level₄

theorem replay₅ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    640 ≤ p.rest.length ∧ (tier₅ s read data).Decodes p ∧
      (tier₅ s read data).game (fun _ => 0) p = .pure (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 4).row) (Prod.snd (m.fold 4).row))) := by
  refine checkLevel_sound (tier₅ s read data) a (by change 166 ≤ 546; decide)
    (by change 640 ≤ 734; decide) ?_
  change checkLevel (tier₅ s claims id) x answers (data (p.wire 546)) (fun _ => 0)
    (some (Fresh24.W24Link.Row.tensor (Prod.fst (m.fold 4).row) (Prod.snd (m.fold 4).row)))
  rw [a.released _ (by decide)]
  exact ok.level₅

theorem replay₆ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    734 ≤ p.rest.length ∧ (tier₆ s read data).Decodes p ∧
      (tier₆ s read data).game (fun _ => 0) p = .pure (some (m.last.tensor m.scale)) := by
  refine checkLevel_sound (tier₆ s read data) a (by change 166 ≤ 640; decide)
    (by change 734 ≤ 734; decide) ?_
  change checkLevel (tier₆ s claims id) x answers (data (p.wire 640)) (fun _ => 0)
    (some (m.last.tensor m.scale))
  rw [a.released _ (by decide)]
  exact ok.level₆

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.replay₁
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.replay₂
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.replay₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.replay₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.replay₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.replay₆
