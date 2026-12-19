import K30ChangeOpeningCarries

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
variable {W : Type} (s : Supply) (read : Reader W) (data : W → Msg)
    {x : ℕ → Page} {m : Msg} {answers : Replies} {p : Path E W maxStages}

local notation "o" => tower s read data

theorem carry₂ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    (tier₂ s read data).TraceLinked (tier₃ s read data) quarter₃ (o).commit₃ p := by
  obtain ⟨le,dec,h⟩ := replay₂ s read data a ok
  let pair : Readers.Tensor E level₃.shape × E := (m.fold 1).row
  let r := pair.1
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,pair.2,r.value,
    (m.fold 1).opening,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change Readers.Fold.claim (Readers.quarters .v29w29 1) ((data (p.wire 380)).fold 1) =
      TraceClaim.ofPoint quarter₃ ((data (p.wire 309)).fold 1).payload (m.fold 1).opening
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) pair.2 r.value
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₃ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    (tier₃ s read data).TraceLinked (tier₄ s read data) quarter₄ (o).commit₄ p := by
  obtain ⟨le,dec,h⟩ := replay₃ s read data a ok
  let pair : Readers.Tensor E level₄.shape × E := (m.fold 2).row
  let r := pair.1
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,pair.2,r.value,
    (m.fold 2).opening,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change Readers.Fold.claim (Readers.quarters .v29w29 2) ((data (p.wire 465)).fold 2) =
      TraceClaim.ofPoint quarter₄ ((data (p.wire 381)).fold 2).payload (m.fold 2).opening
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) pair.2 r.value
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₄ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    (tier₄ s read data).TraceLinked (tier₅ s read data) quarter₅ (o).commit₅ p := by
  obtain ⟨le,dec,h⟩ := replay₄ s read data a ok
  let pair : Readers.Tensor E level₅.shape × E := (m.fold 3).row
  let r := pair.1
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,pair.2,r.value,
    (m.fold 3).opening,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change Readers.Fold.claim (Readers.quarters .v29w29 3) ((data (p.wire 546)).fold 3) =
      TraceClaim.ofPoint quarter₅ ((data (p.wire 466)).fold 3).payload (m.fold 3).opening
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) pair.2 r.value
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₅ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    (tier₅ s read data).TraceLinked (tier₆ s read data) quarter₆ (o).commit₆ p := by
  obtain ⟨le,dec,h⟩ := replay₅ s read data a ok
  let pair : Readers.Tensor E level₆.shape × E := (m.fold 4).row
  let r := pair.1
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,pair.2,r.value,
    (m.fold 4).opening,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change Readers.Fold.claim (Readers.quarters .v29w29 4) ((data (p.wire 640)).fold 4) =
      TraceClaim.ofPoint quarter₆ ((data (p.wire 547)).fold 4).payload (m.fold 4).opening
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) pair.2 r.value
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₆ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    Terminal.Linked (tier₆ s read data) (o).terminal quarter₇ (o).stateOf p := by
  obtain ⟨le,dec,h⟩ := replay₆ s read data a ok
  let r := m.last
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,m.scale,r.value,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change (data ((p.take 734).wire 734)).terminalStatement (supply .v29w29 s) =
      TerminalStatement.ofPoint quarter₇ (o).terminal.matrix (data (p.wire 641)).state
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) m.scale r.value
    rw [Prefix.wire_take le_rfl,a.released _ (by decide),a.released _ (by decide)]
    rfl

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.carry₂
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.carry₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.carry₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.carry₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.carry₆
