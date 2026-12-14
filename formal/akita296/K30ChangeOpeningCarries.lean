import K30ChangeOpeningBatch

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

theorem carry₀ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    (tier₀ s read data).Offloaded (o).commits (o).values (o).places (o).registry (o).commit₁ p := by
  obtain ⟨le,dec,h⟩ := replay₀ s read data a ok
  refine ⟨le,dec,(m.row₁ 1).coords,(m.row₁ 1).value,(m.row₁ 0).coords,(m.row₁ 0).value,h,?_,?_,rfl,?_⟩
  · change (fun g => ((data (p.wire 251)).row₁ g).coords) = _
    rw [a.released _ (by decide)]
    funext g; fin_cases g <;> rfl
  · change (fun g => ((data (p.wire 251)).row₁ g).value) = _
    rw [a.released _ (by decide)]
    funext g; fin_cases g <;> rfl
  · change (data (p.wire 251)).commit₁ = (data (p.wire 167)).commit₁
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₁ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    (tier₁ s read data).Linked (tier₂ s read data) (o).commit₂ p := by
  obtain ⟨le,dec,h⟩ := replay₁ s read data a ok
  let r : Readers.Packed E level₂.opening := (m.fold 0).row
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,List.ofFn r.tail,r.value,h,
    ?_,?_,?_,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change ((data (p.wire 308)).fold 0).payload = ((data (p.wire 253)).fold 0).payload
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl
  · change (Fresh24.W24Link.Row.segment ((data (p.wire 308)).fold 0).row level₂.opening) = _
    rw [a.released _ (by decide)]
    rfl
  · change Fresh24.W24Link.Row.value (a := 1) (b := 6) (c := 11) (d := 7)
      ((data (p.wire 308)).fold 0).row = _
    rw [a.released _ (by decide)]
    rfl

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.carry₀
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.carry₁
