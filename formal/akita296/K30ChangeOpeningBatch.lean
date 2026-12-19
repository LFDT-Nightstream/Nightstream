import K30ChangeOpeningReplays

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

theorem batch₀ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    165 < p.rest.length ∧ RootLinked (tier₀ s read data) 165 (tower s read data).commit
      (tower s read data).value (tower s read data).place
      ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 165 read (tower s read data).value (tower s read data).place).weights p) p := by
  have h := ok.root
  have weight : (claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 165 read (tower s read data).value (tower s read data).place).weights p = m.weight := by
    unfold Root.weights
    simp only [claimsRoot,a.recorded 165 (by decide),Option.map_some,Option.getD_some]
    exact h.2.symm
  rw [weight]
  refine ⟨Nat.lt_of_lt_of_le (by decide) a.length,?_,?_,?_,?_,_,a.recorded 165 (by decide),h.1⟩
  · change ((data (p.wire 166)).rootClaim).payload = (data (p.wire 165)).commit
    rw [a.released _ (by decide), a.released _ (by decide)]
    funext g; fin_cases g <;> rfl
  · change ((data (p.wire 166)).rootClaim).weight = m.weight
    rw [a.released _ (by decide)]
    rfl
  · change ((data (p.wire 166)).rootClaim).value =
      ∑ g, m.weight g * ((data (p.wire 165)).row g).value
    rw [a.released _ (by decide), a.released _ (by decide)]
    rfl
  · intro g
    let r := m.row g
    refine ⟨List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,List.ofFn r.tail,?_,?_,?_,?_,?_,?_⟩
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · change ((data (p.wire 166)).rootClaim).point g = _
      rw [a.released _ (by decide)]
      rfl
    · change ((data (p.wire 165)).row g).coords = _
      rw [a.released _ (by decide)]
      rfl

theorem batch₁ (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers) :
    251 < p.rest.length ∧ RootLinked (tier₁ s read data) 251 (tower s read data).commits
      (tower s read data).values (tower s read data).places
      ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 251 read (tower s read data).values (tower s read data).places).weights p) p := by
  have h := ok.offload
  have weight : (claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 251 read (tower s read data).values (tower s read data).places).weights p = m.weight₁ := by
    unfold Root.weights
    simp only [claimsRoot,a.recorded 251 (by decide),Option.map_some,Option.getD_some]
    exact h.2.symm
  rw [weight]
  refine ⟨Nat.lt_of_lt_of_le (by decide) a.length,?_,?_,?_,?_,_,a.recorded 251 (by decide),h.1⟩
  · change ((data (p.wire 252)).offloadClaim (r := .v29w29) (tower s read data).registry).payload = (data (p.wire 251)).commits (r := .v29w29) (tower s read data).registry
    rw [a.released _ (by decide), a.released _ (by decide)]
    rfl
  · change ((data (p.wire 252)).offloadClaim (r := .v29w29) (tower s read data).registry).weight = m.weight₁
    rw [a.released _ (by decide)]
    rfl
  · change ((data (p.wire 252)).offloadClaim (r := .v29w29) (tower s read data).registry).value =
      ∑ g, m.weight₁ g * ((data (p.wire 251)).row₁ g).value
    rw [a.released _ (by decide), a.released _ (by decide)]
    rfl
  · intro g
    let r := m.row₁ g
    refine ⟨List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,List.ofFn r.tail,?_,?_,?_,?_,?_,?_⟩
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · change ((data (p.wire 252)).offloadClaim (r := .v29w29) (tower s read data).registry).point g = _
      rw [a.released _ (by decide)]
      rfl
    · change ((data (p.wire 251)).row₁ g).coords = _
      rw [a.released _ (by decide)]
      rfl

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.batch₀
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.batch₁
