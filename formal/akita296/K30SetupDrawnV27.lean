import K30OpeningV27
import K30SetupIndices

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.K30.V27

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30V27
open scoped BigOperators

noncomputable section

abbrev Coord := Fin 2048

theorem occurrences : schedule.views.length = 54 := by decide

def index := coordinates (size := 2048) root (by rw [Fin.sum_univ_succ, Fin.sum_univ_two]; decide)
def index₁ := coordinates (size := 2048) level₁ (by rw [Fin.sum_univ_two]; decide)
def index₂ : Fin level₂.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₃ : Fin level₃.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₄ : Fin level₄.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₅ : Fin level₅.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def index₆ : Fin level₆.shape.blocks ↪ Coord := Fin.castLEEmb (by decide)
def indexL : Fin terminal.blocks ↪ Coord := Fin.castLEEmb (by decide)

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire : Type} {total : ℕ} (s : Supply) (o : Tower E Wire Coord total) (start : ℕ)

def indexed : Tower E Wire Coord total :=
  { o with
    block := index
    block₁ := index₁
    block₂ := index₂
    block₃ := index₃
    block₄ := index₄
    block₅ := index₅
    block₆ := index₆
    terminal := { o.terminal with block := indexL, start := start + 586 } }

theorem slots : 28 ≤ Fintype.card Coord := by rw [Fintype.card_fin]; decide

theorem drawn (read : Reader Wire) (room : start + 586 < total) :
    (pin s (indexed o start)).Drawn (shared s (indexed o start)) read start :=
  ⟨index.injective, index₁.injective, ⟨flat s, rfl, (pad s).symm, rfl⟩, index₂.injective,
    index₃.injective, index₄.injective, index₅.injective, index₆.injective, rfl, room,
    indexL.injective, rfl⟩

end
end ProtogaLattice.Akita.K30.V27

#audit_axioms ProtogaLattice.Akita.K30.V27.occurrences
#audit_axioms ProtogaLattice.Akita.K30.V27.slots
#audit_axioms ProtogaLattice.Akita.K30.V27.drawn
