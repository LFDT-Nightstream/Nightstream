import K30CostBounds
import K30SetupIndices
import K30TowerV30W29

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 3000000

namespace ProtogaLattice.Akita.K30.V30W29

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30V30W29
open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Checkpoint
open scoped BigOperators

noncomputable section

def schedule : Schedule :=
  ⟨root, level₁, [.coefficient level₂ 51, .euclidean level₃ norm₃, .coefficient level₄ 31,
    .euclidean level₅ norm₅, .euclidean level₆ norm₆], terminal, normTerminal⟩

abbrev Supply := Fin (2 ^ 24) → Zq

theorem fits : (∀ i ∈ schedule.views, i.size ≤ 2 ^ 24) ∧
    ∃ i ∈ schedule.views, i.size = 15728640 := by decide

section
variable (s : Supply)

def flat : Table := fun i => if h : i < 2 ^ 24 then s ⟨i, h⟩ else 0

def registry := commit (Key.ofSetup s (level₁.shape 0)) (flat s)

theorem pad : (level₁.shape 0).pad (flat s) = flat s := by
  funext i
  change (if i / (256 * 512) < 128 then flat s i else 0) = flat s i
  split
  · rfl
  · exact (dite_eq_right (by omega : ¬i < 2 ^ 24) : flat s i = 0).symm

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]
  {Wire Coord : Type} {total : ℕ} (o : Tower E Wire Coord total)

/-- Akita (35), (136) and Lemma 9.1. All keys, including both compression
paths and the terminal matrix, use the vector committed at the offload. -/
def pin : Tower E Wire Coord total :=
  { o with
    key := fun g => Key.ofSetup s (root.shape g)
    openKey := Batch.OpenKey.ofSetup s root
    flat := flat s
    key₁ := fun g => Key.ofSetup s (level₁.shape g)
    openKey₁ := Batch.OpenKey.ofSetup s level₁
    registry := (registry s).1
    reference := (registry s).2
    key₂ := Key.ofSetup s level₂.shape
    openKey₂ := OpeningKey.ofSetup s level₂.opening
    key₃ := Key.ofSetup s level₃.shape
    openKey₃ := OpeningKey.ofSetup s level₃.opening
    key₄ := Key.ofSetup s level₄.shape
    openKey₄ := OpeningKey.ofSetup s level₄.opening
    key₅ := Key.ofSetup s level₅.shape
    openKey₅ := OpeningKey.ofSetup s level₅.opening
    key₆ := Key.ofSetup s level₆.shape
    openKey₆ := OpeningKey.ofSetup s level₆.opening
    terminal := { o.terminal with
      matrix := (Key.ofSetup s terminal).inner
      decode := Replay.CodeSlot.kept64 } }

theorem shared : (pin s o).Shared := by
  have eq : (fun i : Fin (2 ^ setupVars) => (pin s o).flat i) = s := by
    funext i
    exact dite_eq_left i.isLt
  unfold Tower.Shared
  rw [eq]
  exact ⟨fun _ => ⟨rfl, rfl⟩, rfl⟩

end

section

def loss (E : Type) [Fintype E] : ℝ :=
  1670539 / (4096 * Fintype.card E) + ((2531 : ℕ) : ℝ) * (8 / (fieldModulus : ℝ) ^ 2)

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {total : ℕ}
  (s : Supply) (o : Tower E Wire Coord total) (read : Reader Wire) (start : ℕ)
  {accept : Prefix Wire (Option Coord → Replay.CodeSlot E) total → Prop}

def engine (drawn : (pin s o).Drawn (shared s o) read start) (slots : 28 ≤ Fintype.card Coord)
    (linked : ∀ point, accept point → (pin s o).links (shared s o) read start point) :
    Opening.Engine schedule s start o.commit o.value o.place accept (loss E) 2540 3758027792449536 :=
  let c := (pin s o).body (shared s o) read start accept
  let proof := Tower.suffix drawn slots linked
  ⟨_, _, _, c, c.chargeFrom start, by
    obtain ⟨_, h, -⟩ := proof
    rw [h.errorSum]
    exact h, rfl, drawn.fits, by
    obtain ⟨_, h, bound⟩ := proof
    rw [h.errorSum]
    exact bound⟩

def standalone (drawn : (pin s o).Drawn (shared s o) read start)
    (slots : 28 ≤ Fintype.card Coord) :=
  engine s o read start drawn slots (accept := (pin s o).links (shared s o) read start) (fun _ h => h)

end

section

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
    terminal := { o.terminal with block := indexL, start := start + 610 } }

theorem slots : 28 ≤ Fintype.card Coord := by rw [Fintype.card_fin]; decide

theorem drawn (read : Reader Wire) (room : start + 610 < total) :
    (pin s (indexed o start)).Drawn (shared s (indexed o start)) read start :=
  ⟨index.injective, index₁.injective, ⟨flat s, rfl, (pad s).symm, rfl⟩, index₂.injective,
    index₃.injective, index₄.injective, index₅.injective, index₆.injective, rfl, room,
    indexL.injective, rfl⟩

end

section

theorem loss_le (E : Type) [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] :
    loss E ≤ 1 / 2 ^ 110 := by
  rw [loss, Key20.card_field]
  norm_num [fieldModulus]

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire : Type} (s : Supply) (start : ℕ) (o : Tower E Wire Coord (start + 611)) (read : Reader Wire)

def opening :=
  standalone s (indexed o start) read start (drawn s o start read (Nat.lt_succ_self _)) slots

end
end
end ProtogaLattice.Akita.K30.V30W29

#audit_axioms ProtogaLattice.Akita.K30.V30W29.fits
#audit_axioms ProtogaLattice.Akita.K30.V30W29.pad
#audit_axioms ProtogaLattice.Akita.K30.V30W29.shared
#audit_axioms ProtogaLattice.Akita.K30.V30W29.engine
#audit_axioms ProtogaLattice.Akita.K30.V30W29.standalone
#audit_axioms ProtogaLattice.Akita.K30.V30W29.occurrences
#audit_axioms ProtogaLattice.Akita.K30.V30W29.slots
#audit_axioms ProtogaLattice.Akita.K30.V30W29.drawn
#audit_axioms ProtogaLattice.Akita.K30.V30W29.loss_le
#audit_axioms ProtogaLattice.Akita.K30.V30W29.opening
