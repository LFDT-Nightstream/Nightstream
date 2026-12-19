import K30Report
import K30TowerV27

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.K30.V27

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30V27

noncomputable section

def schedule : Schedule :=
  ⟨root, level₁, [.coefficient level₂ 51, .coefficient level₃ 51, .coefficient level₄ 31,
    .euclidean level₅ norm₅, .euclidean level₆ norm₆], terminal, normTerminal⟩

abbrev Supply := Fin (2 ^ 23) → Zq

theorem fits : (∀ i ∈ schedule.views, i.size ≤ 2 ^ 23) ∧
    ∃ i ∈ schedule.views, i.size = 2 ^ 23 := by decide

variable (s : Supply)

def flat : Table := fun i => if h : i < 2 ^ 23 then s ⟨i, h⟩ else 0

def registry := commit (Key.ofSetup s (level₁.shape 0)) (flat s)

theorem pad : (level₁.shape 0).pad (flat s) = flat s := by
  funext i
  change (if i / (256 * 256) < 128 then flat s i else 0) = flat s i
  split
  · rfl
  · exact (dite_eq_right (by omega : ¬i < 2 ^ 23) : flat s i = 0).symm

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
end ProtogaLattice.Akita.K30.V27

#audit_axioms ProtogaLattice.Akita.K30.V27.fits
#audit_axioms ProtogaLattice.Akita.K30.V27.pad
#audit_axioms ProtogaLattice.Akita.K30.V27.shared
