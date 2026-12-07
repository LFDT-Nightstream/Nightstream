import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Candidate

/-!
# Checking v1 public-coin paths and reading retry candidates through the admitted replay machine
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Replay

open Protocols.IVC AdaptiveFoldGame

def answers (t : Transcript) : Strategy where
  rp _ := {
    sc := fun _ _ _ i _ => t.rounds i
    v1 := fun _ _ _ _ => t.freshValues
    v0 := fun _ _ _ _ => t.runningValues
    Y1 := fun _ _ _ _ _ => t.freshClaims
    Y0 := fun _ _ _ _ _ => t.runningClaims }
  fold _ := {
    F := fun _ => t.foldCoefficients
    G := fun _ _ => t.foldPolynomial
    out := fun _ _ _ => t.opening }

def checks (seed : List UInt8) (s : Statement seed) (y : Path) (t : Transcript) :=
  accepts seed s (answers t) y

theorem check_eq (seed : List UInt8) (s : Statement seed) (pr : Strategy) (y : Path) :
    checks seed s y (transcript pr y) ↔ accepts seed s pr y := by
  rcases y with ⟨⟨⟨⟨a,b,g,r⟩,l⟩,sig⟩,d,f,c⟩
  rfl

def input (wire : Wire) {bits : ℕ → ℕ} (seed : List UInt8) (r : Fin (bits (seedBits seed).length) → Bool) (y : Path) :=
  extractorInput (extractorInput (seedBits seed) (List.ofFn r)) (wire.path.encode y)

def read (wire : Wire) {bits : ℕ → ℕ} (play : Run (fun _ => 0)) (seed : List UInt8)
    (r : Fin (bits (seedBits seed).length) → Bool) (y : Path) :=
  wire.transcript.decode (play (input (bits := bits) wire seed r y) Fin.elim0)

theorem admitted_replay {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) (choose play : MachineProfile)
    (admitted : A.admitted wire choose play) :
    ∃ replay : Run (fun _ => 0), play.Admits (fun _ => 0) replay ∧
      ∀ seed r y, read (bits := bits) wire replay seed r y = some (transcript (A.strategy seed r) y) ∧
        ((read (bits := bits) wire replay seed r y).any (fun t => by classical exact decide (checks seed (A.statement seed r) y t)) =
          true ↔ accepts seed (A.statement seed r) (A.strategy seed r) y) := by
  classical
  obtain ⟨replay,budget,agreement⟩ := admitted.2
  refine ⟨replay,budget,?_⟩
  intro seed r y
  have ok : read (bits := bits) wire replay seed r y = some (transcript (A.strategy seed r) y) := by
    unfold read input
    rw [agreement]
    exact (wire.transcript.canonical _ _).mpr rfl
  refine ⟨ok,?_⟩
  simp only [ok,Option.any_some,decide_eq_true_eq]
  exact check_eq seed (A.statement seed r) (A.strategy seed r) y

end ProtogaLattice.Exec.IVC.InteractiveGame.Replay
