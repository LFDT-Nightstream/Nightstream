import W24LaneHash

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.Starstream.LaneHash

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec.Memory
open Fin.CommRing

noncomputable section

abbrev StateInput (n : ℕ) := (Fin n → F) × (Fin 42 → F)
abbrev Chunks := List (Fin Poseidon2.rate → F)

def stateFrame {n : ℕ} (x : StateInput n) : Chunks :=
  blockChunks [textWords "ProtogaLattice/Nebula/v1/state", List.ofFn x.1, List.ofFn x.2]

def rawDigest (words : Chunks) : Digest :=
  squeezeDigest (words.foldl
    (fun s chunk => Poseidon2.absorbBlock s (List.ofFn chunk)) Transcript.initialState)

structure StatePair where
  left : Chunks
  right : Chunks

def StatePair.Wins (p : StatePair) :=
  p.left ≠ p.right ∧ rawDigest p.left = rawDigest p.right

instance (p : StatePair) : Decidable p.Wins := by
  unfold StatePair.Wins
  infer_instance

def candidate {n : ℕ} (xy : StateInput n × StateInput n) : StatePair :=
  ⟨stateFrame xy.1, stateFrame xy.2⟩

private theorem vectorBlock {n : ℕ} {x y : Fin n → F}
    (eq : chunks (block (List.ofFn x)) = chunks (block (List.ofFn y))) : x = y := by
  have same := chunks_injective (by simp) eq
  exact List.ofFn_injective (List.cons.inj same).2

/-- The two candidate states have identical application widths and 42 carry
words. Equal chunk sequences therefore split at the same boundaries, even
without a bound on the natural number encoded in the length word. -/
theorem stateFrame_injective (n : ℕ) : Function.Injective (stateFrame (n := n)) := by
  intro x y eq
  simp only [stateFrame, blockChunks_cons, List.append_cancel_left_eq] at eq
  obtain ⟨app, rest⟩ := List.append_inj eq (by simp [chunks_length])
  obtain ⟨carry, _⟩ := List.append_inj rest (by simp [chunks_length])
  exact Prod.ext (vectorBlock app) (vectorBlock carry)

theorem raw_eq {n : ℕ} (x : StateInput n) (j : Fin 4) :
    rawDigest (stateFrame x) j =
      (stateWords (List.ofFn x.1) (List.ofFn x.2)).getD j 0 := by
  unfold stateWords digestWords absorbed
  rw [absorbBlocks_eq]
  rw [List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; exact j.isLt), List.getElem_ofFn]
  rfl

variable (st : Statement) (c : Fin 3)

/-- Prefer an actual collision at the initial state. Otherwise emit the final
pair. Both candidates are recomputed from the reported field words. -/
def statePair : LaneReport st c → Option StatePair
  | .lane .. => none
  | .memory first last _ _ =>
    some (if (candidate first).Wins then candidate first else candidate last)

def StateWin (r : LaneReport st c) : Prop :=
  ∃ pair, statePair st c r = some pair ∧ pair.Wins

theorem candidate_wins
    (x y : StateInput (st.registered.frame.run c).app.width)
    (collision : (memory st c).binding.Collision x y) : (candidate (x, y)).Wins := by
  refine ⟨fun eq => collision.1 (stateFrame_injective _ eq), funext fun j => ?_⟩
  change rawDigest (stateFrame x) j = rawDigest (stateFrame y) j
  rw [raw_eq, raw_eq]
  exact congrFun collision.2 j

theorem stateHit (r : LaneReport st c) (hit : Application.StateHit (memory st c) r) :
    StateWin st c r := by
  cases r with
  | lane => exact False.elim hit
  | memory first last _ _ =>
    refine ⟨_, rfl, ?_⟩
    split
    · assumption
    · rename_i bad
      exact candidate_wins st c _ _ (Or.resolve_left hit fun h => bad (candidate_wins st c _ _ h))

theorem stateOfReports {w : Table}
    (hit : Application.StateHit (memory st c) (reports st w c)) :
    StateWin st c (reports st w c) :=
  stateHit st c _ hit

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.LaneHash.stateFrame_injective
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.LaneHash.raw_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.LaneHash.stateHit
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.LaneHash.stateOfReports
end
end ProtogaLattice.Akita.Fresh24.Starstream.LaneHash
