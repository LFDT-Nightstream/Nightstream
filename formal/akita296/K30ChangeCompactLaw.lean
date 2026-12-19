import W24RecordedLookup
import K30ChangeCompactResolve

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Compact

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

noncomputable section

abbrev Experiment (D : Deployment) (M : Type) (B A : Type) := Digest.Run (Point D M) B Input DigestValue A

variable {D : Deployment} {M : Type} {A B R : Type}

def positions : Point D M ⊕ Input → List DigestValue
  | .inl p => p.tagE.toList ++ p.tagT.toList
  | .inr _ => []

def Clean (run : Digest.Run (Point D M) B Input DigestValue A) (fs : Point D M → B) (hash : Hash) : Prop :=
  ¬ Digest.Run.Collided fs hash run ∧ ¬ Digest.Run.Guessed fs positions hash run

theorem positions_le (p : Point D M) : (positions (.inl p)).length ≤ 2 := by
  rcases p with ⟨key, _ | e, _ | t⟩ <;> simp [positions]

theorem bad_le [Finite M] (run : Digest.Run (Point D M) B Input DigestValue A) (bounded : run.Bound (2 ^ 20 + 735) (2 ^ 20 + 2))
    (fs : Point D M → B) :
    (𝔼 hash : Hash, if Digest.Run.Collided fs hash run ∨
        Digest.Run.Guessed fs positions hash run then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200 := by
  refine (Digest.Run.terminal_le fs positions positions_le (fun _ => rfl) bounded).trans ?_
  rw [Replay.Bytes.card_bytes, Nat.choose_two_right]
  norm_num

variable [Finite M] [Fintype B] [Nonempty B]

section Projection

variable [Fintype R] [Nonempty R] (φ : Point D M → R × B → B)
  (fibres : ∀ point value, Nat.card {x // φ point x = value} = Fintype.card R)

include fibres

theorem clean_law (run : Digest.Run (Point D M) B Input DigestValue A) (hash : Hash) (score : Hash → A → Prop) :
    (𝔼 fs : Point D M → B,
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0) =
    𝔼 table : Key D M → R, 𝔼 aux : Point D M → B,
      let fs := oracle resolve φ table aux hash run []
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0 := by
  symm
  refine oracle_law resolve φ (back := back hash) hash (resolves hash) fibres
    run [] (by simp) (fun fs =>
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0) ?_
  intro fs other same
  have clean : Clean run fs hash ↔ Clean run other hash :=
    and_congr (not_congr (Digest.Run.collided_congr same))
      (not_congr (Digest.Run.guessed_congr positions same))
  rw [clean, Digest.Run.eval_congr same]

theorem simulation (run : Digest.Run (Point D M) B Input DigestValue A) (bounded : run.Bound (2 ^ 20 + 735) (2 ^ 20 + 2))
    (score : Hash → A → Prop) :
    (𝔼 hash : Hash, 𝔼 fs : Point D M → B,
      if score hash (run.eval fs hash) then (1 : ℝ) else 0) ≤
    1 / 2 ^ 200 + 𝔼 hash : Hash, 𝔼 table : Key D M → R, 𝔼 aux : Point D M → B,
      let fs := oracle resolve φ table aux hash run []
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0 := by
  calc
    _ ≤ 𝔼 hash : Hash, 𝔼 fs : Point D M → B,
          ((if Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
            then (1 : ℝ) else 0) +
          (if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0)) := by
      refine Finset.expect_le_expect fun hash _ => Finset.expect_le_expect fun fs _ => ?_
      by_cases bad : Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
      · rw [ite_eq_left bad]
        split <;> split <;> norm_num
      · have clean : Clean run fs hash := not_or.mp bad
        simp only [ite_eq_right bad, clean, true_and, zero_add, le_refl]
    _ = (𝔼 hash : Hash, 𝔼 fs : Point D M → B,
          if Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
            then (1 : ℝ) else 0) +
        (𝔼 hash : Hash, 𝔼 fs : Point D M → B,
          if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0) := by
      simp only [Finset.expect_add_distrib]
    _ ≤ _ := by
      refine add_le_add ?_ (le_of_eq (Finset.expect_congr rfl fun hash _ => clean_law φ fibres run hash score))
      rw [Finset.expect_comm]
      exact (Finset.expect_le_expect fun fs _ => bad_le run bounded fs).trans (by simp)

end Projection

end
end ProtogaLattice.Akita.K30.Change.Compact

#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.positions_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.bad_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.clean_law
#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.simulation
