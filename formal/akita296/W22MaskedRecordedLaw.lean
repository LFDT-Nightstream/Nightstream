import W24RecordedLookup
import W22MaskedAddressComplete

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

noncomputable section

abbrev Experiment (r : Early.Registered) (B A : Type) := Digest.Run (Point r) B Input DigestValue A

variable {r : Early.Registered} {A B R : Type}

def positions : Point r ⊕ Input → List DigestValue
  | .inl p => p.tagE.toList ++ p.tagT.toList
  | .inr _ => []

def Clean (run : Digest.Run (Point r) B Input DigestValue A) (fs : Point r → B) (hash : Hash) : Prop :=
  ¬ Digest.Run.Collided fs hash run ∧ ¬ Digest.Run.Guessed fs positions hash run

theorem positions_le (p : Point r) : (positions (.inl p)).length ≤ 2 := by
  rcases p with ⟨key, _ | e, _ | t⟩ <;> simp [positions]

theorem bad_le (run : Digest.Run (Point r) B Input DigestValue A) (bounded : run.Bound (2 ^ 20 + 507) (2 ^ 20 + 2))
    (fs : Point r → B) :
    (𝔼 hash : Hash, if Digest.Run.Collided fs hash run ∨
        Digest.Run.Guessed fs positions hash run then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200 := by
  refine (Digest.Run.terminal_le fs positions positions_le (fun _ => rfl) bounded).trans ?_
  rw [Replay.Bytes.card_bytes, Nat.choose_two_right]
  norm_num

variable [Fintype B] [Nonempty B]

section Projection

variable [Fintype R] [Nonempty R] (φ : Point r → R × B → B)
  (fibres : ∀ point value, Nat.card {x // φ point x = value} = Fintype.card R)

include fibres

theorem clean_law (run : Digest.Run (Point r) B Input DigestValue A) (hash : Hash) (score : Hash → A → Prop) :
    (𝔼 fs : Point r → B,
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0) =
    𝔼 table : Key r → R, 𝔼 aux : Point r → B,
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

theorem simulation (run : Digest.Run (Point r) B Input DigestValue A) (bounded : run.Bound (2 ^ 20 + 507) (2 ^ 20 + 2))
    (score : Hash → A → Prop) :
    (𝔼 hash : Hash, 𝔼 fs : Point r → B,
      if score hash (run.eval fs hash) then (1 : ℝ) else 0) ≤
    1 / 2 ^ 200 + 𝔼 hash : Hash, 𝔼 table : Key r → R, 𝔼 aux : Point r → B,
      let fs := oracle resolve φ table aux hash run []
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0 := by
  calc
    _ ≤ 𝔼 hash : Hash, 𝔼 fs : Point r → B,
          ((if Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
            then (1 : ℝ) else 0) +
          (if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0)) := by
      refine Finset.expect_le_expect fun hash _ => Finset.expect_le_expect fun fs _ => ?_
      by_cases bad : Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
      · rw [ite_eq_left bad]
        split <;> split <;> norm_num
      · have clean : Clean run fs hash := not_or.mp bad
        simp only [ite_eq_right bad, clean, true_and, zero_add, le_refl]
    _ = (𝔼 hash : Hash, 𝔼 fs : Point r → B,
          if Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
            then (1 : ℝ) else 0) +
        (𝔼 hash : Hash, 𝔼 fs : Point r → B,
          if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0) := by
      simp only [Finset.expect_add_distrib]
    _ ≤ _ := by
      refine add_le_add ?_ (le_of_eq (Finset.expect_congr rfl fun hash _ => clean_law φ fibres run hash score))
      rw [Finset.expect_comm]
      exact (Finset.expect_le_expect fun fs _ => bad_le run bounded fs).trans (by simp)

end Projection

theorem simulation_key (φ : Key r → TypedReply × B → B)
    (fibres : ∀ key value, Nat.card {x // φ key x = value} = Fintype.card TypedReply)
    (run : Digest.Run (Point r) B Input DigestValue A) (bounded : run.Bound (2 ^ 20 + 507) (2 ^ 20 + 2))
    (score : Hash → A → Prop) :
    (𝔼 hash : Hash, 𝔼 fs : Point r → B,
      if score hash (run.eval fs hash) then (1 : ℝ) else 0) ≤
    1 / 2 ^ 200 + 𝔼 hash : Hash, 𝔼 table : Key r → TypedReply, 𝔼 aux : Point r → B,
      let fs := oracle resolve (fun p => φ p.base) table aux hash run []
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0 :=
  simulation (fun p => φ p.base) (fun p => fibres p.base) run bounded score

end
end ProtogaLattice.Akita.W22.Short

#audit_axioms ProtogaLattice.Akita.W22.Short.positions_le
#audit_axioms ProtogaLattice.Akita.W22.Short.bad_le
#audit_axioms ProtogaLattice.Akita.W22.Short.clean_law
#audit_axioms ProtogaLattice.Akita.W22.Short.simulation
#audit_axioms ProtogaLattice.Akita.W22.Short.simulation_key
