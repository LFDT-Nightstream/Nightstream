import W24RecordedLookup
import W24MaskedAddressComplete
import W24Padded

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Experiment (Id A : Type) := Digest.Run (Point Id) Padded.Block Input DigestValue A

variable {Id A : Type}

def select (_ : Point Id) (x : Padded.Block × Padded.Block) : Padded.Block := x.1

def positions : Point Id ⊕ Input → List DigestValue
  | .inl p => p.tagE.toList ++ p.tagT.toList
  | .inr _ => []

def Clean (run : Experiment Id A) (fs : Point Id → Padded.Block) (hash : Hash) : Prop :=
  ¬ Digest.Run.Collided fs hash run ∧ ¬ Digest.Run.Guessed fs positions hash run

theorem select_fibres (point : Point Id) (value : Padded.Block) :
    Nat.card {x // select point x = value} = Fintype.card Padded.Block :=
  (Nat.card_congr
    { toFun := fun x => ⟨x.1.swap, x.2⟩
      invFun := fun x => ⟨x.1.swap, x.2⟩
      left_inv := fun _ => rfl
      right_inv := fun _ => rfl }).trans (card_snd_fibre Padded.Block value)

theorem positions_le (p : Point Id) : (positions (.inl p)).length ≤ 2 := by
  rcases p with ⟨key, _ | e, _ | t⟩ <;> simp [positions]

theorem bad_le (run : Experiment Id A) (bounded : run.Bound 1591 1025)
    (fs : Point Id → Padded.Block) :
    (𝔼 hash : Hash, if Digest.Run.Collided fs hash run ∨
        Digest.Run.Guessed fs positions hash run then (1 : ℝ) else 0) ≤ 1 / 2 ^ 200 := by
  refine (Digest.Run.terminal_le fs positions positions_le (fun _ => rfl) bounded).trans ?_
  rw [Replay.Bytes.card_bytes, Nat.choose_two_right]
  norm_num

variable [Finite Id]

theorem clean_law (run : Experiment Id A) (hash : Hash) (score : Hash → A → Prop) :
    (𝔼 fs : Point Id → Padded.Block,
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0) =
    𝔼 table : Padded.Tape Id, 𝔼 aux : Point Id → Padded.Block,
      let fs := oracle resolve select table aux hash run []
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0 := by
  symm
  refine oracle_law resolve select (back := back hash) hash (resolves hash) select_fibres
    run [] (by simp) (fun fs =>
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0) ?_
  intro fs other same
  have clean : Clean run fs hash ↔ Clean run other hash :=
    and_congr (not_congr (Digest.Run.collided_congr same))
      (not_congr (Digest.Run.guessed_congr positions same))
  rw [clean, Digest.Run.eval_congr same]

theorem simulation (run : Experiment Id A) (bounded : run.Bound 1591 1025)
    (score : Hash → A → Prop) :
    (𝔼 hash : Hash, 𝔼 fs : Point Id → Padded.Block,
      if score hash (run.eval fs hash) then (1 : ℝ) else 0) ≤
    1 / 2 ^ 200 + 𝔼 hash : Hash, 𝔼 table : Padded.Tape Id, 𝔼 aux : Point Id → Padded.Block,
      let fs := oracle resolve select table aux hash run []
      if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0 := by
  calc
    _ ≤ 𝔼 hash : Hash, 𝔼 fs : Point Id → Padded.Block,
          ((if Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
            then (1 : ℝ) else 0) +
          (if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0)) := by
      refine Finset.expect_le_expect fun hash _ => Finset.expect_le_expect fun fs _ => ?_
      by_cases bad : Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
      · rw [ite_eq_left bad]
        split <;> split <;> norm_num
      · have clean : Clean run fs hash := not_or.mp bad
        simp only [ite_eq_right bad, clean, true_and, zero_add, le_refl]
    _ = (𝔼 hash : Hash, 𝔼 fs : Point Id → Padded.Block,
          if Digest.Run.Collided fs hash run ∨ Digest.Run.Guessed fs positions hash run
            then (1 : ℝ) else 0) +
        (𝔼 hash : Hash, 𝔼 fs : Point Id → Padded.Block,
          if Clean run fs hash ∧ score hash (run.eval fs hash) then (1 : ℝ) else 0) := by
      simp only [Finset.expect_add_distrib]
    _ ≤ _ := by
      refine add_le_add ?_ (le_of_eq (Finset.expect_congr rfl fun hash _ => clean_law run hash score))
      rw [Finset.expect_comm]
      exact (Finset.expect_le_expect fun fs _ => bad_le run bounded fs).trans (by simp)

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.select_fibres
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.positions_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.bad_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.clean_law
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.simulation
