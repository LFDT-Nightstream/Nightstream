import K30OpeningAll

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30Schedule (Registered)
open Fresh24.W24 (Located)
open Opening (Prover Coins Valid)
open scoped BigOperators

noncomputable section
attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]
  {Wire : Type} {total start budget : ℕ} {r : Registered} {s : Supply}
  (x : Fixed r s E Wire total start) (p : Prover Wire Coord (Replay.CodeSlot E) total)

namespace Fixed

def solve (coins : Coins Wire Coord (Replay.CodeSlot E) total budget) :
    Option (Located s (view r).views) :=
  (x.engine.solve p coins).map (full r s)

theorem witness (coins : Coins Wire Coord (Replay.CodeSlot E) total budget) (w : r.root.Weak)
    (found : x.engine.recover p coins = some w) :
    x.accept ((transcript total x.accept).final p coins.1) ∧
    Valid r.root ((view r).keys (supply r s)) x.commit x.value x.place (p.run coins.1 start) w := by
  have result : ∃ y, x.engine.output p coins = some (.inl y) := by
    unfold Opening.Engine.recover at found
    cases out : x.engine.output p coins with
    | none => rw [out] at found; cases found
    | some z =>
      cases z with
      | inl y => exact ⟨y, rfl⟩
      | inr b => rw [out] at found; cases found
  obtain ⟨y, got⟩ := result
  obtain ⟨accepted, recovered⟩ := x.engine.result p coins _ got
  obtain ⟨v, named, valid⟩ := recovered
  rw [found] at named
  cases named
  exact ⟨accepted, valid⟩

variable [Finite Wire]

def success (b : ℕ) : ℝ :=
  𝔼 coins : Coins Wire Coord (Replay.CodeSlot E) total b,
    if (x.solve p coins).isSome then (1 : ℝ) else 0

theorem success_eq (b : ℕ) : x.success p b = x.engine.msis p b := by
  simp only [success, solve, Option.isSome_map, Opening.Engine.msis]

def missed (b : ℕ) : ℝ :=
  𝔼 coins : Coins Wire Coord (Replay.CodeSlot E) total b,
    if x.accept ((transcript total x.accept).final p coins.1) ∧
        ¬ ∃ w, x.engine.recover p coins = some w ∧
          Valid r.root ((view r).keys (supply r s)) x.commit x.value x.place (p.run coins.1 start) w
      then (1 : ℝ) else 0

theorem missed_eq (b : ℕ) : x.missed p b = x.engine.failure p b := by
  refine Finset.expect_congr rfl fun coins _ => ?_
  split
  · next h => exact (ite_eq_left (show x.engine.Failed p coins from h)).symm
  · next h => exact (ite_eq_right (show ¬ x.engine.Failed p coins from h)).symm

end Fixed

variable [Degree2 E] [Finite Wire]

/-- Akita Theorem 10.46, (161) and (173). The successful solver returns a
short kernel on the common public vector. All three evaluations are on the
prover's submitted commitments, points and values before the batching draw. -/
theorem knowledge (row : Registered) (setup : Supply) (first : ℕ) (o : Tower row E Wire total)
    (read : Reader Wire) (room : first + stages row ≤ total)
    (prover : Prover Wire Coord (Replay.CodeSlot E) total) {q : ℕ}
    (bounded : prover.QueryBound q) (queries : q ≤ 2 ^ 21)
    (hard : (opening row setup first o read room).success prover (2 ^ 64) ≤ 1 / 2 ^ 12) :
    let f := opening row setup first o read room
    f.missed prover (2 ^ 64) ≤ 1 / 2 ^ 20 + f.success prover (2 ^ 64) ∧
      f.missed prover (2 ^ 64) < 1 / 2 ^ 10 ∧
      f.engine.calls prover (2 ^ 64) ≤ row.tree + (q + 1) * (row.tree - 1) := by
  intro f
  rw [Fixed.success_eq] at hard ⊢
  rw [Fixed.missed_eq]
  exact ⟨f.engine.pinned prover bounded queries ((loops_le row).trans (by decide)) (loss_le row E),
    pinned_ten row setup first o read room prover bounded queries hard⟩

end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Fixed.solve
#audit_axioms ProtogaLattice.Akita.K30.Fixed.witness
#audit_axioms ProtogaLattice.Akita.K30.Fixed.success_eq
#audit_axioms ProtogaLattice.Akita.K30.Fixed.missed_eq
#audit_axioms ProtogaLattice.Akita.K30.knowledge
