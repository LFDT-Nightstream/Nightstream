import K30CostBounds
import K30SetupDrawnV28

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.K30.V28

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30V28

noncomputable section

theorem loss_le (E : Type) [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] :
    loss E ≤ 1 / 2 ^ 110 := by
  rw [loss, Key20.card_field]
  norm_num [fieldModulus]

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire : Type} (s : Supply) (start : ℕ) (o : Tower E Wire Coord (start + 587)) (read : Reader Wire)

def opening :=
  standalone s (indexed o start) read start (drawn s o start read (Nat.lt_succ_self _)) slots

theorem pinned_ten [Finite Wire] (p : Opening.Prover Wire Coord (Replay.CodeSlot E) (start + 587))
    {q : ℕ} (bounded : p.QueryBound q) (queries : q ≤ 2 ^ 21)
    (hard : (opening s start o read).msis p (2 ^ 64) ≤ 1 / 2 ^ 12) :
    (opening s start o read).failure p (2 ^ 64) < 1 / 2 ^ 10 ∧
      (opening s start o read).calls p (2 ^ 64) ≤
        724616620277760 + (q + 1 : ℝ) * (724616620277760 - 1) :=
  (opening s start o read).pinned_ten p bounded queries (by decide) (loss_le E) hard

end
end ProtogaLattice.Akita.K30.V28

#audit_axioms ProtogaLattice.Akita.K30.V28.loss_le
#audit_axioms ProtogaLattice.Akita.K30.V28.opening
#audit_axioms ProtogaLattice.Akita.K30.V28.pinned_ten
