import W24ByteGame
import W24ByteLaw

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open Digest (Run)
open Digest.ByteOracle (Encoding empty encode mean supply tape overlay)
open W24 (SetupVector)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {M K R D A B Seed : Type} [Nonempty D] (e : Encoding M)
  (a : Producer Seed K R ByteArray D A) (verify : A → Run K R M D B)

def compile : Producer (Coins Seed D) K R M D A where
  run s c := supply e (a.run s c.1) empty (tape c.2)
  ledger s c := a.ledger s c.1
  worst s c := a.worst s c.1
  bound s c := Digest.ByteOracle.supply_total e _ _ _ (a.bound s c.1)

theorem ledger (s : SetupVector) (c : Coins Seed D) :
    (compile e a).ledger s c = a.ledger s c.1 := rfl

variable [Fintype M] [DecidableEq M] [Fintype D]

theorem score_eq (s : SetupVector) (seed : Seed) (fs : K → R) (score : B → ℝ) :
    mean fs score (play e a verify s seed) empty =
      𝔼 t : Fin 1023 → D, 𝔼 h : M → D,
        score ((((compile e a).run s (seed, t)).follow verify).eval fs h) := by
  have bound := Digest.ByteOracle.covered_follow_of_le e (a.run s seed) verify
    (a.bound s seed) ((a.ledger s seed).eligible (a.worst s seed))
  unfold play
  rw [Digest.ByteOracle.simulation e _ _ _ _ bound]
  refine Finset.expect_congr rfl fun t _ => Finset.expect_congr rfl fun h _ => ?_
  rw [Digest.ByteOracle.supply_follow]
  rfl

variable [Fintype Seed] [Fintype (K → R)]

theorem probability_eq (bad : B → Prop) (s : SetupVector) :
    probability e a verify bad s =
      𝔼 c : Coins Seed D, 𝔼 h : M → D, 𝔼 fs : K → R,
        if bad ((((compile e a).run s c).follow verify).eval fs h) then (1 : ℝ) else 0 := by
  unfold probability Coins
  rw [expect_pair]
  refine Finset.expect_congr rfl fun seed _ => ?_
  simp_rw [score_eq]
  rw [Finset.expect_comm]
  refine Finset.expect_congr rfl fun t _ => ?_
  rw [Finset.expect_comm]

end
end ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.ledger
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.score_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Bytes.probability_eq
