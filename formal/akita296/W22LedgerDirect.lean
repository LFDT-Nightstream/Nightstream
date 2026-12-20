import W22LedgerCost

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live
open Fresh24.Transaction (Create ExecutesCreate Endpoints)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1

open K30 (queries retries)
open scoped BigOperators
attribute [local instance] K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) (r : LiveSchedule) {bytes : ℕ} {Tape : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (a : Seed) (s : Supply) (z : Tape) (b : Bank R a bytes)

attribute [local irreducible] JointHistory.RunSpec.block

theorem original_eq (i : Tag) (h : chosen R p a s z b = i) :
    original R p a s z b = output R a i ((arm R p pad a b i s z).run (oracle R a b i)) := by
  subst i
  exact congrArg (output R a (chosen R p a s z b)) (result R p pad a s z b).symm

def DirectReceipt : Prop :=
  let q := arm R p pad a b none s z
  W22.Public.Receipt (R.direct a) (R.shape a) R.tx parse s q (b none) ∧
    Realizes R r (original R p a s z b) (directTrace R a
      (W22.Public.histories (R.direct a) (R.shape a) parse s q (b none)))

def directFailure : Event R bytes Tape := fun t u y v =>
  accepted R r parse p t u y v ∧ ¬DirectReceipt R r parse p pad t u y v

def directCollision : Event R bytes Tape := fun t u y v =>
  chosen R p t u y v = none ∧
    W22.Public.Collision (R.direct t) (R.shape t) parse u (arm R p pad t v none u y) (v none)

theorem direct_false (bad : forgery R r parse p a s z b) :
    directFailure R r parse p pad a s z b :=
  ⟨bad.1, fun got => bad.2 ⟨_, got.2⟩⟩

theorem reduce_direct (registered : Registered R r none)
    (bad : directFailure R r parse p pad a s z b) :
    miss R parse p pad none a s z b ∨ directHit R parse p pad a s z b ∨
      directCollision R parse p pad a s z b := by
  have e := chosen_eq R r parse p none a s z b registered bad.1
  obtain ⟨_, _, acceptedProof⟩ := bad.1
  have ok := (verify_selected R parse p pad a s z b).mp acceptedProof
  rw [e] at ok
  let q := arm R p pad a b none
  let f := W22.Public.format (R.direct a) (R.shape a) parse
  have failed : W22.Public.failure (R.direct a) (R.shape a) R.tx parse q s z (b none) := by
    refine ⟨ok, fun got => bad.2 ⟨got, ?_⟩⟩
    rw [original_eq R p pad a s z b none e]
    exact direct_realizes R r a registered _ _ got.2
  rcases W22.Public.reduce (R.direct a) (R.shape a) R.tx parse q s z (b none) failed with
    missed | collision
  · rcases f.reduce (W22.Public.compiled (R.direct a) q) s z (b none) missed with skipped | hit
    · exact .inl skipped
    · refine .inr (.inl ?_)
      unfold directHit directReport
      dsimp only
      rw [e]
      exact hit
  · exact .inr (.inr ⟨e, collision⟩)

theorem direct_loss [Fintype Tape] [Nonempty Tape] (registered : Registered R r none)
    (budget : Budget R p) :
    chance R (directFailure R r parse p pad) ≤
      1 / 2^35 + (directAdvantage R parse p pad + chance R (directCollision R parse p pad)) := by
  rw [← direct_matrix]
  refine (mono R (fun t u y v => reduce_direct R r parse p pad t u y v registered)).trans ?_
  exact (union R _ _).trans (add_le_add (miss_at R parse p pad none budget) (union R _ _))

theorem direct_ten [Fintype Tape] [Nonempty Tape] (reg : LiveSchedule)
    (registered : Registered R reg none)
    (budget : ∀ a s z, (p a s z).QueryBound (2^21))
    (akita : directAdvantage R parse p pad ≤ 1 / 2^12)
    (hash : chance R (directCollision R parse p pad) ≤ 1 / 2^13) :
    chance R (forgery R reg parse p) ≤ chance R (directFailure R reg parse p pad) ∧
    chance R (directFailure R reg parse p pad) ≤ 1 / 2^35 + 1 / 2^12 + 1 / 2^13 ∧
    (1 : ℝ) / 2^35 + 1 / 2^12 + 1 / 2^13 < 1 / 2^10 ∧ Work R parse p pad none := by
  refine ⟨mono R (direct_false R reg parse p pad), ?_, by norm_num,
    resources R parse p pad none budget⟩
  exact ((direct_loss R reg parse p pad registered budget).trans
    (add_le_add le_rfl (add_le_add akita hash))).trans (by norm_num)

end

end ProtogaLattice.Akita.Automatic.Ledger

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.original_eq
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.direct_false
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.reduce_direct
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.direct_loss
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.direct_ten
