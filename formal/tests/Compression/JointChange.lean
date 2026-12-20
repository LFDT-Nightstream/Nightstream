import ProtogaLattice.Claims.Compression.Nightstream.JointChange
import tests.Meta.AxiomAudit

/-! # DR-039. Four authenticated three-step histories from the typed terminal proof -/

namespace ProtogaLattice.Tests.JointChange

open Exec Akita.K30.Change
open Exec.IVC.Lane.Change (Ends)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 Akita.K30.fieldAlgebra Akita.K30.quadratic
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1500000

/-- DR-039. The primitive caps and per-position failure fraction are charged
on a single sample space including rejected submissions. -/
def V1JointChangeTen : Prop :=
  ∀ {Msg Tape Coin : Type} [Finite Msg] [Fintype Tape] [Nonempty Tape]
    [Fintype Coin] [Nonempty Coin]
    (b : Live.Setup) (parse : Reader Msg) (p : Producer b.programs Ends Msg Tape)
    (P : Fold.Extractors b.programs Msg Tape Coin),
    (∀ a s z, (p a s z).QueryBound 2097152) →
    (𝔼 a, ∑ i, advantage (b.programs.deploy a) parse (p a) i) ≤ 1 / 4096 →
    (∀ y : Fold.Plan P, ∀ c k, ∃ code,
      (𝔼 a, Fold.fraction b.programs c a parse b.registration.guard p P y k code) ≤ 1 / 524288) →
    (∀ y : Fold.Plan P, (𝔼 d, mean b.programs (Fold.binding b.programs parse p P y d)) ≤ 1 / 8192) →
    (∀ y : Fold.Plan P, (𝔼 d, mean b.programs (Fold.collision b.programs parse p P y d)) ≤ 1 / 8192) →
    (∀ y : Fold.Plan P,
      (𝔼 d, mean b.programs (Fold.endpoint b.programs b.registration parse p P y d)) ≤ 1 / 8192) →
    ∃ y : Fold.Plan P,
      mean b.programs (Fold.forgery b.programs b.registration parse p) ≤
        (𝔼 d, mean b.programs (Fold.failure b.programs b.registration parse p P y d)) ∧
      (𝔼 d, mean b.programs (Fold.failure b.programs b.registration parse p P y d)) ≤
        657 / 1048576 ∧ (657 : ℝ) / 1048576 < 1 / 1024 ∧
      (∀ a, Work (b.programs.deploy a) parse (p a)) ∧
      ∀ d a s z t, Fold.calls b.programs parse p P y d a s z t ≤ 8

theorem v1JointChangeTen : V1JointChangeTen := by
  intro Msg Tape Coin _ _ _ _ _ b parse p P budget akita step msis hash roots
  have h := Claims.Nightstream.joint_change_ten b parse p P budget
    (by rw [Fold.matrixRisk]; norm_num; exact akita)
    ((Fold.knowledge_iff ..).mpr (by norm_num at step ⊢; exact step))
    (by norm_num; exact msis) (by norm_num; exact hash) (by norm_num; exact roots)
  rw [Fold.scale.1] at h
  norm_num at h ⊢
  exact h

variable (b : Live.Setup) (a : Seed)

example (c : Fin 4) : (b.programs.deploy a).steps c = 3 := rfl

example : (b.programs.deploy a).row = .v29w29 := rfl

example : Fintype.card Fold.Slot = 8 := by decide

example {last : Ends} {ws : Histories b.programs} (got : b.registration.Receipt a last ws) :
    (∀ c, (ws c).length = 3) ∧
    (∀ c j, Applied (b.registration.role c) (prior (b.programs.app c) (ws c) j)
      (atStep (a := b.programs.app c) (ws c) j)
      (Ledger.lanes b.registration.ledger last c j)) ∧
    (∀ j, let runs := fun i => b.registration.read ws i j
          ∃ widths : Register.Widths runs,
            Register.Matches (![Register.a, Register.b, Register.c] j) runs widths) :=
  ⟨fun c => (got.traces c).size, got.executed, Live.transactions got⟩

example (c : Fin 4) (f : Protocols.IVC.FoldClaim (Fold.LaneTypes b.programs c a))
    (accepted : f.Accepted ((b.programs.deploy a).app c |>.scheme (List.ofFn a))
      ((b.programs.deploy a).app c |>.relation (List.ofFn a))) :
    Fold.Failed b.programs c a (some f) (fun _ => none) :=
  ⟨f, rfl, accepted, fun _ h => by contradiction⟩

end ProtogaLattice.Tests.JointChange

#audit_axioms ProtogaLattice.Tests.JointChange.v1JointChangeTen
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.reduce
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.headers
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.transactions
