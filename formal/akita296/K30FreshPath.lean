import K30FreshDomain
import K30FreshFirst

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder

theorem prediction {T : Types} (S S' : Scheme T) (R R' : Relations T)
    (same : ∀ p o, Pending.advance S R p o = Pending.advance S' R' p o)
    (later : Walk.Solver T) (k n : ℕ) (p : Pending T) :
    Route.predicted S R later k n p = Route.predicted S' R' later k n p := by
  unfold Route.predicted
  induction n generalizing p with
  | zero => rfl
  | succ n ih =>
    cases p with
    | done => rfl
    | fold =>
      rw [Route.seek, Route.seek]
      split
      · rfl
      split
      · split
        · rfl
        · simp only [↓reduceIte, same, ih]
      · rfl

private theorem prediction_eq {T : Types} (S S' : Scheme T) (R R' : Relations T)
    (key : S.key = S'.key) (read : R.read = R'.read) (k n : ℕ) (o : Option (Path T)) :
    (o.bind fun z => Route.predicted S R z.2 k n (Route.start S R z.1)) =
      (o.bind fun z => Route.predicted S' R' z.2 k n (Route.start S' R' z.1)) := by
  have same : ∀ i a, Pending.advance S R i a = Pending.advance S' R' i a := by
    intro i a
    cases i with
    | done => rfl
    | fold =>
      cases a with
      | inr => rfl
      | inl p =>
        simp only [Pending.advance, key, read]
        split <;> rfl
  cases o with
  | none => rfl
  | some z =>
    have eq : Route.start S R z.1 = Route.start S' R' z.1 := by
      simp only [Route.start, Pending.startSplit, Route.claim, same, read]
    dsimp only [Option.bind]
    rw [eq, prediction S S' R R' same]

namespace Lane

attribute [local irreducible] Application.lane

open ChangeLane

abbrev Setup (Root Proof Link K : Type) (m : ℕ) [Field K] :=
  Domain (PCS.Tag Root Link) (Proof × Proof) K m

abbrev H (Root Proof Link : Type) := Oracle (PCS.Tag Root Link) (Proof × Proof)

abbrev Randomness (K : Type) (m : ℕ) := Mask (Cube m) K

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)

abbrev Output (s : Seed) := Option (Path (types b.register s c))

abbrev Producer (s : Seed) :=
  Domain.Prover (PCS.Tag Root Link) (Proof × Proof) K m (Output D b c s)

variable (s : Seed) (k : Fin 2)

def admitted (o : Output D b c s) : Output D b c s :=
  o.filter fun z => z.1.steps == (r.deploy s).steps c

def run (M : Randomness K m)
    (p : Program (PCS.Tag Root Link) (Proof × Proof) (Output D b c s)) :
    Run (PCS.Tag Root Link) (Proof × Proof) (D.acc M) :=
  ⟨scopedTest (PCS.test (b.pcs s c)) (s, c), app r s c, List.ofFn s,
    b.digest s c, b.decode s c, finish p (fun _ => admitted D b c s)⟩

def base := run D b c s 0 (.done none)

def select (o : Output D b c s) : Option (Request (PCS.Tag Root Link) (Proof × Proof)) :=
  let ref := base D b c s
  (ref.experiment 2 k.val).select (ref.choose 2 k.val (admitted D b c s o))

theorem choose_eq (n : ℕ) (M : Randomness K m)
    (p : Program (PCS.Tag Root Link) (Proof × Proof) (Output D b c s)) (o : Output D b c s) :
    (run D b c s M p).choose n k.val o = (base D b c s).choose n k.val o := by
  let x := run D b c s M p
  let y := base D b c s
  exact prediction_eq (x.S 0) (y.S 0) (x.R 0) (y.R 0) rfl rfl k.val n o

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.prediction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Setup
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.H
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Randomness
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Output
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Producer
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.admitted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.base
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.select
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.choose_eq
