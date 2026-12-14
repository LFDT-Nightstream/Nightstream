import ProtogaLattice.Proofs.Compression.Fresh.Direct.Assignment
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening

/-! # Joint extraction from batched direct-assignment sum-checks

The verifier receives the named evaluations after every fresh sum-check, then authenticates
them with one scalar opening of the packed witness. `RegisteredLanes.checkpoint_sound` uses
SuperNeo #296's checkpoint reduction for an accepted create whose lanes are registered.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game ProtogaLattice.Exec ProtogaLattice.Exec.IVC.HeterogeneousFresh
  ProtogaLattice.Exec.Memory

section Composition

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {groups k eqs w : ℕ}

structure DirectBatch (E : Type) [CommSemiring E] (k eqs : ℕ) where
  n : ℕ
  d : ℕ
  members : ℕ
  run : Fin members → Fin k
  known : Fin members × Option (Fin eqs) → ℕ → E
  lane : Fin members → MvPolynomial (Fin members × Option (Fin eqs)) E
  ccs : Fin members → MvPolynomial (Fin members × Option (Fin eqs)) E

namespace DirectBatch

variable (B : DirectBatch E k eqs)

noncomputable def columns (w : ℕ) (W : ℕ → E) (A : Fin k → Fin eqs → ℕ → ℕ → E)
    (s : Fin B.members × Option (Fin eqs)) (i : ℕ) : E :=
  B.known s i + match s.2 with
    | none => 0
    | some e => cubeSum w fun x => W x * A (B.run s.1) e i x

noncomputable def combination (γ β : E) :
    MvPolynomial (Option (Fin B.members × Option (Fin eqs))) E :=
  MvPolynomial.X none * ∑ j : Fin B.members, MvPolynomial.C (β ^ (j : ℕ)) *
    (MvPolynomial.rename some (B.lane j) + MvPolynomial.C γ * MvPolynomial.rename some (B.ccs j))

noncomputable def residual (p : MvPolynomial (Fin B.members × Option (Fin eqs)) E)
    (T : (Fin B.members × Option (Fin eqs)) → ℕ → E) (i : ℕ) := p.eval (fun s => T s i)

abbrev tables (T : (Fin B.members × Option (Fin eqs)) → ℕ → E) (α : Fin B.n → E) :
    Option (Fin B.members × Option (Fin eqs)) → ℕ → E := fun s =>
  s.elim (eqAt (List.ofFn α)) T

noncomputable def truth (T : (Fin B.members × Option (Fin eqs)) → ℕ → E)
    (α : Fin B.n → E) (γ β : E) :=
  combTruth B.n (B.tables T α) (B.combination γ β)

noncomputable def rounds (T : (Fin B.members × Option (Fin eqs)) → ℕ → E)
    (α : Fin B.n → E) (γ β : E) :=
  combRound B.n (B.tables T α) (B.combination γ β)

omit [Fintype E] [DecidableEq E] in
theorem fold_eqAt_prefix (pre suffix point : List E) (len : pre.length = point.length) :
    Lib.fold point (eqAt (pre ++ suffix)) = fun i => eqEval pre point * eqAt suffix i := by
  induction pre generalizing point with
  | nil =>
    obtain rfl : point = [] := List.length_eq_zero_iff.mp (by simpa using len.symm)
    simp [Lib.fold, eqEval]
  | cons a pre ih =>
    obtain ⟨r, point, rfl⟩ := List.exists_cons_of_length_eq_add_one (by simpa using len.symm)
    have step : bindLow r (eqAt (a :: (pre ++ suffix))) =
        fun i => (a * r + (1 - a) * (1 - r)) * eqAt (pre ++ suffix) i := by
      funext i
      simp only [bindLow, eqAt]
      rw [show (2 * i) % 2 = 0 by omega, show (2 * i + 1) % 2 = 1 by omega,
          show (2 * i) / 2 = i by omega, show (2 * i + 1) / 2 = i by omega]
      simp only [Nat.zero_ne_one, ↓reduceIte]
      ring
    simp only [List.cons_append, Lib.fold, step, fold_mul_left, eqEval]
    rw [ih point (by simpa using len)]
    funext i
    ring

omit [Fintype E] [DecidableEq E] in
theorem lineAt_equality (pre suffix point : List E) (a : E)
    (len : pre.length = point.length) (i : ℕ) :
    lineAt (Lib.fold point (eqAt (pre ++ a :: suffix))) i =
      (C (1 - a) + C (2 * a - 1) * X) * C (eqEval pre point * eqAt suffix i) := by
  rw [fold_eqAt_prefix _ _ _ len]
  simp only [lineAt, eqAt, show (2 * i) % 2 = 0 by omega, show (2 * i + 1) % 2 = 1 by omega,
    show (2 * i) / 2 = i by omega, show (2 * i + 1) / 2 = i by omega, Nat.zero_ne_one, ↓reduceIte]
  simp only [map_mul, map_sub, map_one, map_ofNat]
  ring

omit [Fintype E] [DecidableEq E] in
theorem equalityFactor_dvd_rounds (T : (Fin B.members × Option (Fin eqs)) → ℕ → E)
    (α : Fin B.n → E) (γ β a : E) (point pre suffix : List E)
    (split : List.ofFn α = pre ++ a :: suffix) (len : pre.length = point.length) :
    (C (1 - a) + C (2 * a - 1) * X) ∣ B.rounds T α γ β point := by
  classical
  unfold rounds combRound combination
  simp only [map_mul, MvPolynomial.aeval_X, tables, Option.elim_none, split]
  simp_rw [lineAt_equality pre suffix point a len, mul_assoc]
  rw [cubeSum_mul_left]
  exact dvd_mul_right _ _

def Degree : Prop := ∀ γ β, (B.combination γ β).totalDegree ≤ B.d

omit [Fintype E] [DecidableEq E] in
theorem roundTruth (T : (Fin B.members × Option (Fin eqs)) → ℕ → E) (degree : B.Degree) :
    BatchedFreshTruth B.n B.d B.members (fun j => B.residual (B.lane j) T)
      (fun j => B.residual (B.ccs j) T) (B.truth T) (B.rounds T) where
  roundTruth α γ β := combRound_truth _ _ _ _ (degree γ β)
  start α γ β := by
    classical
    simp only [truth, combTruth_nil, combination, map_mul, map_sum,
      MvPolynomial.eval_X, MvPolynomial.eval_C, map_add, MvPolynomial.eval_rename,
      tables, Option.elim_none]
    simp only [Function.comp_def, Option.elim_some]
    simp only [mle_eq_cubeSum, cubeSum_eq_sum_range, List.length_ofFn]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold residual
    ring

end DirectBatch

omit [Fintype E] [DecidableEq E] in
theorem mle_weighted (w : ℕ) (W : ℕ → E) (A : ℕ → ℕ → E) (ρ : List E) :
    mle ρ (fun i => cubeSum w fun x => W x * A i x) =
      cubeSum w (fun x => W x * mle ρ (fun i => A i x)) := by
  simp only [cubeSum_eq_sum_range, mle_finset_sum, mle_mul_left]

variable (B : Fin groups → DirectBatch E k eqs)
  (owner : Fin k → Fin groups)
  (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E)

abbrev BatchResults := (g : Fin groups) → BatchedFreshOut E (B g).n

noncomputable def freshPart (w : ℕ) (g : Fin groups) :=
  let b := B g
  let T := b.columns w W A
  batchedFreshGame b.n b.d b.members (fun j => b.residual (b.lane j) T)
    (fun j => b.residual (b.ccs j) T) (b.rounds T)

noncomputable def scalarWeights (o : BatchResults B) (c : Fin k) (e : Fin eqs) (x : ℕ) :=
  mle (o (owner c)).2.2.2.1 (fun i => A c e i x)

noncomputable def terminal (b : DirectBatch E k eqs) (o : BatchedFreshOut E b.n)
    (v : Fin k → Fin eqs → E) : E :=
  let ρ := o.2.2.2.1
  MvPolynomial.eval (fun s => s.elim (eqEval (List.ofFn o.1) ρ)
    (fun (p : Fin b.members × Option (Fin eqs)) =>
      mle ρ (b.known p) + p.2.elim 0 (v (b.run p.1)))) (b.combination o.2.1 o.2.2.1)

open Classical in
noncomputable def jointGame (w : ℕ) : Game Bool :=
  Game.bind (collect groups (freshPart B A W w)) fun
    | none => .pure false
    | some o => .recv (Fin k → Fin eqs → E) fun v =>
        if ∀ g, (o g).2.2.2.2 = terminal (B g) (o g) v then
          Game.bind (scalarMainGame w k eqs W (scalarWeights B owner A o) v) fun main =>
            .pure main.isSome
        else .pure false

def Cleared (w : ℕ) : Prop :=
  ∀ g j, let b := B g
    let T := b.columns w W A
    (∀ i < 2 ^ b.n, b.residual (b.lane j) T i = 0) ∧ ∀ i < 2 ^ b.n, b.residual (b.ccs j) T i = 0

theorem jointGame_avoids (degrees : ∀ g, (B g).Degree)
    (routing : ∀ g j, owner ((B g).run j) = g) :
    (jointGame B owner A W w).Avoids fun accept => accept = true → Cleared B A W w := by
  classical
  unfold jointGame
  rw [avoids_bind]
  have each (g : Fin groups) := (batchedFreshGame_avoids ((B g).roundTruth ((B g).columns w W A) (degrees g))).and_ends (batchedFreshGame_ends (H := fun j => (B g).residual ((B g).lane j) ((B g).columns w W A)) (F := fun j => (B g).residual ((B g).ccs j) ((B g).columns w W A)))
  refine (collect_avoids groups _ (fun g o =>
    o.2.2.2.1.length = (B g).n ∧ (o.2.2.2.2 = (B g).truth ((B g).columns w W A) o.1 o.2.1 o.2.2.1 o.2.2.2.1 →
      ∀ j, (∀ i < 2 ^ (B g).n, (B g).residual ((B g).lane j) ((B g).columns w W A) i = 0) ∧
        ∀ i < 2 ^ (B g).n, (B g).residual ((B g).ccs j) ((B g).columns w W A) i = 0))
    (fun g => (each g).mono fun _ h o eq => ⟨h.2 o eq, h.1 o eq⟩)).mono ?_
  rintro (_ | o) checked
  · exact fun h => nomatch h
  · intro v
    dsimp only
    split_ifs with final
    · rw [avoids_bind]
      refine scalarMainGame_avoids.mono ?_
      rintro (_ | main) inputs accept
      · cases accept
      · intro g
        apply (checked o rfl g).2
        rw [final g]
        unfold terminal DirectBatch.truth
        have finish := combTruth_final ((B g).tables ((B g).columns w W A) (o g).1)
          ((B g).combination (o g).2.1 (o g).2.2.1) (o g).2.2.2.1
        rw [(checked o rfl g).1] at finish
        rw [finish]
        apply congrArg (fun z => MvPolynomial.eval z _)
        funext s
        cases s with
        | none =>
          exact (mle_eqAt _ _ ((checked o rfl g).1.trans List.length_ofFn.symm)).symm
        | some p =>
          rcases p with ⟨j, _ | e⟩
          · change mle _ _ + 0 = mle _ (fun i => _ + (0 : E))
            simp
          · change mle _ _ + v _ e = mle _ (fun i => _ + cubeSum w (fun x => W x * A _ e i x))
            rw [mle_add, mle_weighted, ← inputs main rfl]
            have step := congrArg (fun group => (o group).2.2.2.1) (routing g j)
            simp only [scalarWeights]
            rw [show (o (owner ((B g).run j))).2.2.2.1 = (o g).2.2.2.1 from step]
    · exact fun h => nomatch h

theorem jointGame_densityLe {ε : ℝ} (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((k + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) :
    (jointGame B owner A W w).DensityLe ε := by
  classical
  unfold jointGame
  refine densityLe_bind (collect_densityLe groups _ fun g =>
    (batchedFreshGame_densityLe ((B g).roundTruth _ (degrees g)) (positive g)).mono (sizes g))
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) ?_
  rintro (_ | o) _
  · trivial
  · intro v
    dsimp only
    split_ifs
    · exact densityLe_bind (scalarMainGame_densityLe.mono mainSize)
        (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) (fun _ _ => trivial)
    · trivial

end Composition

end ProtogaLattice.Exec.IVC.DirectFresh
