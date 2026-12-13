import ProtogaLattice.Proofs.Compression.Fresh.Direct.Assignment
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening

/-! # Joint extraction from batched direct-assignment sum-checks

The verifier receives the named evaluations after every fresh sum-check, then authenticates
them with one scalar opening of the packed witness. `ThreeRunCreate.checkpoint_sound` uses
SuperNeo #296's checkpoint reduction for an accepted create with three one-step memory runs.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game ProtogaLattice.Exec ProtogaLattice.Exec.IVC.HeterogeneousFresh
  ProtogaLattice.Exec.IVC.HeterogeneousCreate ProtogaLattice.Exec.Memory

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

namespace ThreeRunCreate

open Fin.CommRing

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.Memory
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => fieldModulus
local notation "E" => Fq2 Q 2

structure Frame where
  seed : List UInt8
  cols : Fin 3 → ℕ
  run : ∀ c, Run (cols c)
  checked : ∀ c, (run c).Checked 1

structure RowFrameN (k : ℕ) where
  cols : Fin k → ℕ
  lane : (c : Fin k) → LaneIVC Q 2 64 64 17 6 19 (cols c) 4 3 1

abbrev RowFrame := RowFrameN 3

abbrev RowFrame.mk := @RowFrameN.mk 3
abbrev RowFrame.cols (C : RowFrame) := RowFrameN.cols C
abbrev RowFrame.lane (C : RowFrame) := RowFrameN.lane C

instance : Coe Frame RowFrame where
  coe C := ⟨C.cols, fun c => (C.run c).lane C.seed⟩

class HasRows (R : Type) (k : outParam ℕ) where
  rows : R → RowFrameN k

attribute [reducible] HasRows.rows

@[reducible] instance {k : ℕ} : HasRows (RowFrameN k) k := ⟨fun C => C⟩
@[reducible] instance : HasRows Frame 3 := ⟨fun C => C⟩

abbrev lanes {R : Type} {k : ℕ} [HasRows R k] (r : R) := (HasRows.rows r).lane

abbrev HeaderLink {k : ℕ} (R : RowFrameN k) :=
  (c : Fin k) → (lanes R c).types.State → (lanes R c).types.State → Fin (lanes R c).dk.cs.w → Fin Q

variable (C : Frame)

abbrev read (c : Fin 3) : (lanes C c).Layout :=
  v1LaneLayout (C.run c).colFits C.seed (C.run c).block (C.run c).spans

theorem circuitSound (c : Fin 3) : (lanes C c).FPrimeSound (read C c) :=
  Circuit.laneFprime_v1_sound _ _ _ _ (C.run c).laneFits

def JoinedPieces {T : Fin 3 → Types} (S : (c : Fin 3) → Scheme (T c))
    (piece : (c : Fin 3) → (T c).Witness → Prop) (e : (c : Fin 3) → OneStepEvidence (T c)) : Prop :=
  (∃ ws : (c : Fin 3) → (T c).Witness, ∀ c, e c = .inl (ws c) ∧ piece c (ws c)) ∨
  ∃ c x y, e c = .inr (x,y) ∧ x ≠ y ∧ (S c).hash x = (S c).hash y

theorem joinPieces {T : Fin 3 → Types} (S : (c : Fin 3) → Scheme (T c))
    {z0 zn : (c : Fin 3) → (T c).State} {piece : (c : Fin 3) → (T c).Witness → Prop}
    (onePiece : ∀ c w, evidenceValid (S c) (z0 c) (zn c) (.inl w) → piece c w)
    (e : (c : Fin 3) → OneStepEvidence (T c))
    (valid : ∀ c, evidenceValid (S c) (z0 c) (zn c) (e c)) : JoinedPieces S piece e := by
  classical
  by_cases bad : ∃ c x y, e c = .inr (x, y)
  · obtain ⟨c, x, y, h⟩ := bad
    have eq := valid c
    rw [h] at eq
    exact Or.inr ⟨c, x, y, h, eq⟩
  · have one (c : Fin 3) : ∃ w, e c = .inl w := by
      cases h : e c with
      | inl w => exact ⟨w, rfl⟩
      | inr xy => exact (bad ⟨c, xy.1, xy.2, h⟩).elim
    choose ws h using one
    exact Or.inl ⟨ws, fun c => ⟨h c,
      onePiece c (ws c) (h c ▸ valid c)⟩⟩

def Joined (e : ∀ c, OneStepEvidence (lanes C c).types) : Prop :=
  JoinedPieces (fun c => (lanes C c).scheme)
    (fun c w => PieceMemoryOutcome ((C.run c).memoryData C.seed (C.checked c)) [w]) e

theorem join (e : ∀ c, OneStepEvidence (lanes C c).types)
    (valid : ∀ c, evidenceValid (lanes C c).scheme (C.checked c).start (C.checked c).final (e c)) :
    Joined C e :=
  joinPieces _ (fun c _ => (C.run c).onePiece C.seed (C.checked c)) e valid

variable (P : DirectProfile (lanes C))
  (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c))
  {groups eqs : ℕ} (B : Fin groups → DirectBatch E 3 eqs)
  (owner : Fin 3 → Fin groups) (A : Fin 3 → Fin eqs → ℕ → ℕ → E)

private def embedTable (W : ℕ → ZMod Q) : ℕ → E := fun x => algebraMap _ _ (W x)

private def padded {K : Type} [Zero K] (n : ℕ) (f : ℕ → K) (i : ℕ) := if i < 2 ^ n then f i else 0

/-- The polynomials on the Boolean cube must agree with the registered CCS rows and the
uncovered width-one columns of the assignment read from the same packed table (DR-034). -/
structure RowBinding {k : ℕ} (C : RowFrameN k) (P : DirectProfile (lanes C)) {link : HeaderLink C}
    (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c) (link c))
    (B : Fin groups → DirectBatch E k eqs) (owner : Fin k → Fin groups)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) : Prop where
  ccs : ∀ W c (i : Fin (2 ^ (6 + 19))),
    ∃ j : Fin (B (owner c)).members, (B (owner c)).run j = c ∧
      algebraMap (ZMod Q) E (toZ ((lanes C c).dk.cs.rowValC (P.directZ W c (hdr c).state) i)) =
        padded (B (owner c)).n ((B (owner c)).residual ((B (owner c)).ccs j)
          ((B (owner c)).columns P.wVars (embedTable W) A)) i.val
  lane : ∀ W c col, col ∉ (lanes C c).dk.cs.pubSet → (lanes C c).lay.span.width col = 1 →
    P.isLane c (binEquiv (C.cols c) col).val = true →
    ∃ j : Fin (B (owner c)).members, (B (owner c)).run j = c ∧
      let z := toZ (P.directZ W c (hdr c).state (binEquiv (C.cols c) col))
      algebraMap (ZMod Q) E (z * (z ^ 2 - 1)) =
        padded (B (owner c)).n ((B (owner c)).residual ((B (owner c)).lane j)
          ((B (owner c)).columns P.wVars (embedTable W) A)) (binEquiv (C.cols c) col).val

theorem padded_zero {f : ℕ → E} {n : ℕ} (h : ∀ i < 2 ^ n, f i = 0) (i : ℕ) :
    padded n f i = 0 := by
  unfold padded
  split_ifs with lt
  · exact h i lt
  · rfl

theorem RowBinding.assignment {k : ℕ} (C : RowFrameN k) (P : DirectProfile (lanes C)) {link : HeaderLink C}
    (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c) (link c))
    (B : Fin groups → DirectBatch E k eqs) (owner : Fin k → Fin groups)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) (rows : RowBinding C P hdr B owner A)
    (W : ℕ → ZMod Q) (clear : Cleared B A (embedTable W) P.wVars) (c : Fin k) :
    let state := (hdr c).state
    (lanes C c).dk.cs.satC (P.directZ W c state) = true ∧
    ∀ col : Fin (C.cols c) → Bool, col ∉ (lanes C c).dk.cs.pubSet →
      (lanes C c).lay.span.width col = 1 → P.isLane c (binEquiv (C.cols c) col).val = true →
        let v := toZ (P.directZ W c state (binEquiv (C.cols c) col))
        v * (v ^ 2 - 1) = 0 := by
  intro state
  constructor
  · simp only [FqCCS.satC, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq]
    intro i
    obtain ⟨j, _, value⟩ := rows.ccs W c i
    rw [padded_zero (clear (owner c) j).2] at value
    apply toZ_injective
    rw [toZ_zero]
    exact (algebraMap (ZMod Q) E).injective (value.trans (map_zero _).symm)
  · intro col priv width used
    obtain ⟨j, _, value⟩ := rows.lane W c col priv width used
    rw [padded_zero (clear (owner c) j).1] at value
    exact (algebraMap (ZMod Q) E).injective (value.trans (map_zero _).symm)

theorem joined_of_cleared (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    (W : ℕ → ZMod Q) (clear : Cleared B A (embedTable W) P.wVars) :
    Joined C (P.evidence (read C) hdr W) := by
  apply join
  intro c
  rw [← (aligned c).1, ← (aligned c).2]
  have checked := rows.assignment (C : RowFrame) P hdr B owner A W clear c
  exact P.clearOne (read C) (circuitSound C) hdr W c checked.1 checked.2

noncomputable def openingGame (C : RowFrame) (P : DirectProfile (lanes C))
    (B : Fin groups → DirectBatch E 3 eqs) (owner : Fin 3 → Fin groups)
    (A : Fin 3 → Fin eqs → ℕ → ℕ → E) : Game (Option (Option (ℕ → ZMod Q))) :=
  .recv (ℕ → ZMod Q) fun W => Game.bind (jointGame B owner A (embedTable W) P.wVars)
    fun ok => .pure (if ok then some (some W) else none)

def OpeningFailed (r : Option (Option (Option (ℕ → ZMod Q)))) : Prop :=
  r = some (some none) ∨ ∃ W, r = some (some (some W)) ∧ ¬ Joined C (P.evidence (read C) hdr W)

theorem opening_avoids (degrees : ∀ g, (B g).Degree)
    (routing : ∀ g j, owner ((B g).run j) = g) (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final) : (openingGame C P B owner A).Avoids (fun r => ¬ OpeningFailed C P hdr (some r)) := by
  intro W
  rw [avoids_bind]
  refine (jointGame_avoids B owner A (embedTable W) degrees routing).mono ?_
  rintro (_ | _) clear
  · simp [Avoids, OpeningFailed]
  · rintro (noWitness | ⟨W', h, bad⟩)
    · simp at noWitness
    cases h
    exact bad (joined_of_cleared C P hdr B owner A rows aligned W (clear rfl))

theorem opening_densityLe (C : RowFrame) (P : DirectProfile (lanes C))
    (B : Fin groups → DirectBatch E 3 eqs) (owner : Fin 3 → Fin groups)
    (A : Fin 3 → Fin eqs → ℕ → ℕ → E) {ε : ℝ} (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((3 + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) : (openingGame C P B owner A).DensityLe ε := by
  intro W
  exact densityLe_bind (jointGame_densityLe B owner A (embedTable W) degrees positive sizes mainSize)
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) (fun _ _ => trivial)

theorem ideal_sound (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g)
    (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((3 + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (s : Strategy (Option (Option (Option (ℕ → ZMod Q))))) (queries : ℕ) :
    prob s (restore (openingGame C P B owner A) queries []) (OpeningFailed C P hdr) ≤ queries * ε := by
  have avoids := opening_avoids C P hdr B owner A degrees routing rows aligned
  have density := opening_densityLe C P B owner A degrees positive sizes mainSize
  apply (prob_mono s _ ?_).trans (restore_sound _ s _ ε avoids density nonneg queries)
  rintro _ (rfl | ⟨W, rfl, bad⟩) h
  · exact h _ rfl (Or.inl rfl)
  · exact h _ rfl (Or.inr ⟨W, rfl, bad⟩)

theorem real_sound {Real : Type*} (wins : Real → ℝ) (queries : ℕ) (openingError : ℝ)
    (knowledge : OpeningKnowledge (openingGame C P B owner A) wins (OpeningFailed C P hdr)
      queries openingError)
    (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g)
    (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((3 + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) (real : Real) :
    wins real ≤ queries * ε + openingError :=
  knowledge.transfer (fun s => ideal_sound C P hdr B owner A degrees positive routing rows aligned
    nonneg sizes mainSize s queries) real

theorem checkpoint_sound {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening (openingGame C P B owner A) queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => OpeningFailed C P hdr ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g)
    (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((3 + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) (real : Real) :
    wins real ≤ queries * ε + (miss + collision) :=
  real_sound C P hdr B owner A wins queries (miss + collision)
    (OpeningKnowledge.of_checkpoint couple (by simp [OpeningFailed]) law hm hc)
    degrees positive routing rows aligned nonneg sizes mainSize real

end ThreeRunCreate

end ProtogaLattice.Exec.IVC.DirectFresh
