import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedLane

/-!
# Cube cells: rows of degree three for a batch whose rows hold a seventh power

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 2. A row of
the step CCS is `A · B − C + D^7`, so the lanes' sum-check of the direct close has degree 8.
With one committed cell `y` a row, the two rows `y − D^3` and `A · B − C + y · y · D` have
degree 3 and vanish together exactly when `y = D^3` and the first row vanishes.

* `cubeFactors`, `cubeFactors_prod`, `cubeFactors_length`: a term's factors with every three
  copies of one matrix replaced by the cube.
* `FqCCS.cubedComb`, `FqCCS.eval_cubedComb`, `FqCCS.cubedLongest`, `FqCCS.cubedComb_degree`:
  **a CCS's combination with cubes**, its value where the cube variable holds the cube, and its
  degree.
* `CubePlan`, `CubePlan.cubed`, `CubePlan.weights`: **the batch with cube members**: one more
  lane and one more member a cube, whose row is `y − D^3`.
* `CubePlan.columns_old`, `CubePlan.columns_cube`: the columns of the batch with cubes.
* `CubePlan.cleared_of_cubed`: **soundness**: a table that clears the batch with cubes clears
  the batch.
* `CubePlan.cubed_of_cleared`: **completeness**: a table that clears the batch and holds the
  cubes clears the batch with cubes.
* `CubePlan.cubes_of_cubed`: a table that clears the batch with cubes holds the cubes.
* `CubePlan.degree`: the batch with cubes has degree `d + 1` for rows of degree `d ≥ 3`.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset MvPolynomial ProtogaLattice.Exec ProtogaLattice.Compression.Lib

/-- **A term's factors with cubes**: the factors other than `d`, then one cube (`none`) for
every three copies of `d`, then the copies of `d` that are left. -/
def cubeFactors {s : ℕ} (d : Fin s) (L : List (Fin s)) : List (Option (Fin s)) :=
  (L.filter (· ≠ d)).map some ++ List.replicate (L.count d / 3) none ++
    List.replicate (L.count d % 3) (some d)

theorem prod_filter_count {s : ℕ} {R : Type} [CommMonoid R] (d : Fin s) (g : Fin s → R)
    (L : List (Fin s)) :
    (L.map g).prod = ((L.filter (· ≠ d)).map g).prod * g d ^ L.count d := by
  induction L with
  | nil => simp
  | cons a L ih =>
    by_cases h : a = d
    · subst h
      rw [List.map_cons, List.prod_cons, ih, List.filter_cons_of_neg (by simp),
        List.count_cons_self, pow_succ]
      exact mul_left_comm _ _ _ |>.trans (by rw [mul_comm (g a)])
    · rw [List.map_cons, List.prod_cons, ih, List.filter_cons_of_pos (by simpa using h),
        List.map_cons, List.prod_cons, List.count_cons_of_ne h, mul_assoc]

/-- **The factors with cubes have the term's product** where the cube holds the cube of
`d`'s value. -/
theorem cubeFactors_prod {s : ℕ} {R : Type} [CommMonoid R] (d : Fin s)
    (f : Option (Fin s) → R) (cube : f none = f (some d) ^ 3) (L : List (Fin s)) :
    ((cubeFactors d L).map f).prod = (L.map fun l => f (some l)).prod := by
  rw [prod_filter_count d (fun l => f (some l)) L]
  unfold cubeFactors
  rw [List.map_append, List.map_append, List.prod_append, List.prod_append, List.map_map,
    List.map_replicate, List.map_replicate, List.prod_replicate, List.prod_replicate, cube,
    ← pow_mul, mul_assoc, ← pow_add]
  conv_rhs => rw [← Nat.div_add_mod (L.count d) 3]
  rfl

theorem cubeFactors_length {s : ℕ} (d : Fin s) (L : List (Fin s)) :
    (cubeFactors d L).length = L.length - L.count d + L.count d / 3 + L.count d % 3 := by
  unfold cubeFactors
  rw [List.length_append, List.length_append, List.length_map, List.length_replicate,
    List.length_replicate]
  have split := List.length_eq_length_filter_add (l := L) (fun x => decide (x ≠ d))
  have count : L.count d = (L.filter fun x => !decide (x ≠ d)).length := by
    rw [List.count_eq_length_filter]
    congr 1
    refine List.filter_congr fun x _ => ?_
    by_cases h : x = d <;> simp [h]
  omega

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.FqCCS

open MvPolynomial ProtogaLattice.Exec.IVC.DirectFresh

variable {q : ℕ} [NeZero q] [Fact q.Prime] {M s m : ℕ} {K : Type} [Field K] [Algebra (ZMod q) K]

/-- **A CCS's combination with cubes of matrix `d`**: the variable `none` is the cube and
`some l` is matrix `l`. -/
noncomputable def cubedComb (C : FqCCS q (2 ^ m) M s) (d : Fin s) :
    MvPolynomial (Option (Fin s)) K :=
  (C.terms.map fun T => MvPolynomial.C (algebraMap (ZMod q) K (toZ T.1)) *
    ((cubeFactors d T.2).map fun l => X l).prod).sum

omit [NeZero q] in
/-- **Where the cube variable holds the cube of matrix `d`'s value, the combination with cubes
is the CCS's combination.** -/
theorem eval_cubedComb (C : FqCCS q (2 ^ m) M s) (d : Fin s) (v : Option (Fin s) → K)
    (cube : v none = v (some d) ^ 3) :
    eval v (C.cubedComb (K := K) d) = eval (fun l => v (some l)) (C.termComb (K := K)) := by
  unfold cubedComb termComb
  rw [map_list_sum, map_list_sum, List.map_map, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, map_mul, eval_C, map_list_prod, List.map_map]
  congr 1
  have left : (List.map (⇑(eval v) ∘ fun l => (X l : MvPolynomial (Option (Fin s)) K))
      (cubeFactors d T.2)) = (cubeFactors d T.2).map v :=
    List.map_congr_left fun l _ => by simp
  have right : (List.map (⇑(eval fun l => v (some l)) ∘ fun l => (X l : MvPolynomial (Fin s) K))
      T.2) = T.2.map fun l => v (some l) :=
    List.map_congr_left fun l _ => by simp
  rw [left, right]
  exact cubeFactors_prod d v cube T.2

/-- The largest number of factors of a term with cubes. -/
def cubedLongest (C : FqCCS q (2 ^ m) M s) (d : Fin s) : ℕ :=
  (C.terms.map fun T => (cubeFactors d T.2).length).foldr max 0

omit [NeZero q] [Fact q.Prime] in
theorem length_le_cubedLongest (C : FqCCS q (2 ^ m) M s) (d : Fin s) :
    ∀ T ∈ C.terms, (cubeFactors d T.2).length ≤ C.cubedLongest d := by
  unfold cubedLongest
  induction C.terms with
  | nil => exact fun _ h => nomatch h
  | cons U L ih =>
    intro T hT
    rw [List.map_cons, List.foldr_cons]
    rcases List.mem_cons.mp hT with rfl | hT
    · exact le_max_left _ _
    · exact (ih T hT).trans (le_max_right _ _)

omit [NeZero q] in
/-- **The combination with cubes has the degree of its longest term.** -/
theorem cubedComb_degree (C : FqCCS q (2 ^ m) M s) (d : Fin s) :
    (C.cubedComb (K := K) d).totalDegree ≤ C.cubedLongest d := by
  refine totalDegree_list_sum_le _ _ fun p hp => ?_
  obtain ⟨T, hT, rfl⟩ := List.mem_map.mp hp
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C, zero_add]
  exact (totalDegree_list_X_prod_le _).trans (C.length_le_cubedLongest d T hT)

end ProtogaLattice.Exec.FqCCS

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset MvPolynomial ProtogaLattice.Exec ProtogaLattice.Compression.Lib

variable {E : Type} [Field E] {k eqs : ℕ}

/-- **A plan of cubes for a batch**: the columns whose cubes the table holds, the value of a
cube's lane that holds it, and for each member a row over the batch's columns and the cubes
that agrees with the member's row where every cube column holds the cube of its source. -/
structure CubePlan (B : DirectBatch E k eqs) where
  cubes : ℕ
  source : Fin cubes → Fin B.members × Fin eqs
  slot : Fin eqs
  ccs : Fin B.members → MvPolynomial (Fin (B.members + cubes) × Option (Fin eqs)) E
  agree : ∀ (j : Fin B.members) (v : Fin (B.members + cubes) × Option (Fin eqs) → E),
    (∀ t, v (Fin.natAdd B.members t, some slot) =
      v (Fin.castAdd cubes (source t).1, some (source t).2) ^ 3) →
    eval v (ccs j) = eval (fun p => v (Fin.castAdd cubes p.1, p.2)) (B.ccs j)

namespace CubePlan

variable {B : DirectBatch E k eqs} (P : CubePlan B)

/-- A column of the batch among the columns of the batch with cubes. -/
def old (p : Fin B.members × Option (Fin eqs)) : Fin (B.members + P.cubes) × Option (Fin eqs) :=
  (Fin.castAdd P.cubes p.1, p.2)

/-- The column of cube `t`. -/
def cube (t : Fin P.cubes) : Fin (B.members + P.cubes) × Option (Fin eqs) :=
  (Fin.natAdd B.members t, some P.slot)

/-- **The batch with cubes**, of degree `d`: the batch's members with the plan's rows, and one
member a cube on its own lane, whose row is the cube column less the cube of its source. -/
noncomputable def cubed (d : ℕ) : DirectBatch E (k + P.cubes) eqs where
  n := B.n
  d := d
  members := B.members + P.cubes
  run := Fin.append (fun j => Fin.castAdd P.cubes (B.run j)) (Fin.natAdd k)
  known p i := Fin.addCases (motive := fun _ => E) (fun j => B.known (j, p.2) i) (fun _ => 0) p.1
  lane := Fin.append (fun j => rename P.old (B.lane j)) fun _ => 0
  ccs := Fin.append P.ccs fun t => X (P.cube t) - X (P.old ((P.source t).1, some (P.source t).2)) ^ 3

/-- **The weights of the batch with cubes**: the batch's weights on its lanes, and `Y t` at
the cube's value of cube `t`'s lane. -/
def weights (A : Fin k → Fin eqs → ℕ → ℕ → E) (Y : Fin P.cubes → ℕ → ℕ → E) :
    Fin (k + P.cubes) → Fin eqs → ℕ → ℕ → E :=
  Fin.append A fun t e i x => if e = P.slot then Y t i x else 0

variable (d : ℕ) (w : ℕ) (W : ℕ → E) (A : Fin k → Fin eqs → ℕ → ℕ → E)
  (Y : Fin P.cubes → ℕ → ℕ → E)

/-- **A column of the batch is the same column of the batch with cubes.** -/
theorem columns_old (p : Fin B.members × Option (Fin eqs)) (i : ℕ) :
    (P.cubed d).columns w W (P.weights A Y) (P.old p) i = B.columns w W A p i := by
  obtain ⟨j, o⟩ := p
  unfold DirectBatch.columns
  have known : (P.cubed d).known (P.old (j, o)) i = B.known (j, o) i := by
    simp only [cubed, old, Fin.addCases_left]
  have run : (P.cubed d).run (Fin.castAdd P.cubes j) = Fin.castAdd P.cubes (B.run j) := by
    simp only [cubed, Fin.append_left]
  rw [known]
  cases o with
  | none => rfl
  | some e =>
    change _ + cubeSum w (fun x => W x * P.weights A Y ((P.cubed d).run (Fin.castAdd P.cubes j))
      e i x) = _
    rw [run]
    unfold weights
    simp only [Fin.append_left]

/-- **A cube's column is the table against the cube's weights.** -/
theorem columns_cube (t : Fin P.cubes) (i : ℕ) :
    (P.cubed d).columns w W (P.weights A Y) (P.cube t) i = cubeSum w fun x => W x * Y t i x := by
  unfold DirectBatch.columns
  have known : (P.cubed d).known (P.cube t) i = 0 := by
    simp only [cubed, cube, Fin.addCases_right]
  have run : (P.cubed d).run (Fin.natAdd B.members t) = Fin.natAdd k t := by
    simp only [cubed, Fin.append_right]
  rw [known, zero_add]
  change cubeSum w (fun x => W x * P.weights A Y ((P.cubed d).run (Fin.natAdd B.members t))
    P.slot i x) = _
  rw [run]
  unfold weights
  simp only [Fin.append_right, ite_true]

theorem lane_old (j : Fin B.members) :
    (P.cubed d).lane (Fin.castAdd P.cubes j) = rename P.old (B.lane j) :=
  Fin.append_left (fun j => rename P.old (B.lane j)) (fun _ => 0) j

theorem lane_cube (t : Fin P.cubes) : (P.cubed d).lane (Fin.natAdd B.members t) = 0 :=
  Fin.append_right (fun j => rename P.old (B.lane j)) (fun _ => 0) t

theorem ccs_old (j : Fin B.members) : (P.cubed d).ccs (Fin.castAdd P.cubes j) = P.ccs j :=
  Fin.append_left P.ccs
    (fun t => X (P.cube t) - X (P.old ((P.source t).1, some (P.source t).2)) ^ 3) j

theorem ccs_cube (t : Fin P.cubes) :
    (P.cubed d).ccs (Fin.natAdd B.members t) =
      X (P.cube t) - X (P.old ((P.source t).1, some (P.source t).2)) ^ 3 :=
  Fin.append_right P.ccs
    (fun t => X (P.cube t) - X (P.old ((P.source t).1, some (P.source t).2)) ^ 3) t

theorem residual_lane_old (j : Fin B.members) (i : ℕ) :
    (P.cubed d).residual ((P.cubed d).lane (Fin.castAdd P.cubes j))
        ((P.cubed d).columns w W (P.weights A Y)) i =
      B.residual (B.lane j) (B.columns w W A) i := by
  have lane := P.lane_old d j
  refine (congrArg (eval fun s : Fin (B.members + P.cubes) × Option (Fin eqs) =>
    (P.cubed d).columns w W (P.weights A Y) s i) lane).trans ((eval_rename _ _ _).trans ?_)
  exact congrArg (fun v => eval v (B.lane j)) (funext fun p => P.columns_old d w W A Y p i)

theorem residual_lane_cube (t : Fin P.cubes) (i : ℕ) :
    (P.cubed d).residual ((P.cubed d).lane (Fin.natAdd B.members t))
        ((P.cubed d).columns w W (P.weights A Y)) i = 0 := by
  have lane := P.lane_cube d t
  exact (congrArg (eval fun s : Fin (B.members + P.cubes) × Option (Fin eqs) =>
    (P.cubed d).columns w W (P.weights A Y) s i) lane).trans (map_zero _)

/-- **A cube member's residual**: the cube column less the cube of its source. -/
theorem residual_ccs_cube (t : Fin P.cubes) (i : ℕ) :
    (P.cubed d).residual ((P.cubed d).ccs (Fin.natAdd B.members t))
        ((P.cubed d).columns w W (P.weights A Y)) i =
      (cubeSum w fun x => W x * Y t i x) -
        B.columns w W A ((P.source t).1, some (P.source t).2) i ^ 3 := by
  have ccs := P.ccs_cube d t
  refine (congrArg (eval fun s : Fin (B.members + P.cubes) × Option (Fin eqs) =>
    (P.cubed d).columns w W (P.weights A Y) s i) ccs).trans ((map_sub _ _ _).trans ?_)
  exact congrArg₂ (· - ·) ((eval_X _).trans (P.columns_cube d w W A Y t i))
    ((map_pow _ _ _).trans (congrArg (· ^ 3) ((eval_X _).trans (P.columns_old d w W A Y _ i))))

/-- **Where the cubes hold, a member's residual with cubes is the member's residual.** -/
theorem residual_ccs_old (j : Fin B.members) (i : ℕ)
    (cubes : ∀ t, (cubeSum w fun x => W x * Y t i x) =
      B.columns w W A ((P.source t).1, some (P.source t).2) i ^ 3) :
    (P.cubed d).residual ((P.cubed d).ccs (Fin.castAdd P.cubes j))
        ((P.cubed d).columns w W (P.weights A Y)) i =
      B.residual (B.ccs j) (B.columns w W A) i := by
  have ccs := P.ccs_old d j
  refine (congrArg (eval fun s : Fin (B.members + P.cubes) × Option (Fin eqs) =>
    (P.cubed d).columns w W (P.weights A Y) s i) ccs).trans ((P.agree j _ fun t => ?_).trans ?_)
  · have cubeCol := P.columns_cube d w W A Y t i
    have srcCol := P.columns_old d w W A Y ((P.source t).1, some (P.source t).2) i
    unfold cube at cubeCol
    unfold old at srcCol
    rw [cubeCol, srcCol]
    exact cubes t
  · exact congrArg (fun v => eval v (B.ccs j)) (funext fun p => P.columns_old d w W A Y p i)

/-- **A table that clears the batch with cubes holds the cubes** on every row. -/
theorem cubes_of_cubed
    (cleared : ∀ j, ∀ i < 2 ^ (P.cubed d).n, (P.cubed d).residual ((P.cubed d).ccs j)
      ((P.cubed d).columns w W (P.weights A Y)) i = 0) (t : Fin P.cubes) (i : ℕ)
    (row : i < 2 ^ B.n) :
    (cubeSum w fun x => W x * Y t i x) =
      B.columns w W A ((P.source t).1, some (P.source t).2) i ^ 3 :=
  sub_eq_zero.mp ((P.residual_ccs_cube d w W A Y t i).symm.trans
    (cleared (Fin.natAdd B.members t) i row))

/-- **Soundness of the cubes.** A table that clears the batch with cubes clears the batch:
every lane and row residual of every member vanishes on the batch's rows. -/
theorem cleared_of_cubed
    (cleared : ∀ j, (∀ i < 2 ^ (P.cubed d).n, (P.cubed d).residual ((P.cubed d).lane j)
        ((P.cubed d).columns w W (P.weights A Y)) i = 0) ∧
      ∀ i < 2 ^ (P.cubed d).n, (P.cubed d).residual ((P.cubed d).ccs j)
        ((P.cubed d).columns w W (P.weights A Y)) i = 0) (j : Fin B.members) :
    (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0 := by
  refine ⟨fun i row => ?_, fun i row => ?_⟩
  · rw [← P.residual_lane_old d w W A Y j i]
    exact (cleared (Fin.castAdd P.cubes j)).1 i row
  · rw [← P.residual_ccs_old d w W A Y j i fun t =>
      P.cubes_of_cubed d w W A Y (fun j => (cleared j).2) t i row]
    exact (cleared (Fin.castAdd P.cubes j)).2 i row

/-- **Completeness of the cubes.** A table that clears the batch and holds the cube of each
source on every row clears the batch with cubes. -/
theorem cubed_of_cleared
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0)
    (cubes : ∀ t, ∀ i < 2 ^ B.n, (cubeSum w fun x => W x * Y t i x) =
      B.columns w W A ((P.source t).1, some (P.source t).2) i ^ 3)
    (j : Fin (P.cubed d).members) :
    (∀ i < 2 ^ (P.cubed d).n, (P.cubed d).residual ((P.cubed d).lane j)
        ((P.cubed d).columns w W (P.weights A Y)) i = 0) ∧
      ∀ i < 2 ^ (P.cubed d).n, (P.cubed d).residual ((P.cubed d).ccs j)
        ((P.cubed d).columns w W (P.weights A Y)) i = 0 := by
  induction j using Fin.addCases with
  | left j =>
    refine ⟨fun i row => ?_, fun i row => ?_⟩
    · rw [P.residual_lane_old]
      exact (cleared j).1 i row
    · rw [P.residual_ccs_old d w W A Y j i fun t => cubes t i row]
      exact (cleared j).2 i row
  | right t =>
    refine ⟨fun i _ => P.residual_lane_cube d w W A Y t i, fun i row => ?_⟩
    rw [P.residual_ccs_cube, cubes t i row, sub_self]

/-- **The batch with cubes has degree `d + 1`** when the batch's lane rows and the plan's rows
have degree at most `d` and `d` is at least 3. -/
theorem degree [Fintype E] [DecidableEq E] {d : ℕ} (three : 3 ≤ d)
    (lanes : ∀ j, (B.lane j).totalDegree ≤ d) (rows : ∀ j, (P.ccs j).totalDegree ≤ d) :
    (P.cubed (d + 1)).Degree := by
  refine SharedLane.degree_of_members _ rfl fun j => ?_
  induction j using Fin.addCases with
  | left j =>
    exact ⟨P.lane_old (d + 1) j ▸ (totalDegree_rename_le _ _).trans (lanes j),
      P.ccs_old (d + 1) j ▸ rows j⟩
  | right t =>
    have cubeRow : (X (P.cube t) - X (P.old ((P.source t).1, some (P.source t).2)) ^ 3 :
        MvPolynomial (Fin (B.members + P.cubes) × Option (Fin eqs)) E).totalDegree ≤ d := by
      refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
      · rw [totalDegree_X]
        omega
      · refine (totalDegree_pow _ _).trans ?_
        rw [totalDegree_X]
        omega
    exact ⟨P.lane_cube (d + 1) t ▸ by simp, P.ccs_cube (d + 1) t ▸ cubeRow⟩

end CubePlan

end ProtogaLattice.Exec.IVC.DirectFresh
