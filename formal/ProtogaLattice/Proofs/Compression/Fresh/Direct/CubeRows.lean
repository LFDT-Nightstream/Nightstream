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
* `Extension`, `Extension.extended`, `Extension.weights`: **a batch with more members**, each on
  its own lane, and other rows for the batch's members that agree with the batch's rows where
  the new members' rows vanish.
* `Extension.columns_old`, `Extension.columns_new`: the columns of the extended batch.
* `Extension.cleared_of_extended`: **soundness**: a table that clears the extended batch clears
  the batch.
* `Extension.extended_of_cleared`: **completeness**: a table that clears the batch and the new
  members clears the extended batch.
* `Extension.degree`: the extended batch has degree `d + 1` for rows of degree `d`.
* `cubeRow`, `eval_cubeRow`, `cubeRow_degree`, `Extension.ofCubes`: the row `y − D^3` of a cube
  member, and **the extension by cube members**.
* `Extension.ofCubes_held`: a cube member's rows vanish at a row where its cell holds the cube.
* `cubedRowGate`, `eval_cubedRowGate`, `cubedRowGate_degree`: the row `a · b − c + y · y · s`.
* `SharedLane.cubedPoly`, `SharedLane.eval_cubedPoly`, `SharedLane.cubedPoly_degree`: a shared
  lane's row with cubes, in an extended batch's variables.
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

/-- **An extension of a batch by `extra` members**, each on a lane of its own: the new members'
known parts and their two rows, and for each member of the batch a row over the columns of
both that agrees with the member's row wherever the new members' rows vanish. -/
structure Extension (B : DirectBatch E k eqs) (extra : ℕ) where
  known : Fin extra → Option (Fin eqs) → ℕ → E
  lane : Fin extra → MvPolynomial (Fin (B.members + extra) × Option (Fin eqs)) E
  rows : Fin extra → MvPolynomial (Fin (B.members + extra) × Option (Fin eqs)) E
  ccs : Fin B.members → MvPolynomial (Fin (B.members + extra) × Option (Fin eqs)) E
  agree : ∀ (j : Fin B.members) (v : Fin (B.members + extra) × Option (Fin eqs) → E),
    (∀ t, eval v (lane t) = 0 ∧ eval v (rows t) = 0) →
    eval v (ccs j) = eval (fun p => v (Fin.castAdd extra p.1, p.2)) (B.ccs j)

namespace Extension

variable {B : DirectBatch E k eqs} {extra : ℕ} (P : Extension B extra)

/-- A column of the batch among the columns of the extended batch. -/
def old (_ : Extension B extra) (p : Fin B.members × Option (Fin eqs)) :
    Fin (B.members + extra) × Option (Fin eqs) :=
  (Fin.castAdd extra p.1, p.2)

/-- **The extended batch**, of degree `d`: the batch's members with the extension's rows, and
the new members, member `t` on lane `k + t`. -/
noncomputable def extended (d : ℕ) : DirectBatch E (k + extra) eqs where
  n := B.n
  d := d
  members := B.members + extra
  run := Fin.append (fun j => Fin.castAdd extra (B.run j)) (Fin.natAdd k)
  known p i := Fin.addCases (motive := fun _ => E) (fun j => B.known (j, p.2) i)
    (fun t => P.known t p.2 i) p.1
  lane := Fin.append (fun j => rename P.old (B.lane j)) P.lane
  ccs := Fin.append P.ccs P.rows

/-- **The weights of the extended batch**: the batch's weights on its lanes and `Y` on the new
lanes. -/
def weights (_ : Extension B extra) (A : Fin k → Fin eqs → ℕ → ℕ → E)
    (Y : Fin extra → Fin eqs → ℕ → ℕ → E) : Fin (k + extra) → Fin eqs → ℕ → ℕ → E :=
  Fin.append A Y

variable (d : ℕ) (w : ℕ) (W : ℕ → E) (A : Fin k → Fin eqs → ℕ → ℕ → E)
  (Y : Fin extra → Fin eqs → ℕ → ℕ → E)

/-- **A column of the batch is the same column of the extended batch.** -/
theorem columns_old (p : Fin B.members × Option (Fin eqs)) (i : ℕ) :
    (P.extended d).columns w W (P.weights A Y) (P.old p) i = B.columns w W A p i := by
  obtain ⟨j, o⟩ := p
  unfold DirectBatch.columns
  have known : (P.extended d).known (P.old (j, o)) i = B.known (j, o) i := by
    simp only [extended, old, Fin.addCases_left]
  have run : (P.extended d).run (Fin.castAdd extra j) = Fin.castAdd extra (B.run j) := by
    simp only [extended, Fin.append_left]
  rw [known]
  cases o with
  | none => rfl
  | some e =>
    change _ + cubeSum w (fun x => W x * P.weights A Y ((P.extended d).run (Fin.castAdd extra j))
      e i x) = _
    rw [run]
    unfold weights
    simp only [Fin.append_left]

/-- **A column of a new member**: its known part, and for a named value the table against the
new lane's weights. -/
theorem columns_new (t : Fin extra) (o : Option (Fin eqs)) (i : ℕ) :
    (P.extended d).columns w W (P.weights A Y) (Fin.natAdd B.members t, o) i =
      P.known t o i + match o with
        | none => 0
        | some e => cubeSum w fun x => W x * Y t e i x := by
  unfold DirectBatch.columns
  have known : (P.extended d).known (Fin.natAdd B.members t, o) i = P.known t o i := by
    simp only [extended, Fin.addCases_right]
  have run : (P.extended d).run (Fin.natAdd B.members t) = Fin.natAdd k t := by
    simp only [extended, Fin.append_right]
  rw [known]
  cases o with
  | none => rfl
  | some e =>
    change _ + cubeSum w (fun x => W x * P.weights A Y ((P.extended d).run (Fin.natAdd B.members t))
      e i x) = _
    rw [run]
    unfold weights
    simp only [Fin.append_right]

theorem run_old (j : Fin B.members) :
    (P.extended d).run (Fin.castAdd extra j) = Fin.castAdd extra (B.run j) :=
  Fin.append_left (fun j => Fin.castAdd extra (B.run j)) (Fin.natAdd k) j

theorem run_new (t : Fin extra) : (P.extended d).run (Fin.natAdd B.members t) = Fin.natAdd k t :=
  Fin.append_right (fun j => Fin.castAdd extra (B.run j)) (Fin.natAdd k) t

theorem lane_old (j : Fin B.members) :
    (P.extended d).lane (Fin.castAdd extra j) = rename P.old (B.lane j) :=
  Fin.append_left (fun j => rename P.old (B.lane j)) P.lane j

theorem lane_new (t : Fin extra) : (P.extended d).lane (Fin.natAdd B.members t) = P.lane t :=
  Fin.append_right (fun j => rename P.old (B.lane j)) P.lane t

theorem ccs_old (j : Fin B.members) : (P.extended d).ccs (Fin.castAdd extra j) = P.ccs j :=
  Fin.append_left P.ccs P.rows j

theorem ccs_new (t : Fin extra) : (P.extended d).ccs (Fin.natAdd B.members t) = P.rows t :=
  Fin.append_right P.ccs P.rows t

theorem residual_lane_old (j : Fin B.members) (i : ℕ) :
    (P.extended d).residual ((P.extended d).lane (Fin.castAdd extra j))
        ((P.extended d).columns w W (P.weights A Y)) i =
      B.residual (B.lane j) (B.columns w W A) i := by
  refine (congrArg (eval fun s : Fin (B.members + extra) × Option (Fin eqs) =>
    (P.extended d).columns w W (P.weights A Y) s i) (P.lane_old d j)).trans
      ((eval_rename _ _ _).trans ?_)
  exact congrArg (fun v => eval v (B.lane j)) (funext fun p => P.columns_old d w W A Y p i)

/-- **Where the new members' rows vanish, a member's residual in the extended batch is the
member's residual.** -/
theorem residual_ccs_old (j : Fin B.members) (i : ℕ)
    (held : ∀ t, (P.extended d).residual ((P.extended d).lane (Fin.natAdd B.members t))
          ((P.extended d).columns w W (P.weights A Y)) i = 0 ∧
        (P.extended d).residual ((P.extended d).ccs (Fin.natAdd B.members t))
          ((P.extended d).columns w W (P.weights A Y)) i = 0) :
    (P.extended d).residual ((P.extended d).ccs (Fin.castAdd extra j))
        ((P.extended d).columns w W (P.weights A Y)) i =
      B.residual (B.ccs j) (B.columns w W A) i := by
  refine (congrArg (eval fun s : Fin (B.members + extra) × Option (Fin eqs) =>
    (P.extended d).columns w W (P.weights A Y) s i) (P.ccs_old d j)).trans
      ((P.agree j _ fun t => ⟨?_, ?_⟩).trans ?_)
  · exact (congrArg (eval fun s : Fin (B.members + extra) × Option (Fin eqs) =>
      (P.extended d).columns w W (P.weights A Y) s i) (P.lane_new d t)).symm.trans (held t).1
  · exact (congrArg (eval fun s : Fin (B.members + extra) × Option (Fin eqs) =>
      (P.extended d).columns w W (P.weights A Y) s i) (P.ccs_new d t)).symm.trans (held t).2
  · exact congrArg (fun v => eval v (B.ccs j)) (funext fun p => P.columns_old d w W A Y p i)

/-- **Soundness of the extension.** A table that clears the extended batch clears the batch:
every lane and row residual of every member vanishes on the batch's rows. -/
theorem cleared_of_extended
    (cleared : ∀ j, (∀ i < 2 ^ (P.extended d).n, (P.extended d).residual ((P.extended d).lane j)
        ((P.extended d).columns w W (P.weights A Y)) i = 0) ∧
      ∀ i < 2 ^ (P.extended d).n, (P.extended d).residual ((P.extended d).ccs j)
        ((P.extended d).columns w W (P.weights A Y)) i = 0) (j : Fin B.members) :
    (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0 := by
  refine ⟨fun i row => ?_, fun i row => ?_⟩
  · rw [← P.residual_lane_old d w W A Y j i]
    exact (cleared (Fin.castAdd extra j)).1 i row
  · rw [← P.residual_ccs_old d w W A Y j i fun t =>
      ⟨(cleared (Fin.natAdd B.members t)).1 i row, (cleared (Fin.natAdd B.members t)).2 i row⟩]
    exact (cleared (Fin.castAdd extra j)).2 i row

/-- **Completeness of the extension.** A table that clears the batch and the new members
clears the extended batch. -/
theorem extended_of_cleared
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0)
    (held : ∀ t, ∀ i < 2 ^ B.n,
      (P.extended d).residual ((P.extended d).lane (Fin.natAdd B.members t))
          ((P.extended d).columns w W (P.weights A Y)) i = 0 ∧
        (P.extended d).residual ((P.extended d).ccs (Fin.natAdd B.members t))
          ((P.extended d).columns w W (P.weights A Y)) i = 0)
    (j : Fin (P.extended d).members) :
    (∀ i < 2 ^ (P.extended d).n, (P.extended d).residual ((P.extended d).lane j)
        ((P.extended d).columns w W (P.weights A Y)) i = 0) ∧
      ∀ i < 2 ^ (P.extended d).n, (P.extended d).residual ((P.extended d).ccs j)
        ((P.extended d).columns w W (P.weights A Y)) i = 0 := by
  induction j using Fin.addCases with
  | left j =>
    refine ⟨fun i row => ?_, fun i row => ?_⟩
    · rw [P.residual_lane_old]
      exact (cleared j).1 i row
    · rw [P.residual_ccs_old d w W A Y j i fun t => held t i row]
      exact (cleared j).2 i row
  | right t => exact ⟨fun i row => (held t i row).1, fun i row => (held t i row).2⟩

/-- **The extended batch has degree `d + 1`** when the batch's lane rows and the extension's
rows have degree at most `d`. -/
theorem degree [Fintype E] [DecidableEq E] {d : ℕ}
    (lanes : ∀ j, (B.lane j).totalDegree ≤ d) (ccs : ∀ j, (P.ccs j).totalDegree ≤ d)
    (newLanes : ∀ t, (P.lane t).totalDegree ≤ d) (newRows : ∀ t, (P.rows t).totalDegree ≤ d) :
    (P.extended (d + 1)).Degree := by
  refine SharedLane.degree_of_members _ rfl fun j => ?_
  induction j using Fin.addCases with
  | left j =>
    exact ⟨P.lane_old (d + 1) j ▸ (totalDegree_rename_le _ _).trans (lanes j),
      P.ccs_old (d + 1) j ▸ ccs j⟩
  | right t => exact ⟨P.lane_new (d + 1) t ▸ newLanes t, P.ccs_new (d + 1) t ▸ newRows t⟩

end Extension

/-- **The row of a cube member**: the column `y` less the cube of the column `x`. -/
noncomputable def cubeRow {σ : Type} (y x : σ) : MvPolynomial σ E :=
  X y - X x ^ 3

theorem eval_cubeRow {σ : Type} (y x : σ) (v : σ → E) :
    eval v (cubeRow y x) = v y - v x ^ 3 := by
  unfold cubeRow
  rw [map_sub, map_pow, eval_X, eval_X]

theorem cubeRow_degree {σ : Type} (y x : σ) : (cubeRow (E := E) y x).totalDegree ≤ 3 := by
  unfold cubeRow
  refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
  · rw [totalDegree_X]
    norm_num
  · refine (totalDegree_pow _ _).trans ?_
    rw [totalDegree_X]

/-- **The extension of a batch by cube members.** Cube `t` has no known part, no lane row, and
the row `y − x^3` of its value `y` and the value `x` of member `src t`. The rows that replace
the batch's agree with them where each cube's value holds the cube of its source. -/
noncomputable def Extension.ofCubes (B : DirectBatch E k eqs) {extra : ℕ}
    (src : Fin extra → Fin B.members) (y x : Fin eqs)
    (ccs : Fin B.members → MvPolynomial (Fin (B.members + extra) × Option (Fin eqs)) E)
    (agree : ∀ (j : Fin B.members) (v : Fin (B.members + extra) × Option (Fin eqs) → E),
      (∀ t, v (Fin.natAdd B.members t, some y) = v (Fin.castAdd extra (src t), some x) ^ 3) →
      eval v (ccs j) = eval (fun p => v (Fin.castAdd extra p.1, p.2)) (B.ccs j)) :
    Extension B extra where
  known _ _ _ := 0
  lane _ := 0
  rows t := cubeRow (Fin.natAdd B.members t, some y) (Fin.castAdd extra (src t), some x)
  ccs := ccs
  agree j v held := agree j v fun t =>
    sub_eq_zero.mp ((eval_cubeRow _ _ v).symm.trans (held t).2)

/-- **A cube member's rows vanish at a row where its cell holds the cube**: the table against
the cube lane's weights is the cube of the source member's value. -/
theorem Extension.ofCubes_held (B : DirectBatch E k eqs) {extra : ℕ}
    (src : Fin extra → Fin B.members) (y x : Fin eqs)
    (ccs : Fin B.members → MvPolynomial (Fin (B.members + extra) × Option (Fin eqs)) E)
    (agree : ∀ (j : Fin B.members) (v : Fin (B.members + extra) × Option (Fin eqs) → E),
      (∀ t, v (Fin.natAdd B.members t, some y) = v (Fin.castAdd extra (src t), some x) ^ 3) →
      eval v (ccs j) = eval (fun p => v (Fin.castAdd extra p.1, p.2)) (B.ccs j))
    (d w : ℕ) (W : ℕ → E) (A : Fin k → Fin eqs → ℕ → ℕ → E)
    (Y : Fin extra → Fin eqs → ℕ → ℕ → E) (t : Fin extra) (i : ℕ)
    (cube : (cubeSum w fun z => W z * Y t y i z) = B.columns w W A (src t, some x) i ^ 3) :
    ((Extension.ofCubes B src y x ccs agree).extended d).residual
          (((Extension.ofCubes B src y x ccs agree).extended d).lane (Fin.natAdd B.members t))
          (((Extension.ofCubes B src y x ccs agree).extended d).columns w W
            ((Extension.ofCubes B src y x ccs agree).weights A Y)) i = 0 ∧
      ((Extension.ofCubes B src y x ccs agree).extended d).residual
          (((Extension.ofCubes B src y x ccs agree).extended d).ccs (Fin.natAdd B.members t))
          (((Extension.ofCubes B src y x ccs agree).extended d).columns w W
            ((Extension.ofCubes B src y x ccs agree).weights A Y)) i = 0 := by
  refine ⟨?_, ?_⟩
  · refine (congrArg (eval fun s : Fin (B.members + extra) × Option (Fin eqs) =>
      ((Extension.ofCubes B src y x ccs agree).extended d).columns w W
        ((Extension.ofCubes B src y x ccs agree).weights A Y) s i)
      ((Extension.ofCubes B src y x ccs agree).lane_new d t)).trans ?_
    exact map_zero _
  · refine (congrArg (eval fun s : Fin (B.members + extra) × Option (Fin eqs) =>
      ((Extension.ofCubes B src y x ccs agree).extended d).columns w W
        ((Extension.ofCubes B src y x ccs agree).weights A Y) s i)
      ((Extension.ofCubes B src y x ccs agree).ccs_new d t)).trans ?_
    refine (eval_cubeRow _ _ _).trans (sub_eq_zero.mpr ?_)
    have new := (Extension.ofCubes B src y x ccs agree).columns_new d w W A Y t (some y) i
    have old := (Extension.ofCubes B src y x ccs agree).columns_old d w W A Y (src t, some x) i
    refine new.trans (Eq.trans ?_ (congrArg (· ^ 3) old.symm))
    change 0 + _ = _
    rw [zero_add]
    exact cube

section RowGate

variable {σ : Type}

/-- **The row `a · b − c + y · y · s`** of a lane of rows with a cube: the columns `col` and the
cube's column `y`. -/
noncomputable def cubedRowGate (col : Fin 4 → σ) (y : σ) : MvPolynomial σ E :=
  X (col 0) * X (col 1) - X (col 2) + X y * X y * X (col 3)

/-- **Where the cube's column holds the cube of `s`, the row with the cube is the row
`a · b − c + s^7`.** -/
theorem eval_cubedRowGate (col : Fin 4 → σ) (y : σ) (v : σ → E) (cube : v y = v (col 3) ^ 3) :
    eval v (cubedRowGate col y) = v (col 0) * v (col 1) - v (col 2) + v (col 3) ^ 7 := by
  unfold cubedRowGate
  simp only [map_add, map_sub, map_mul, eval_X, cube]
  ring

theorem cubedRowGate_degree (col : Fin 4 → σ) (y : σ) :
    (cubedRowGate (E := E) col y).totalDegree ≤ 3 := by
  unfold cubedRowGate
  refine (totalDegree_add _ _).trans (max_le ?_ ?_)
  · refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
    · refine (totalDegree_mul _ _).trans ?_
      rw [totalDegree_X, totalDegree_X]
      norm_num
    · rw [totalDegree_X]
      norm_num
  · refine (totalDegree_mul _ _).trans ?_
    refine Nat.add_le_add ((totalDegree_mul _ _).trans ?_) (le_of_eq (totalDegree_X _))
    rw [totalDegree_X]

end RowGate

namespace SharedLane

variable {q : ℕ} [NeZero q] [Fact q.Prime] [Algebra (ZMod q) E] {n M s : ℕ}

/-- **A shared lane's row with cubes** in the variables `τ`: matrix `l` is the column `col l`
and the cube of matrix `d` is the column `y`. -/
noncomputable def cubedPoly {τ : Type} (C : FqCCS q (2 ^ n) M s) (d : Fin s) (col : Fin s → τ)
    (y : τ) : MvPolynomial τ E :=
  rename (fun o : Option (Fin s) => o.elim y col) (C.cubedComb (K := E) d)

omit [NeZero q] in
/-- **Where the cube's column holds the cube, the row with cubes is the lane's row.** -/
theorem eval_cubedPoly {τ : Type} (C : FqCCS q (2 ^ n) M s) (d : Fin s) (col : Fin s → τ)
    (y : τ) (v : τ → E) (cube : v y = v (col d) ^ 3) :
    eval v (cubedPoly (E := E) C d col y) = eval (fun l => v (col l)) (C.termComb (K := E)) := by
  unfold cubedPoly
  rw [eval_rename]
  exact C.eval_cubedComb d _ cube

omit [NeZero q] in
theorem cubedPoly_degree {τ : Type} (C : FqCCS q (2 ^ n) M s) (d : Fin s) (col : Fin s → τ)
    (y : τ) : (cubedPoly (E := E) C d col y).totalDegree ≤ C.cubedLongest d :=
  (totalDegree_rename_le _ _).trans (C.cubedComb_degree d)

end SharedLane

end ProtogaLattice.Exec.IVC.DirectFresh
