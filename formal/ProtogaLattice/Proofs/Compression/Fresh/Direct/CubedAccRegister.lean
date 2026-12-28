import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubedRegister
import ProtogaLattice.Proofs.Compression.Fresh.Direct.TowerCubeRows

/-!
# The batch of the register with a first table, with cubes of both kinds of value

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 8. The batch
`AccRegister.batch` is extended by five members. Three hold the cubes of the members with a
seventh power, as `AccRegister.cubes`. Two hold, one for each kind's hash accumulator, a value
`D` of a quadratic extension and its cube `Y` by their coordinates: values `0` and `1` are
`D`'s and values `2` and `3` are `Y`'s, and the member's two rows are `towerCubeLo` and
`towerCubeHi`.

* `AccRegister.towerCubes`: **the extension.**
* `AccRegister.towerCubes_degree`: every row has degree at most 3.
* `AccRegister.towerCubes_cube_held`: a cube member's rows vanish where its cell holds the cube.
* `AccRegister.towerCubes_lane`, `AccRegister.towerCubes_rows`: **a tower member's two
  residuals** are the two rows on its four columns.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.AccRegister

open MvPolynomial ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.DirectFresh.SharedLane ProtogaLattice.Compression.Lib

variable {q : ℕ} [NeZero q] [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {n M : ℕ}
  (C : CircuitKind → FqCCS q (2 ^ n) M 4) (count : CircuitKind → ℕ)
  (read : CircuitKind → ℕ → Fin M → Option ℕ) (L : RowLane q)
  (index : ℕ) (clear : Prop) [Decidable clear] (ρ : E)
  (kn : Fin 2 → Option (Fin 4) → ℕ → E)

/-- Value `e` of tower member `k`, among the columns of the extended batch. -/
abbrev towerCol (k : Fin 2) (e : Fin 4) : Fin (4 + (3 + 2)) × Option (Fin 4) :=
  (Fin.natAdd 4 (Fin.natAdd 3 k), some e)

/-- The rows with cubes of the four members, in the columns of the batch extended by five
members. The member of linear claims keeps its row. -/
noncomputable def towerRows : Fin 4 → MvPolynomial (Fin (4 + (3 + 2)) × Option (Fin 4)) E :=
  ![cubedPoly (C .light) 3 (fun l => (Fin.castAdd (3 + 2) (0 : Fin 4), some l))
      (Fin.natAdd 4 (Fin.castAdd 2 (0 : Fin 3)), some 0),
    cubedPoly (C .refresh) 3 (fun l => (Fin.castAdd (3 + 2) (1 : Fin 4), some l))
      (Fin.natAdd 4 (Fin.castAdd 2 (1 : Fin 3)), some 0),
    cubedRowGate (fun e => (Fin.castAdd (3 + 2) (2 : Fin 4), some e))
      (Fin.natAdd 4 (Fin.castAdd 2 (2 : Fin 3)), some 0),
    X (Fin.castAdd (3 + 2) (3 : Fin 4), some 1)]

/-- **The batch with three cube members and two tower members.** Cube `t` holds the cube of
value `3` of member `t`. Tower member `k` has the known parts `kn k` and the rows of a cube in
a quadratic extension with `g^2 = ρ`. -/
noncomputable def towerCubes :
    Extension (batch (E := E) C count read L index clear) (3 + 2) where
  known := Fin.append (fun _ _ _ => 0) kn
  lane := Fin.append (fun _ => 0)
    fun k => towerCubeLo ρ (towerCol k 0) (towerCol k 1) (towerCol k 2)
  rows := Fin.append
    (fun t => cubeRow (Fin.natAdd 4 (Fin.castAdd 2 t), some 0)
      (Fin.castAdd (3 + 2) (Fin.castLE (by norm_num) t : Fin 4), some 3))
    fun k => towerCubeHi ρ (towerCol k 0) (towerCol k 1) (towerCol k 3)
  ccs := towerRows C
  agree j v held := by
    have cube : ∀ t : Fin 3, v (Fin.natAdd 4 (Fin.castAdd 2 t), some 0) =
        v (Fin.castAdd (3 + 2) (Fin.castLE (by norm_num) t : Fin 4), some 3) ^ 3 := fun t => by
      have row := (held (Fin.castAdd 2 t)).2
      rw [Fin.append_left, eval_cubeRow] at row
      exact sub_eq_zero.mp row
    change Fin 4 at j
    fin_cases j
    · exact cubedPoly_agrees (C .light) (0 : Fin 4) _ v (cube 0)
    · exact cubedPoly_agrees (C .refresh) (1 : Fin 4) _ v (cube 1)
    · exact cubedRowGate_agrees (2 : Fin 4) _ v (cube 2)
    · change eval v (X (Fin.castAdd (3 + 2) (3 : Fin 4), some (1 : Fin 4))) =
        eval (fun p : Fin 4 × Option (Fin 4) => v (Fin.castAdd (3 + 2) p.1, p.2))
          (X ((3 : Fin 4), some (1 : Fin 4)))
      rw [eval_X, eval_X]

omit [NeZero q] in
theorem towerRows_degree (short : ∀ kind, (C kind).cubedLongest 3 ≤ 3) (j : Fin 4) :
    (towerRows (E := E) C j).totalDegree ≤ 3 := by
  fin_cases j
  · exact (cubedPoly_degree (C .light) 3 _ _).trans (short .light)
  · exact (cubedPoly_degree (C .refresh) 3 _ _).trans (short .refresh)
  · exact cubedRowGate_degree (E := E) (fun e => (Fin.castAdd (3 + 2) (2 : Fin 4), some e))
      (Fin.natAdd 4 (Fin.castAdd 2 (2 : Fin 3)), some (0 : Fin 4))
  · change (X (Fin.castAdd (3 + 2) (3 : Fin 4), some (1 : Fin 4)) :
      MvPolynomial _ E).totalDegree ≤ 3
    rw [totalDegree_X]
    norm_num

/-- **Every row of the extended batch has degree at most 3.** -/
theorem towerCubes_degree (short : ∀ kind, (C kind).cubedLongest 3 ≤ 3) :
    (∀ j, ((batch (E := E) C count read L index clear).lane j).totalDegree ≤ 3) ∧
      (∀ j, ((towerCubes (E := E) C count read L index clear ρ kn).ccs j).totalDegree ≤ 3) ∧
      (∀ t, ((towerCubes (E := E) C count read L index clear ρ kn).lane t).totalDegree ≤ 3) ∧
      ∀ t, ((towerCubes (E := E) C count read L index clear ρ kn).rows t).totalDegree ≤ 3 := by
  refine ⟨lane_degree clear, towerRows_degree C short, fun t => ?_, fun t => ?_⟩
  · induction t using Fin.addCases with
    | left t =>
      change (Fin.append (fun _ : Fin 3 => (0 : MvPolynomial _ E)) _
        (Fin.castAdd 2 t)).totalDegree ≤ 3
      rw [Fin.append_left]
      simp
    | right k =>
      change (Fin.append (fun _ : Fin 3 => (0 : MvPolynomial _ E)) _
        (Fin.natAdd 3 k)).totalDegree ≤ 3
      rw [Fin.append_right]
      exact towerCubeLo_degree _ _ _ _
  · induction t using Fin.addCases with
    | left t =>
      change (Fin.append (fun t : Fin 3 => cubeRow (E := E) _ _) _
        (Fin.castAdd 2 t)).totalDegree ≤ 3
      rw [Fin.append_left]
      exact cubeRow_degree _ _
    | right k =>
      change (Fin.append (fun t : Fin 3 => cubeRow (E := E) _ _) _
        (Fin.natAdd 3 k)).totalDegree ≤ 3
      rw [Fin.append_right]
      exact towerCubeHi_degree _ _ _ _

variable (d w : ℕ) (W : ℕ → E) (A : Fin 8 → Fin 4 → ℕ → ℕ → E)
  (Y : Fin (3 + 2) → Fin 4 → ℕ → ℕ → E)

/-- **A cube member's rows vanish at a row where its cell holds the cube** of value `3` of its
member. -/
theorem towerCubes_cube_held (t : Fin 3) (i : ℕ)
    (cube : (cubeSum w fun z => W z * Y (Fin.castAdd 2 t) 0 i z) =
      (batch (E := E) C count read L index clear).columns w W A
        ((Fin.castLE (by norm_num) t : Fin 4), some 3) i ^ 3) :
    ((towerCubes (E := E) C count read L index clear ρ kn).extended d).residual
          (((towerCubes (E := E) C count read L index clear ρ kn).extended d).lane
            (Fin.natAdd 4 (Fin.castAdd 2 t)))
          (((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
            ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y)) i = 0 ∧
      ((towerCubes (E := E) C count read L index clear ρ kn).extended d).residual
          (((towerCubes (E := E) C count read L index clear ρ kn).extended d).ccs
            (Fin.natAdd 4 (Fin.castAdd 2 t)))
          (((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
            ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y)) i = 0 := by
  refine ⟨?_, ?_⟩
  · refine (congrArg (eval fun s : Fin (4 + (3 + 2)) × Option (Fin 4) =>
      ((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
        ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y) s i)
      ((towerCubes (E := E) C count read L index clear ρ kn).lane_new d
        (Fin.castAdd 2 t))).trans ?_
    change eval _ (Fin.append (fun _ : Fin 3 => (0 : MvPolynomial _ E)) _ (Fin.castAdd 2 t)) = 0
    rw [Fin.append_left]
    exact map_zero _
  · refine (congrArg (eval fun s : Fin (4 + (3 + 2)) × Option (Fin 4) =>
      ((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
        ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y) s i)
      ((towerCubes (E := E) C count read L index clear ρ kn).ccs_new d (Fin.castAdd 2 t))).trans ?_
    change eval _ (Fin.append (fun t : Fin 3 => cubeRow (E := E) _ _) _ (Fin.castAdd 2 t)) = 0
    rw [Fin.append_left]
    refine (eval_cubeRow _ _ _).trans (sub_eq_zero.mpr ?_)
    have new := (towerCubes (E := E) C count read L index clear ρ kn).columns_new d w W A Y
      (Fin.castAdd 2 t) (some 0) i
    have old := (towerCubes (E := E) C count read L index clear ρ kn).columns_old d w W A Y
      ((Fin.castLE (by norm_num) t : Fin 4), some 3) i
    refine new.trans (Eq.trans ?_ (congrArg (· ^ 3) old.symm))
    change Fin.append (fun _ _ _ => (0 : E)) kn (Fin.castAdd 2 t) (some 0) i + _ = _
    rw [Fin.append_left, zero_add]
    exact cube

/-- Value `e` of tower member `k` at row `i`: its known part and the table against its
weights. -/
theorem towerCubes_column (k : Fin 2) (e : Fin 4) (i : ℕ) :
    ((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
        ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y) (towerCol k e) i =
      kn k (some e) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) e i z := by
  refine ((towerCubes (E := E) C count read L index clear ρ kn).columns_new d w W A Y
    (Fin.natAdd 3 k) (some e) i).trans ?_
  change Fin.append (fun _ _ _ => (0 : E)) kn (Fin.natAdd 3 k) (some e) i + _ = _
  rw [Fin.append_right]

/-- **A tower member's first residual** is the row of the first coordinate on its columns. -/
theorem towerCubes_lane (k : Fin 2) (i : ℕ) :
    ((towerCubes (E := E) C count read L index clear ρ kn).extended d).residual
        (((towerCubes (E := E) C count read L index clear ρ kn).extended d).lane
          (Fin.natAdd 4 (Fin.natAdd 3 k)))
        (((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
          ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y)) i =
      (kn k (some 2) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) 2 i z) -
        ((kn k (some 0) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) 0 i z) ^ 3 +
          3 * ρ * ((kn k (some 0) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) 0 i z) *
            (kn k (some 1) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) 1 i z) ^ 2)) := by
  refine (congrArg (eval fun s : Fin (4 + (3 + 2)) × Option (Fin 4) =>
    ((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
      ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y) s i)
    ((towerCubes (E := E) C count read L index clear ρ kn).lane_new d (Fin.natAdd 3 k))).trans ?_
  change eval _ (Fin.append (fun _ : Fin 3 => (0 : MvPolynomial _ E)) _ (Fin.natAdd 3 k)) = _
  rw [Fin.append_right]
  have column := fun e => towerCubes_column C count read L index clear ρ kn d w W A Y k e i
  exact (eval_towerCubeLo _ _ _ _ _).trans (by rw [column 0, column 1, column 2])

/-- **A tower member's second residual** is the row of the second coordinate on its columns. -/
theorem towerCubes_rows (k : Fin 2) (i : ℕ) :
    ((towerCubes (E := E) C count read L index clear ρ kn).extended d).residual
        (((towerCubes (E := E) C count read L index clear ρ kn).extended d).ccs
          (Fin.natAdd 4 (Fin.natAdd 3 k)))
        (((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
          ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y)) i =
      (kn k (some 3) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) 3 i z) -
        (3 * ((kn k (some 0) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) 0 i z) ^ 2 *
            (kn k (some 1) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) 1 i z)) +
          ρ * (kn k (some 1) i + cubeSum w fun z => W z * Y (Fin.natAdd 3 k) 1 i z) ^ 3) := by
  refine (congrArg (eval fun s : Fin (4 + (3 + 2)) × Option (Fin 4) =>
    ((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
      ((towerCubes (E := E) C count read L index clear ρ kn).weights A Y) s i)
    ((towerCubes (E := E) C count read L index clear ρ kn).ccs_new d (Fin.natAdd 3 k))).trans ?_
  change eval _ (Fin.append (fun t : Fin 3 => cubeRow (E := E) _ _) _ (Fin.natAdd 3 k)) = _
  rw [Fin.append_right]
  have column := fun e => towerCubes_column C count read L index clear ρ kn d w W A Y k e i
  exact (eval_towerCubeHi _ _ _ _ _).trans (by rw [column 0, column 1, column 3])

/-- **A tower member whose two residuals vanish at a row holds its cube there**, read on the
weights of the tower members alone. -/
theorem towerCubes_held (Yc : Fin 3 → Fin 4 → ℕ → ℕ → E) (Yt : Fin 2 → Fin 4 → ℕ → ℕ → E)
    (k : Fin 2) (i : ℕ)
    (lane : ((towerCubes (E := E) C count read L index clear ρ kn).extended d).residual
      (((towerCubes (E := E) C count read L index clear ρ kn).extended d).lane
        (Fin.natAdd 4 (Fin.natAdd 3 k)))
      (((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
        ((towerCubes (E := E) C count read L index clear ρ kn).weights A (Fin.append Yc Yt))) i = 0)
    (rows : ((towerCubes (E := E) C count read L index clear ρ kn).extended d).residual
      (((towerCubes (E := E) C count read L index clear ρ kn).extended d).ccs
        (Fin.natAdd 4 (Fin.natAdd 3 k)))
      (((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
        ((towerCubes (E := E) C count read L index clear ρ kn).weights A (Fin.append Yc Yt))) i =
      0) :
    (kn k (some 2) i + cubeSum w fun z => W z * Yt k 2 i z) -
        ((kn k (some 0) i + cubeSum w fun z => W z * Yt k 0 i z) ^ 3 +
          3 * ρ * ((kn k (some 0) i + cubeSum w fun z => W z * Yt k 0 i z) *
            (kn k (some 1) i + cubeSum w fun z => W z * Yt k 1 i z) ^ 2)) = 0 ∧
      (kn k (some 3) i + cubeSum w fun z => W z * Yt k 3 i z) -
        (3 * ((kn k (some 0) i + cubeSum w fun z => W z * Yt k 0 i z) ^ 2 *
            (kn k (some 1) i + cubeSum w fun z => W z * Yt k 1 i z)) +
          ρ * (kn k (some 1) i + cubeSum w fun z => W z * Yt k 1 i z) ^ 3) = 0 := by
  have first := (towerCubes_lane C count read L index clear ρ kn d w W A (Fin.append Yc Yt)
    k i).symm.trans lane
  have second := (towerCubes_rows C count read L index clear ρ kn d w W A (Fin.append Yc Yt)
    k i).symm.trans rows
  simp only [Fin.append_right] at first second
  exact ⟨first, second⟩

/-- **The new members' residuals vanish at a row** where each cube cell holds the cube of
value `3` of its member and each tower member's columns hold its cube. -/
theorem towerCubes_new_held (Yc : Fin 3 → Fin 4 → ℕ → ℕ → E) (Yt : Fin 2 → Fin 4 → ℕ → ℕ → E)
    (i : ℕ)
    (cubes : ∀ t : Fin 3, (cubeSum w fun z => W z * Yc t 0 i z) =
      (batch (E := E) C count read L index clear).columns w W A
        ((Fin.castLE (by norm_num) t : Fin 4), some 3) i ^ 3)
    (towers : ∀ k : Fin 2,
      (kn k (some 2) i + cubeSum w fun z => W z * Yt k 2 i z) -
          ((kn k (some 0) i + cubeSum w fun z => W z * Yt k 0 i z) ^ 3 +
            3 * ρ * ((kn k (some 0) i + cubeSum w fun z => W z * Yt k 0 i z) *
              (kn k (some 1) i + cubeSum w fun z => W z * Yt k 1 i z) ^ 2)) = 0 ∧
        (kn k (some 3) i + cubeSum w fun z => W z * Yt k 3 i z) -
          (3 * ((kn k (some 0) i + cubeSum w fun z => W z * Yt k 0 i z) ^ 2 *
              (kn k (some 1) i + cubeSum w fun z => W z * Yt k 1 i z)) +
            ρ * (kn k (some 1) i + cubeSum w fun z => W z * Yt k 1 i z) ^ 3) = 0)
    (t : Fin (3 + 2)) :
    ((towerCubes (E := E) C count read L index clear ρ kn).extended d).residual
          (((towerCubes (E := E) C count read L index clear ρ kn).extended d).lane
            (Fin.natAdd 4 t))
          (((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
            ((towerCubes (E := E) C count read L index clear ρ kn).weights A
              (Fin.append Yc Yt))) i = 0 ∧
      ((towerCubes (E := E) C count read L index clear ρ kn).extended d).residual
          (((towerCubes (E := E) C count read L index clear ρ kn).extended d).ccs
            (Fin.natAdd 4 t))
          (((towerCubes (E := E) C count read L index clear ρ kn).extended d).columns w W
            ((towerCubes (E := E) C count read L index clear ρ kn).weights A
              (Fin.append Yc Yt))) i = 0 := by
  induction t using Fin.addCases with
  | left t =>
    refine towerCubes_cube_held C count read L index clear ρ kn d w W A (Fin.append Yc Yt) t i ?_
    rw [Fin.append_left]
    exact cubes t
  | right k =>
    refine ⟨(towerCubes_lane C count read L index clear ρ kn d w W A (Fin.append Yc Yt)
      k i).trans ?_, (towerCubes_rows C count read L index clear ρ kn d w W A (Fin.append Yc Yt)
      k i).trans ?_⟩
    · rw [Fin.append_right]
      exact (towers k).1
    · rw [Fin.append_right]
      exact (towers k).2

end ProtogaLattice.Exec.IVC.DirectFresh.AccRegister
