import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisterBatch

/-!
# The batch of a register with a first table: a member of linear claims

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12. The batch of
`Register.batch` with one member more, over eight lanes of four named values:

* members `0` and `1` are the shared lanes of the two kinds' CCSs, and member `2` is a list of
  rows with the clear check, as in `Register.batch`;
* member `3` has two columns that are linear forms of the packed table on each row, with the
  weights `Z`. Its two polynomials are those columns, so the batch is cleared only when both
  forms vanish on every row. A linear claim on the table with a target that the verifier
  computes goes here;
* lanes `4` to `7` belong to no member. A setup names values of the table on them.

* `AccRegister.batch`, `AccRegister.weights`: **the batch and its weights.**
* `AccRegister.hosts`, `rows_ccs`, `rows_known`, `rows_weights`: members `0`, `1` and `2`.
* `AccRegister.clear_of_cleared`, `lane_cleared`: the clear check.
* `AccRegister.linear_lane`, `linear_ccs`: **member `3`'s residuals are the two forms.**
* `AccRegister.degree`: the batch has degree 8.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.AccRegister

open MvPolynomial ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.DirectFresh.SharedLane ProtogaLattice.Compression.Lib

variable {q : ℕ} [NeZero q] {E : Type} [Field E] [Algebra (ZMod q) E] {n M : ℕ}
  (C : CircuitKind → FqCCS q (2 ^ n) M 4) (count : CircuitKind → ℕ)
  (read : CircuitKind → ℕ → Fin M → Option ℕ) (L : RowLane q) (Z : Fin 4 → ℕ → ℕ → E)

/-- The member of a kind's shared lane. -/
def member : CircuitKind → Fin 4
  | .light => 0
  | .refresh => 1

variable [Fact q.Prime]

/-- **The batch of a register with a first table** on `n + index` row variables: the two
kinds' shared lanes, the rows `L` with the clear check `clear`, and the member of linear
claims. -/
noncomputable def batch (index : ℕ) (clear : Prop) [Decidable clear] : DirectBatch E 8 4 where
  n := n + index
  d := 8
  members := 4
  run := Fin.castLE (by norm_num)
  known p i := p.2.elim 0 fun e =>
    ![SharedLane.known (C .light) (count .light) (read .light) e i,
      SharedLane.known (C .refresh) (count .refresh) (read .refresh) e i, L.known e i, 0] p.1
  lane := ![0, 0, if clear then 0 else 1, X ((3 : Fin 4), some (0 : Fin 4))]
  ccs := ![poly (C .light) 0, poly (C .refresh) 1, rowGateAt 2 id,
    X ((3 : Fin 4), some (1 : Fin 4))]

/-- **The weights of the lanes** on the packed table. Lanes `4` to `7` have none. -/
noncomputable def weights : Fin 8 → Fin 4 → ℕ → ℕ → E :=
  ![SharedLane.weights (C .light) (count .light) (read .light),
    SharedLane.weights (C .refresh) (count .refresh) (read .refresh), L.weights, Z, 0, 0, 0, 0]

variable (index : ℕ) (clear : Prop) [Decidable clear]

/-- **Members `0` and `1` are the kinds' shared lanes.** -/
theorem hosts (kind : CircuitKind) :
    Hosts (batch (E := E) C count read L index clear) (weights C count read L Z) (member kind)
      (C kind) (count kind) (read kind) := by
  cases kind
  · exact ⟨fun _ _ => rfl, fun _ _ _ => rfl, rfl, rfl⟩
  · exact ⟨fun _ _ => rfl, fun _ _ _ => rfl, rfl, rfl⟩

theorem rows_ccs :
    (batch (E := E) C count read L index clear).ccs (2 : Fin 4) = rowGateAt (2 : Fin 4) id :=
  rfl

theorem rows_known (e : Fin 4) (i : ℕ) :
    (batch (E := E) C count read L index clear).known ((2 : Fin 4), some (id e)) i =
      L.known e i :=
  rfl

theorem rows_weights (e : Fin 4) (i x : ℕ) :
    weights (E := E) C count read L Z
      ((batch (E := E) C count read L index clear).run (2 : Fin 4)) (id e) i x =
        L.weights e i x :=
  rfl

/-- **A cleared batch has the clear check.** -/
theorem clear_of_cleared (T : Fin 4 × Option (Fin 4) → ℕ → E)
    (cleared : ∀ i < 2 ^ (batch (E := E) C count read L index clear).n,
      (batch (E := E) C count read L index clear).residual
        ((batch (E := E) C count read L index clear).lane (2 : Fin 4)) T i = 0) : clear := by
  by_contra fails
  have row := cleared 0 (by positivity)
  have lane : (batch (E := E) C count read L index clear).lane (2 : Fin 4) = 1 := by
    change (if clear then (0 : MvPolynomial _ E) else 1) = 1
    rw [ite_eq_right fails]
  rw [lane] at row
  exact one_ne_zero ((map_one _).symm.trans row)

/-- **With the clear check, the range polynomials of members `0`, `1` and `2` vanish.** -/
theorem lane_cleared (holds : clear) (T : Fin 4 × Option (Fin 4) → ℕ → E) (j : Fin 4)
    (other : j ≠ 3) (i : ℕ) :
    (batch (E := E) C count read L index clear).residual
      ((batch (E := E) C count read L index clear).lane j) T i = 0 := by
  have lane : (batch (E := E) C count read L index clear).lane j = 0 := by
    fin_cases j
    · rfl
    · rfl
    · change (if clear then (0 : MvPolynomial _ E) else 1) = 0
      rw [ite_eq_left holds]
    · exact absurd rfl other
  rw [lane]
  exact map_zero _

/-- **Member `3`'s first residual is the first form of the table.** -/
theorem linear_lane (w : ℕ) (W : ℕ → E) (i : ℕ) :
    (batch (E := E) C count read L index clear).residual
        ((batch (E := E) C count read L index clear).lane (3 : Fin 4))
        ((batch (E := E) C count read L index clear).columns w W (weights C count read L Z)) i =
      cubeSum w fun x => W x * Z 0 i x := by
  exact (eval_X (R := E) _).trans (zero_add _)

/-- **Member `3`'s second residual is the second form of the table.** -/
theorem linear_ccs (w : ℕ) (W : ℕ → E) (i : ℕ) :
    (batch (E := E) C count read L index clear).residual
        ((batch (E := E) C count read L index clear).ccs (3 : Fin 4))
        ((batch (E := E) C count read L index clear).columns w W (weights C count read L Z)) i =
      cubeSum w fun x => W x * Z 1 i x := by
  exact (eval_X (R := E) _).trans (zero_add _)

/-- **Each member has degree at most 7** when no term of either CCS has more than 7
matrices. -/
theorem members (long : ∀ kind, (C kind).longest ≤ 7)
    (j : Fin (batch (E := E) C count read L index clear).members) :
    ((batch (E := E) C count read L index clear).lane j).totalDegree ≤ 7 ∧
      ((batch (E := E) C count read L index clear).ccs j).totalDegree ≤ 7 := by
  change Fin 4 at j
  fin_cases j
  · exact ⟨by change (0 : MvPolynomial _ E).totalDegree ≤ 7; simp,
      (poly_degree (C .light) _).trans (long .light)⟩
  · exact ⟨by change (0 : MvPolynomial _ E).totalDegree ≤ 7; simp,
      (poly_degree (C .refresh) _).trans (long .refresh)⟩
  · refine ⟨?_, rowGateAt_totalDegree _ _⟩
    change (if clear then (0 : MvPolynomial _ E) else 1).totalDegree ≤ 7
    split_ifs <;> simp
  · constructor
    · change (X ((3 : Fin 4), some (0 : Fin 4)) : MvPolynomial _ E).totalDegree ≤ 7
      rw [totalDegree_X]
      norm_num
    · change (X ((3 : Fin 4), some (1 : Fin 4)) : MvPolynomial _ E).totalDegree ≤ 7
      rw [totalDegree_X]
      norm_num

/-- **The batch has degree 8**: the equality factor adds one to the members' degree. -/
theorem degree [Fintype E] [DecidableEq E] (long : ∀ kind, (C kind).longest ≤ 7) :
    (batch (E := E) C count read L index clear).Degree :=
  degree_of_members _ (d := 7) rfl (members C count read L index clear long)

end ProtogaLattice.Exec.IVC.DirectFresh.AccRegister
