import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedLane
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.RowLane
import ProtogaLattice.Spec.Folding.TwoSlot.Schedule

/-!
# The batch of a register: two shared lanes, a lane of rows and a clear check

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11. One direct
batch (`DirectFresh.DirectBatch`) of three members over one packed table:

* member `0` and member `1` are the shared lanes (`SharedLane`) of two CCSs with four matrices,
  one for each circuit kind;
* member `2` is a list of rows `a · b + s⁷ = c` (`RowLane`);
* member `2` also carries a proposition `clear` that the verifier decides from what it reads:
  its range polynomial is the constant `0` when `clear` holds and `1` otherwise, so the batch
  cannot be cleared when `clear` fails. A check that belongs to no lane goes here.

* `Register.batch`, `Register.weights`: **the batch and its weights.**
* `Register.hosts`: members `0` and `1` are the shared lanes.
* `Register.rows_ccs`, `rows_known`, `rows_weights`: member `2` is the lane of rows.
* `Register.clear_of_cleared`, `lane_cleared`: **the range polynomials vanish exactly when
  `clear` holds.**
* `Register.degree`: **the batch has degree 8** for CCSs whose terms have at most 7 matrices.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.Register

open MvPolynomial ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

variable {q : ℕ} [NeZero q] {E : Type} [Field E] [Algebra (ZMod q) E] {n M : ℕ}
  (C : CircuitKind → FqCCS q (2 ^ n) M 4) (count : CircuitKind → ℕ)
  (read : CircuitKind → ℕ → Fin M → Option ℕ) (L : RowLane q)

/-- The member of a kind's shared lane. -/
def member : CircuitKind → Fin 3
  | .light => 0
  | .refresh => 1

variable [Fact q.Prime]

/-- **The batch of the register** on `n + index` row variables: the two kinds' shared lanes of
`count kind` slots, the rows `L`, and the clear check `clear`. -/
noncomputable def batch (index : ℕ) (clear : Prop) [Decidable clear] : DirectBatch E 3 4 where
  n := n + index
  d := 8
  members := 3
  run := id
  known p i := p.2.elim 0 fun e =>
    ![SharedLane.known (C .light) (count .light) (read .light) e i,
      SharedLane.known (C .refresh) (count .refresh) (read .refresh) e i, L.known e i] p.1
  lane := ![0, 0, if clear then 0 else 1]
  ccs := ![poly (C .light) 0, poly (C .refresh) 1, rowGateAt 2 id]

/-- **The weights of the register's lanes** on the packed table. -/
noncomputable def weights : Fin 3 → Fin 4 → ℕ → ℕ → E :=
  ![SharedLane.weights (C .light) (count .light) (read .light),
    SharedLane.weights (C .refresh) (count .refresh) (read .refresh), L.weights]

variable (index : ℕ) (clear : Prop) [Decidable clear]

/-- **Members `0` and `1` are the kinds' shared lanes.** -/
theorem hosts (kind : CircuitKind) :
    Hosts (batch (E := E) C count read L index clear) (weights C count read L) (member kind)
      (C kind) (count kind) (read kind) := by
  cases kind
  · exact ⟨fun _ _ => rfl, fun _ _ _ => rfl, rfl, rfl⟩
  · exact ⟨fun _ _ => rfl, fun _ _ _ => rfl, rfl, rfl⟩

theorem rows_ccs : (batch (E := E) C count read L index clear).ccs (2 : Fin 3) = rowGateAt (2 : Fin 3) id :=
  rfl

theorem rows_known (e : Fin 4) (i : ℕ) :
    (batch (E := E) C count read L index clear).known ((2 : Fin 3), some (id e)) i = L.known e i :=
  rfl

theorem rows_weights (e : Fin 4) (i x : ℕ) :
    weights (E := E) C count read L ((batch (E := E) C count read L index clear).run (2 : Fin 3)) (id e) i
      x = L.weights e i x :=
  rfl

/-- **A cleared batch has the clear check.** -/
theorem clear_of_cleared (T : Fin 3 × Option (Fin 4) → ℕ → E)
    (cleared : ∀ i < 2 ^ (batch (E := E) C count read L index clear).n,
      (batch (E := E) C count read L index clear).residual
        ((batch (E := E) C count read L index clear).lane (2 : Fin 3)) T i = 0) : clear := by
  by_contra fails
  have row := cleared 0 (by positivity)
  have lane : (batch (E := E) C count read L index clear).lane (2 : Fin 3) = 1 := by
    change (if clear then (0 : MvPolynomial _ E) else 1) = 1
    rw [ite_eq_right fails]
  rw [lane] at row
  exact one_ne_zero ((map_one _).symm.trans row)

/-- **With the clear check, every range polynomial vanishes on every row.** -/
theorem lane_cleared (holds : clear) (T : Fin 3 × Option (Fin 4) → ℕ → E) (j : Fin 3) (i : ℕ) :
    (batch (E := E) C count read L index clear).residual
      ((batch (E := E) C count read L index clear).lane j) T i = 0 := by
  have lane : (batch (E := E) C count read L index clear).lane j = 0 := by
    fin_cases j
    · rfl
    · rfl
    · change (if clear then (0 : MvPolynomial _ E) else 1) = 0
      rw [ite_eq_left holds]
  rw [lane]
  exact map_zero _

/-- **Each member has degree at most 7** when no term of either CCS has more than 7 matrices:
the rows have degree 7, a shared lane has the degree of its longest term, and a range
polynomial is constant. -/
theorem members (long : ∀ kind, (C kind).longest ≤ 7)
    (j : Fin (batch (E := E) C count read L index clear).members) :
    ((batch (E := E) C count read L index clear).lane j).totalDegree ≤ 7 ∧
      ((batch (E := E) C count read L index clear).ccs j).totalDegree ≤ 7 := by
  change Fin 3 at j
  fin_cases j
  · exact ⟨by change (0 : MvPolynomial _ E).totalDegree ≤ 7; simp,
      (poly_degree (C .light) _).trans (long .light)⟩
  · exact ⟨by change (0 : MvPolynomial _ E).totalDegree ≤ 7; simp,
      (poly_degree (C .refresh) _).trans (long .refresh)⟩
  · refine ⟨?_, rowGateAt_totalDegree _ _⟩
    change (if clear then (0 : MvPolynomial _ E) else 1).totalDegree ≤ 7
    split_ifs <;> simp

/-- **The batch has degree 8**: the equality factor adds one to the members' degree. -/
theorem degree [Fintype E] [DecidableEq E] (long : ∀ kind, (C kind).longest ≤ 7) :
    (batch (E := E) C count read L index clear).Degree :=
  degree_of_members _ (d := 7) rfl (members C count read L index clear long)

end ProtogaLattice.Exec.IVC.DirectFresh.Register
