import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedClaim
import ProtogaLattice.Proofs.Compression.Fresh.Direct.TieRowsLeaves

/-!
# Functions of the named values that are affine in some of them

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.
`DirectFresh.solvedGame` asks that the last check's function is affine in the values that the
message leaves out (`AffineOn`). Here are the ways to show it, for functions with values in a
module over the field, and the batch's terminal value for a batch with tie members.

* `AffineIn`, `AffineIn.affineOn`: **affine in the values of `free`**, with values in a
  module.
* `AffineIn.of_blind`, `AffineIn.of_linear`: a function that reads no value of `free`, and one
  that is its value at zero plus a combination of the values of `free`.
* `AffineIn.add`, `AffineIn.sum`, `AffineIn.map`, `AffineIn.const_mul`: sums and linear
  images.
* `terminal_blind`, `Extension.ties_eval_leaves`, `Extension.ties_terminal_leaves`: **the
  terminal value of a batch with tie members reads no value of a member without rows.**
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset MvPolynomial ProtogaLattice.Compression.Lib

variable {E : Type} [Field E] {k eqs : ℕ} {M : Type} [AddCommGroup M] [Module E M]
  {free : Fin k → Fin eqs → Bool}

/-- **`H` is affine in the values of `free`**: its value at zero there, plus each value of
`free` times what `H` gains when that place goes from zero to one. -/
def AffineIn (H : (Fin k → Fin eqs → E) → M) (free : Fin k → Fin eqs → Bool) : Prop :=
  ∀ v, H v = H (hold free v) + ∑ p : Fin k × Fin eqs,
    if free p.1 p.2 then v p.1 p.2 • (H (raised free v p) - H (hold free v)) else 0

theorem AffineIn.affineOn {F : (Fin k → Fin eqs → E) → E} (affine : AffineIn F free) :
    AffineOn F free := by
  intro v
  rw [affine v]
  congr 1
  refine Finset.sum_congr rfl fun p _ => ?_
  split_ifs
  · rw [slope, smul_eq_mul, mul_comm]
  · rfl

theorem hold_out (v : Fin k → Fin eqs → E) {c : Fin k} {e : Fin eqs} (out : free c e = false) :
    hold free v c e = v c e := by
  simp only [hold, out, Bool.false_eq_true, ite_false]

theorem hold_in (v : Fin k → Fin eqs → E) {c : Fin k} {e : Fin eqs} (inside : free c e = true) :
    hold free v c e = 0 := by
  simp only [hold, inside, ite_true]

theorem raised_out (v : Fin k → Fin eqs → E) {p : Fin k × Fin eqs}
    (inside : free p.1 p.2 = true) {c : Fin k} {e : Fin eqs} (out : free c e = false) :
    raised free v p c e = v c e := by
  have other : (c, e) ≠ p := by
    rintro rfl
    rw [inside] at out
    exact Bool.noConfusion out
  simp only [raised, other, ite_false, hold_out v out]

theorem raised_in (v : Fin k → Fin eqs → E) (p : Fin k × Fin eqs) {c : Fin k} {e : Fin eqs}
    (inside : free c e = true) : raised free v p c e = if (c, e) = p then 1 else 0 := by
  simp only [raised, hold_in v inside]

theorem hold_raised (v : Fin k → Fin eqs → E) {p : Fin k × Fin eqs}
    (inside : free p.1 p.2 = true) : hold free (raised free v p) = hold free v := by
  funext c e
  cases out : free c e
  · rw [hold_out _ out, hold_out _ out, raised_out v inside out]
  · rw [hold_in _ out, hold_in _ out]

/-- **A function that reads no value of `free` is affine in them.** -/
theorem AffineIn.of_blind {H : (Fin k → Fin eqs → E) → M}
    (blind : ∀ v u, (∀ c e, free c e = false → v c e = u c e) → H v = H u) :
    AffineIn H free := by
  intro v
  rw [Finset.sum_eq_zero, add_zero]
  · exact blind _ _ fun c e out => (hold_out v out).symm
  · intro p _
    split_ifs with inside
    · rw [blind (raised free v p) (hold free v) fun c e out => by
        rw [raised_out v inside out, hold_out v out], sub_self, smul_zero]
    · rfl

/-- **A function that is its value at zero plus a combination of the values of `free`**, with
coefficients `d` of the other values, is affine in them. -/
theorem AffineIn.of_linear {H : (Fin k → Fin eqs → E) → M}
    (d : (Fin k → Fin eqs → E) → Fin k × Fin eqs → M)
    (linear : ∀ v, H v = H (hold free v) + ∑ p : Fin k × Fin eqs,
      if free p.1 p.2 then v p.1 p.2 • d (hold free v) p else 0) : AffineIn H free := by
  intro v
  rw [linear v]
  congr 1
  refine Finset.sum_congr rfl fun p _ => ?_
  split_ifs with inside
  · congr 1
    rw [linear (raised free v p), hold_raised v inside, add_sub_cancel_left,
      Finset.sum_eq_single p]
    · rw [ite_eq_left inside, raised_in v p inside, ite_eq_left rfl, one_smul]
    · intro q _ other
      split_ifs with there
      · rw [raised_in v p there, ite_eq_right other, zero_smul]
      · rfl
    · exact fun out => absurd (Finset.mem_univ p) out
  · rfl

theorem AffineIn.add {H H' : (Fin k → Fin eqs → E) → M} (first : AffineIn H free)
    (second : AffineIn H' free) : AffineIn (fun v => H v + H' v) free := by
  intro v
  have split : ∀ p : Fin k × Fin eqs,
      (if free p.1 p.2 then v p.1 p.2 •
        (H (raised free v p) + H' (raised free v p) - (H (hold free v) + H' (hold free v)))
        else 0) =
      (if free p.1 p.2 then v p.1 p.2 • (H (raised free v p) - H (hold free v)) else 0) +
        if free p.1 p.2 then v p.1 p.2 • (H' (raised free v p) - H' (hold free v)) else 0 := by
    intro p
    split_ifs
    · rw [← smul_add]
      congr 1
      abel
    · rw [add_zero]
  dsimp only
  rw [Finset.sum_congr rfl fun p _ => split p, Finset.sum_add_distrib]
  refine (congrArg₂ (· + ·) (first v) (second v)).trans ?_
  abel

theorem AffineIn.sum {ι : Type} (s : Finset ι) (H : ι → (Fin k → Fin eqs → E) → M)
    (each : ∀ i ∈ s, AffineIn (H i) free) : AffineIn (fun v => ∑ i ∈ s, H i v) free := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    exact AffineIn.of_blind fun _ _ _ => rfl
  | insert i s out ih =>
    simp only [Finset.sum_insert out]
    exact (each i (Finset.mem_insert_self i s)).add
      (ih fun j inside => each j (Finset.mem_insert_of_mem inside))

theorem AffineIn.map {M' : Type} [AddCommGroup M'] [Module E M']
    {H : (Fin k → Fin eqs → E) → M} (affine : AffineIn H free) (L : M →ₗ[E] M') :
    AffineIn (fun v => L (H v)) free := by
  intro v
  refine (congrArg L (affine v)).trans ?_
  rw [map_add, map_sum]
  congr 1
  refine Finset.sum_congr rfl fun p _ => ?_
  split_ifs
  · rw [map_smul, map_sub]
  · rw [map_zero]

theorem AffineIn.const_mul {F : (Fin k → Fin eqs → E) → E} (affine : AffineIn F free) (a : E) :
    AffineIn (fun v => a * F v) free :=
  affine.map (LinearMap.lsmul E E a)

/-- **The terminal value is the same of two families of named values at which each member's
rows have the same value.** -/
theorem terminal_blind (B : DirectBatch E k eqs) (o : BatchedFreshOut E B.n)
    (v u : Fin k → Fin eqs → E)
    (same : ∀ j,
      eval (fun p : Fin B.members × Option (Fin eqs) =>
          mle o.2.2.2.1 (B.known p) + p.2.elim 0 (v (B.run p.1))) (B.lane j) =
        eval (fun p : Fin B.members × Option (Fin eqs) =>
          mle o.2.2.2.1 (B.known p) + p.2.elim 0 (u (B.run p.1))) (B.lane j) ∧
      eval (fun p : Fin B.members × Option (Fin eqs) =>
          mle o.2.2.2.1 (B.known p) + p.2.elim 0 (v (B.run p.1))) (B.ccs j) =
        eval (fun p : Fin B.members × Option (Fin eqs) =>
          mle o.2.2.2.1 (B.known p) + p.2.elim 0 (u (B.run p.1))) (B.ccs j)) :
    terminal B o v = terminal B o u := by
  unfold terminal DirectBatch.combination
  simp only [map_mul, map_sum, map_add, eval_X, eval_C, eval_rename]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  congr 2
  · exact (same j).1
  · exact congrArg _ (same j).2

namespace Extension

variable (B : DirectBatch E k 4) (ρ : E) (leaves : ℕ) (root : ℕ → E) (d : ℕ)

/-- **The rows of the extended batch read no variable of a member without rows.** -/
theorem ties_eval_leaves (z z' : Fin (B.members + (2 + leaves)) × Option (Fin 4) → E)
    (old : ∀ p, z ((ties B ρ leaves root).old p) = z' ((ties B ρ leaves root).old p))
    (tie : ∀ (t : Fin 2) (e : Fin 4),
      z (Fin.natAdd B.members (Fin.castAdd leaves t), some e) =
        z' (Fin.natAdd B.members (Fin.castAdd leaves t), some e))
    (j : Fin ((ties B ρ leaves root).extended d).members) :
    eval z (((ties B ρ leaves root).extended d).lane j) =
        eval z' (((ties B ρ leaves root).extended d).lane j) ∧
      eval z (((ties B ρ leaves root).extended d).ccs j) =
        eval z' (((ties B ρ leaves root).extended d).ccs j) := by
  have olds : (fun p => z ((ties B ρ leaves root).old p)) =
      fun p => z' ((ties B ρ leaves root).old p) := funext old
  induction j using Fin.addCases with
  | left j =>
    refine ⟨?_, ?_⟩
    · exact ((congrArg (eval z) ((ties B ρ leaves root).lane_old d j)).trans
        ((eval_rename _ _ _).trans (congrArg (fun u => eval u (B.lane j)) olds))).trans
        ((congrArg (eval z') ((ties B ρ leaves root).lane_old d j)).trans
          (eval_rename _ _ _)).symm
    · exact ((congrArg (eval z) ((ties B ρ leaves root).ccs_old d j)).trans
        ((eval_rename _ _ _).trans (congrArg (fun u => eval u (B.ccs j)) olds))).trans
        ((congrArg (eval z') ((ties B ρ leaves root).ccs_old d j)).trans
          (eval_rename _ _ _)).symm
  | right t =>
    have reduce : ∀ {p p' : MvPolynomial (Fin (B.members + (2 + leaves)) × Option (Fin 4)) E},
        (ties B ρ leaves root).lane t = p → (ties B ρ leaves root).rows t = p' →
        eval z p = eval z' p → eval z p' = eval z' p' →
        eval z (((ties B ρ leaves root).extended d).lane (Fin.natAdd B.members t)) =
            eval z' (((ties B ρ leaves root).extended d).lane (Fin.natAdd B.members t)) ∧
          eval z (((ties B ρ leaves root).extended d).ccs (Fin.natAdd B.members t)) =
            eval z' (((ties B ρ leaves root).extended d).ccs (Fin.natAdd B.members t)) := by
      rintro p p' rfl rfl lane rows
      exact ⟨(congrArg (eval z) ((ties B ρ leaves root).lane_new d t)).trans
          (lane.trans (congrArg (eval z') ((ties B ρ leaves root).lane_new d t)).symm),
        (congrArg (eval z) ((ties B ρ leaves root).ccs_new d t)).trans
          (rows.trans (congrArg (eval z') ((ties B ρ leaves root).ccs_new d t)).symm)⟩
    induction t using Fin.addCases with
    | left t =>
      fin_cases t
      · refine reduce (ties_lane_product B ρ leaves root) (ties_rows_product B ρ leaves root)
          ?_ ?_
        · rw [eval_towerTieLo, eval_towerTieLo]
          simp only [tie]
        · rw [eval_towerTieHi, eval_towerTieHi]
          simp only [tie]
      · refine reduce (ties_lane_sum B ρ leaves root) (ties_rows_sum B ρ leaves root) ?_ ?_
        · rw [eval_tieSum, eval_tieSum]
          simp only [tie]
        · rw [eval_tieSum, eval_tieSum]
          simp only [tie]
    | right t =>
      exact reduce (p := 0) (p' := 0) (Fin.append_right (m := 2) _ (fun _ => 0) t)
        (Fin.append_right (m := 2) _ (fun _ => 0) t) (by simp only [map_zero])
        (by simp only [map_zero])

/-- **The terminal value of the extended batch reads no value of a member without rows.** -/
theorem ties_terminal_leaves (o : BatchedFreshOut E ((ties B ρ leaves root).extended d).n)
    (v u : Fin (k + (2 + leaves)) → Fin 4 → E)
    (old : ∀ c, v (Fin.castAdd (2 + leaves) c) = u (Fin.castAdd (2 + leaves) c))
    (tie : ∀ t : Fin 2, v (Fin.natAdd k (Fin.castAdd leaves t)) =
      u (Fin.natAdd k (Fin.castAdd leaves t))) :
    terminal ((ties B ρ leaves root).extended d) o v =
      terminal ((ties B ρ leaves root).extended d) o u := by
  refine terminal_blind _ o v u fun j => ties_eval_leaves B ρ leaves root d _ _ ?_ ?_ j
  · rintro ⟨j, e⟩
    have run : ((ties B ρ leaves root).extended d).run (Fin.castAdd (2 + leaves) j) =
        Fin.castAdd (2 + leaves) (B.run j) :=
      Fin.append_left (fun j => Fin.castAdd (2 + leaves) (B.run j)) (Fin.natAdd k) j
    change _ + e.elim 0 (v (((ties B ρ leaves root).extended d).run (Fin.castAdd _ j))) =
      _ + e.elim 0 (u (((ties B ρ leaves root).extended d).run (Fin.castAdd _ j)))
    rw [run, old]
  · intro t e
    have run : ((ties B ρ leaves root).extended d).run
        (Fin.natAdd B.members (Fin.castAdd leaves t)) = Fin.natAdd k (Fin.castAdd leaves t) :=
      Fin.append_right (fun j => Fin.castAdd (2 + leaves) (B.run j)) (Fin.natAdd k) _
    change _ + v (((ties B ρ leaves root).extended d).run _) e =
      _ + u (((ties B ρ leaves root).extended d).run _) e
    rw [run, tie]

end Extension

end ProtogaLattice.Exec.IVC.DirectFresh
