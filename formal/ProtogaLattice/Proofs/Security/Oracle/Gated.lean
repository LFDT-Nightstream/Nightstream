import ProtogaLattice.Proofs.Security.Oracle.RangeProof
import PGLToMathlib.Algebra.MvPolynomial.Grid

/-!
# DR-004's selector-gated constraint system

Decision record: `paper/decisions/DR-004-boot-composition.md`, item 3. Paper: Definition 7
(lines 334–342) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

DR-004 folds two kinds of fresh instance into one accumulator: fresh inputs, whose witnesses
satisfy `f` and the range proof's rows `f_RP`, and the range claims of PGL-Boot's sub-digits,
whose witnesses satisfy `f_RP` alone. One fold system serves both. Its rows of `f` are multiplied
by a selector, an entry `sel` of `x_RP` (`gatedRP`), next to `withRP`'s rows of `(f, f_RP)`:

* at `x_sel = 1` row `i` evaluates to row `i` of `(f, f_RP)` (`eval_gatedRP_of_one`), so the rows
  vanish iff `f` and `f_RP` do (`eval_gatedRP_eq_zero_iff_of_one`);
* at `x_sel = 0` the rows of `f` evaluate to `0`, so the rows vanish iff `f_RP`'s do
  (`eval_gatedRP_eq_zero_iff_of_zero`);
* the system vanishes at `0` when `f_RP` does (`eval_zero_gatedRP`), as `hboot_complete` needs;
* `deg ≤ max(deg f + 1, deg f_RP)` (`totalDegree_gatedRP_le`).

A range proof `V` gets the selector as a new last entry of `x_RP` (`RangeVerifier.withSel`): its
verifier outputs `(x_RP, v)` with the constant `v`, and its rows read the old entries
(`RangeVerifier.selFRP`). `RangeVerifier.gated V f` is the gated system of `f` and those rows.

* On fresh inputs (`v = 1`), a range proof complete and sound for `Ξ_{f,n,B}` into
  `Ξ^fold_{(f,f_RP)}` is complete and sound into `Ξ^fold` of the gated system
  (`completeFor_withSel_one`, `soundFor_withSel_one`).
* On sub-digit claims (`v = 0`), a range proof complete and sound for the relation with no rows,
  `A w = t` and `‖w‖ ≤ B`, stays so into `Ξ^fold` of the gated system
  (`completeFor_withSel_zero`, `soundFor_withSel_zero`).

`Proofs.Folding.V1.Gated` applies this to Π_NC.
-/

namespace ProtogaLattice.RoK

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Relations

variable {R : Type*} [CommRing R]

/-! ## The gated system -/

/-- DR-004 item 3: the rows of `f`, each multiplied by the entry `sel` of `x_RP`, then the rows of
`f_RP`. -/
noncomputable def gatedRP {m n mRP nRP : ℕ} (sel : Fin mRP) (f : Fin n → MvPolynomial (Fin m) R)
    (fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R) :
    Fin (n + nRP) → MvPolynomial (Fin mRP ⊕ Fin m) R :=
  Fin.append (fun i => X (Sum.inl sel) * rename Sum.inr (f i)) fRP

variable {m n mRP nRP : ℕ} {sel : Fin mRP} {f : Fin n → MvPolynomial (Fin m) R}
  {fRP : Fin nRP → MvPolynomial (Fin mRP ⊕ Fin m) R}

theorem eval_gatedRP_castAdd (x : Fin mRP → R) (w : Fin m → R) (i : Fin n) :
    eval (Sum.elim x w) (gatedRP sel f fRP (Fin.castAdd nRP i)) = x sel * eval w (f i) := by
  rw [gatedRP, Fin.append_left, eval_mul, eval_X, Sum.elim_inl, eval_rename, Sum.elim_comp_inr]

theorem eval_gatedRP_natAdd (x : Fin mRP → R) (w : Fin m → R) (i : Fin nRP) :
    eval (Sum.elim x w) (gatedRP sel f fRP (Fin.natAdd n i)) = eval (Sum.elim x w) (fRP i) := by
  rw [gatedRP, Fin.append_right]

/-- With `x_sel = 1` the gated rows evaluate to the rows of `(f, f_RP)`. -/
theorem eval_gatedRP_of_one {x : Fin mRP → R} (hx : x sel = 1) (w : Fin m → R)
    (i : Fin (n + nRP)) :
    eval (Sum.elim x w) (gatedRP sel f fRP i) = eval (Sum.elim x w) (withRP f fRP i) := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · rw [eval_gatedRP_castAdd, hx, one_mul, withRP, Fin.append_left, eval_rename,
      Sum.elim_comp_inr]
  · rw [eval_gatedRP_natAdd, withRP, Fin.append_right]

/-- Fresh inputs (`x_sel = 1`): the gated rows vanish iff the rows of `f` and of `f_RP` do. -/
theorem eval_gatedRP_eq_zero_iff_of_one {x : Fin mRP → R} (hx : x sel = 1) (w : Fin m → R) :
    (∀ i, eval (Sum.elim x w) (gatedRP sel f fRP i) = 0) ↔
      (∀ i, eval w (f i) = 0) ∧ ∀ i, eval (Sum.elim x w) (fRP i) = 0 := by
  simp only [eval_gatedRP_of_one hx]
  exact eval_withRP_eq_zero_iff

/-- Sub-digit claims (`x_sel = 0`): the gated rows vanish iff the rows of `f_RP` do. -/
theorem eval_gatedRP_eq_zero_iff_of_zero {x : Fin mRP → R} (hx : x sel = 0) (w : Fin m → R) :
    (∀ i, eval (Sum.elim x w) (gatedRP sel f fRP i) = 0) ↔
      ∀ i, eval (Sum.elim x w) (fRP i) = 0 := by
  rw [Fin.forall_fin_add]
  simp only [eval_gatedRP_castAdd, eval_gatedRP_natAdd, hx, zero_mul, implies_true, true_and]

/-- The gated system vanishes at `0` when `f_RP` does, whatever `f` is. -/
theorem eval_zero_gatedRP (h : ∀ i, eval 0 (fRP i) = 0) (i : Fin (n + nRP)) :
    eval 0 (gatedRP sel f fRP i) = 0 := by
  have h0 : (0 : Fin mRP ⊕ Fin m → R) = Sum.elim (0 : Fin mRP → R) (0 : Fin m → R) := by
    funext v
    cases v <;> rfl
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · rw [h0, eval_gatedRP_castAdd, Pi.zero_apply, zero_mul]
  · rw [h0, eval_gatedRP_natAdd, ← h0]
    exact h i

/-- The gated system's degree: `deg ≤ max(deg f + 1, deg f_RP)`. -/
theorem totalDegree_gatedRP_le {df dRP : ℕ} (hf : ∀ i, (f i).totalDegree ≤ df)
    (hRP : ∀ i, (fRP i).totalDegree ≤ dRP) (i : Fin (n + nRP)) :
    (gatedRP sel f fRP i).totalDegree ≤ max (df + 1) dRP := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · rw [gatedRP, Fin.append_left]
    refine (totalDegree_mul _ _).trans (le_max_of_le_left ?_)
    rw [add_comm]
    exact Nat.add_le_add ((totalDegree_rename_le _ _).trans (hf i)) (MvPolynomial.totalDegree_X_le _)
  · rw [gatedRP, Fin.append_right]
    exact le_max_of_le_right (hRP i)

/-! ## The selector entry of `x_RP` -/

namespace RangeVerifier

variable {κ : ℕ} {Path Prover : Type*}

/-- The rows `f_RP` of `V` over `x_RP` extended by one entry, which they do not read. -/
noncomputable def selFRP (V : RangeVerifier R κ m mRP nRP Path Prover) :
    Fin nRP → MvPolynomial (Fin (mRP + 1) ⊕ Fin m) R :=
  fun i => rename (Sum.map Fin.castSucc id) (V.fRP i)

/-- `V` with the selector `v` appended to its output: `x_RP ↦ (x_RP, v)`. -/
noncomputable def withSel (V : RangeVerifier R κ m mRP nRP Path Prover) (v : R) :
    RangeVerifier R κ m (mRP + 1) nRP Path Prover where
  fRP := V.selFRP
  grid := V.grid
  accepts := V.accepts
  xRP cm P ρ := Fin.snoc (α := fun _ => R) (V.xRP cm P ρ) v

/-- DR-004's fold system for `f` and `V`'s rows: the rows of `f` gated by the last entry of
`x_RP`, then `V`'s rows. -/
noncomputable def gated (V : RangeVerifier R κ m mRP nRP Path Prover)
    (f : Fin n → MvPolynomial (Fin m) R) : Fin (n + nRP) → MvPolynomial (Fin (mRP + 1) ⊕ Fin m) R :=
  gatedRP (Fin.last mRP) f V.selFRP

variable (V : RangeVerifier R κ m mRP nRP Path Prover)

theorem eval_selFRP (x : Fin mRP → R) (v : R) (w : Fin m → R) (i : Fin nRP) :
    eval (Sum.elim (Fin.snoc (α := fun _ => R) x v) w) (V.selFRP i) =
      eval (Sum.elim x w) (V.fRP i) := by
  rw [selFRP, eval_rename, Sum.elim_comp_map, Fin.snoc_comp_castSucc, Function.comp_id]

theorem withSel_xRP_last (v : R) (cm : Fin κ → R) (P : Prover) (ρ : Path) :
    (V.withSel v).xRP cm P ρ (Fin.last mRP) = v :=
  Fin.snoc_last (α := fun _ => R) v (V.xRP cm P ρ)

/-- Fresh inputs: on `(x_RP, 1)` the gated rows vanish iff the rows of `(f, f_RP)` vanish on
`x_RP`. -/
theorem eval_gated_one_iff (x : Fin mRP → R) (w : Fin m → R) :
    (∀ i, eval (Sum.elim (Fin.snoc (α := fun _ => R) x 1) w) (V.gated f i) = 0) ↔
      ∀ i, eval (Sum.elim x w) (withRP f V.fRP i) = 0 := by
  rw [gated, eval_gatedRP_eq_zero_iff_of_one (Fin.snoc_last (α := fun _ => R) 1 x),
    eval_withRP_eq_zero_iff]
  simp only [eval_selFRP]

/-- Sub-digit claims: on `(x_RP, 0)` the gated rows vanish iff `V`'s rows vanish on `x_RP`. -/
theorem eval_gated_zero_iff (x : Fin mRP → R) (w : Fin m → R) :
    (∀ i, eval (Sum.elim (Fin.snoc (α := fun _ => R) x 0) w) (V.gated f i) = 0) ↔
      ∀ i, eval (Sum.elim x w) (V.fRP i) = 0 := by
  rw [gated, eval_gatedRP_eq_zero_iff_of_zero (Fin.snoc_last (α := fun _ => R) 0 x)]
  simp only [eval_selFRP]

theorem eval_zero_gated (h : ∀ i, eval 0 (V.fRP i) = 0) (i : Fin (n + nRP)) :
    eval 0 (V.gated f i) = 0 := by
  refine eval_zero_gatedRP (fun i => ?_) i
  rw [selFRP, eval_rename]
  exact h i

theorem totalDegree_gated_le {df dRP : ℕ} (hf : ∀ i, (f i).totalDegree ≤ df)
    (hRP : ∀ i, (V.fRP i).totalDegree ≤ dRP) (i : Fin (n + nRP)) :
    (V.gated f i).totalDegree ≤ max (df + 1) dRP :=
  totalDegree_gatedRP_le hf (fun i => (totalDegree_rename_le _ _).trans (hRP i)) i

/-! ## Definition 7 on the gated system -/

variable {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {B Bext ϱ : ℕ}
  {honest : (Fin κ → R) → (Fin m → R) → Prover}

/-- Fresh inputs: a range proof complete for `Ξ_{f,n,B}` stays complete into `Ξ^fold` of the
gated system, with selector `1`. -/
theorem completeFor_withSel_one (hV : V.Complete honest N A f B) :
    (V.withSel 1).CompleteFor honest N A f (V.gated f) B := fun cm w hw ρ => by
  obtain ⟨hacc, hop, hA, hn, hrows⟩ := hV cm w hw ρ
  exact ⟨hacc, hop, hA, hn, (V.eval_gated_one_iff _ w).mpr hrows⟩

/-- Fresh inputs: a range proof sound for `Ξ_{f,n,B}` stays sound from `Ξ^fold` of the gated
system, with selector `1`. -/
theorem soundFor_withSel_one (hV : V.Sound N A f B Bext ϱ) :
    (V.withSel 1).SoundFor N A f (V.gated f) B Bext ϱ := fun cm P wbar s h =>
  hV cm P wbar s fun ρ hρ => by
    obtain ⟨hacc, hop, hA, hn, hrows⟩ := h ρ hρ
    exact ⟨hacc, hop, hA, hn, (V.eval_gated_one_iff _ wbar).mp hrows⟩

/-- Sub-digit claims: a range proof complete for the relation with no rows (`A w = t`,
`‖w‖ ≤ B`) stays complete into `Ξ^fold` of the gated system, with selector `0`. -/
theorem completeFor_withSel_zero (hV : V.Complete honest N A ![] B) :
    (V.withSel 0).CompleteFor honest N A ![] (V.gated f) B := fun cm w hw ρ => by
  obtain ⟨hacc, hop, hA, hn, hrows⟩ := hV cm w hw ρ
  exact ⟨hacc, hop, hA, hn, (V.eval_gated_zero_iff _ w).mpr (eval_withRP_eq_zero_iff.mp hrows).2⟩

/-- Sub-digit claims: a range proof sound for the relation with no rows stays sound from
`Ξ^fold` of the gated system, with selector `0`. -/
theorem soundFor_withSel_zero (hV : V.Sound N A ![] B Bext ϱ) :
    (V.withSel 0).SoundFor N A ![] (V.gated f) B Bext ϱ := fun cm P wbar s h =>
  hV cm P wbar s fun ρ hρ => by
    obtain ⟨hacc, hop, hA, hn, hrows⟩ := h ρ hρ
    exact ⟨hacc, hop, hA, hn, eval_withRP_eq_zero_iff.mpr
      ⟨fun i => i.elim0, (V.eval_gated_zero_iff _ wbar).mp hrows⟩⟩

end RangeVerifier

end ProtogaLattice.RoK
