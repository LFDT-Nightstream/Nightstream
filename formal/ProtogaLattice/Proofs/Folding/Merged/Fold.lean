import ProtogaLattice.Spec.Folding.Merged.FrontEnd
import ProtogaLattice.Proofs.Folding.SlackFold.Count

/-!
# DR-015: DR-001's fold at degree `1` on the claim rows at a point, with `σ`

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, section 3 and its list "What Lean
must prove before it is accepted", item 4. DR-001's fold (`Folding/SlackFold/`) at `k = 1` and
`d = 1`. Its input accumulator is `(cm_0, Y_0, σ⃗, 0, u_0)` with `σ⃗ = (σ, σ², σ⁴, …)`
(`sigmaVec`), and its fresh input is `(cm_1, Y_1)` (`pointFoldInput`).

The fold is proved on any `n` rows `f_i` of total degree at most `1` (`rowFold_…`). A fresh row is
`f_i(Y_1, w̄_1)` and an accumulator row is `f_i^h(u_0, Y_0, w̄_0)`, `f_i^h = homogenize 1 f_i`.
The claim rows `pointRowPoly r` of `Spec.Folding.Merged.Acc` are one instance (`pointFold_…`). They
enter only through `totalDegree_pointRowPoly_le`, `eval_pointRowPoly` and
`eval_homogenize_pointRowPoly`, which turn `f_i` and `f_i^h` into `row^r_i(1, ·)` and `row^r_i`.

* `rowFold_out`: an accepted fold's output witness, with slack `1`, is in DR-001's homogenized
  relation with bound `γ`.
* `rowFold_complete` (DR-001's `hfold_complete`): on rows that vanish at `(1, Y_1, w_1)` and at
  `(u_0, Y_0, w_0)`, the honest fold passes the checks at every `(δ, α)`, and at every `c ∈ C` it
  is accepted with output `w_0 + c w_1` and bound `γ + TB`.
* `rowFold_identity_at` (`hfold_sound_at`): at one `(δ, α)`, two values of `c` whose output
  equations hold on the line `w̄_0 + c w̄_1` give `∑_i pow_i(β + α δ⃗) f_i(Y_1, w̄_1) = 0` and
  `∑_i pow_i(β + α δ⃗) f_i^h(u_0, Y_0, w̄_0) = e + ∑_{i=1}^t F_i α^i`.
* `sum_pow_eq_of_seed`: if more than `t` values of `α` satisfy the second identity at one `δ`,
  then `∑_i pow_i(β) a_i = e`.
* `rowFold_sound_tree`: on a tree with `n` values of `σ`, under each `n` of `δ`, `t + 1` of `α`
  and `2` of `c`, for `n ≤ 2^t` rows, every fresh row and every accumulator row vanishes. The seed
  on a tree (`eq_zero_of_pow_seed_tree`) gives every fresh row; at each `σ` the `α` step gives
  `∑_i pow_i(σ⃗) f_i^h = 0` for the accumulator, which is `∑_i σ^i f_i^h = 0` (`sum_pow_sigma`);
  and `σ`'s lemma over the `n` values of `σ` gives every accumulator row (`eq_zero_of_sigma`).
* `card_sigma_bad_le`: if a row `v_{i₀}` is nonzero, at most `n − 1` values of `σ` in a sampling
  set give `∑_i pow_i(σ⃗) v_i = 0` (`card_sigma_zeros_le`).
* `count_inexact`: the binding route's count on fixed values `v_i` of the fresh rows and `a_i` of
  the accumulator's, for `n ≤ 2^t` rows and not all zero: at most `(n − 1 + t)|C|²` of the
  triples `(σ, δ, α_f) ∈ C³` satisfy the fold's two identities `∑_i pow_i(σ⃗ + α_f δ⃗) v_i = 0`
  and `∑_i pow_i(σ⃗ + α_f δ⃗) a_i = ∑_{i=1}^t F_i α_f^i`. A fresh row that does not vanish is
  caught by `(δ, α_f)` for every `σ` (`card_seed_zeros_le`); otherwise an accumulator row that
  does not vanish is caught by `σ` at all but `n − 1` values (`card_sigma_bad_le`) and then by
  `α_f` at all but `t` values per `δ` (`card_seed_acc_le`). A bad path never needs both, so the
  count is `n − 1 + t` per `|C|`, not `(n − 1) + (n − 1 + t)`.
* The claim rows at `r`, `n = (s + 1)ν`: `pointInst o r` is DR-001's accumulator `o` with the
  carried point `r`, and for the rows at `r` and slack `1` DR-001's relation is `PointAccRel`
  (`pointAccRel_pointInst_iff`). `pointFold_out`, `pointFold_complete`, `pointFold_identity_at`
  and `pointFold_sound_tree` are the four `rowFold_…` theorems at `f = pointRowPoly r`, with
  `PointAccRel` at `r` for the output and `ClaimsExact` for the vanishing rows.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

section Sigma

variable {R : Type*} [CommRing R]

/-- `σ⃗ = (σ, σ², σ⁴, …, σ^{2^{t−1}})`. -/
def sigmaVec (t : ℕ) (σ : R) : Fin t → R :=
  fun l => σ ^ 2 ^ (l : ℕ)

open Classical in
/-- `σ`'s lemma counted for `n ≤ 2^t` rows: if `v_{i₀} ≠ 0`, at most `n − 1` elements `σ` of a
sampling set give `∑_i pow_i(σ⃗) v_i = 0`. -/
theorem card_sigma_bad_le {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) {t n : ℕ} (hn : n ≤ 2 ^ t)
    {v : Fin n → R} {i₀ : Fin n} (hv : v i₀ ≠ 0) :
    #{σ ∈ C | ∑ i : Fin n, pow (sigmaVec t σ) i * v i = 0} ≤ n - 1 := by
  have h : {σ ∈ C | ∑ i : Fin n, pow (sigmaVec t σ) i * v i = 0} =
      {σ ∈ C | ∑ i : Fin n, σ ^ (i : ℕ) * v i = 0} :=
    filter_congr fun σ _ => by
      rw [show sigmaVec t σ = fun l : Fin t => σ ^ 2 ^ (l : ℕ) from rfl, sum_pow_sigma hn]
  rw [h]
  exact card_sigma_zeros_le hC hv

/-- At one `δ`, if more than `t` values `α` of a sampling set satisfy
`∑_i pow_i(β + α δ⃗) a_i = e + ∑_{i=1}^t F_i α^i`, then `∑_i pow_i(β) a_i = e`. -/
theorem sum_pow_eq_of_seed {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) {n t : ℕ} (hcard : t < #S)
    (β : Fin t → R) (a : Fin n → R) (δ : R) {e : R} {F : Fin t → R}
    (h : ∀ α ∈ S, ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * a i =
      e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1)) :
    ∑ i : Fin n, pow β i * a i = e := by
  have hp := eval_zero_eq_of_eval_eq hS hcard
    (natDegree_foldF_le β (fun i => (MvPolynomial.C (a i) : MvPolynomial (Fin 0) R)) Fin.elim0 δ)
    (F := F) fun α hα => by
      rw [eval_foldF]
      simpa only [MvPolynomial.eval_C] using h α hα
  rw [eval_foldF] at hp
  simpa only [MvPolynomial.eval_C, zero_mul, add_zero] using hp

open Classical in
/-- `card_acc_zeros_le` on values: if `∑_i pow_i(β) a_i ≠ e`, then at any `δ` and for any
`F_1, …, F_t`, at most `t` values `α ∈ C` satisfy
`∑_i pow_i(β + α δ⃗) a_i = e + ∑_{i=1}^t F_i α^i`. -/
theorem card_seed_acc_le {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) {n t : ℕ} (β : Fin t → R)
    (a : Fin n → R) {e : R} (he : ∑ i : Fin n, pow β i * a i ≠ e) (δ : R) (F : Fin t → R) :
    #{α ∈ C | ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * a i =
      e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1)} ≤ t := by
  have h := card_acc_zeros_le hC β (fun i => (MvPolynomial.C (a i) : MvPolynomial (Fin 0) R))
    Fin.elim0 (by simpa only [MvPolynomial.eval_C] using he) δ F
  simpa only [MvPolynomial.eval_C] using h

/-- DR-015's fold input: the accumulator `(cm_0, Y_0, σ⃗, 0, u_0)` and the fresh input
`(cm_1, Y_1)`. -/
def pointFoldInput {κ n : ℕ} (t : ℕ) (cm0 cm1 : Fin κ → R) (u0 : R) (Y0 Y1 : Fin n → R)
    (σ : R) : HFoldInput R κ n t 1 :=
  ⟨⟨⟨cm0, Y0, sigmaVec t σ, 0⟩, u0⟩, fun _ => ⟨cm1, Y1⟩⟩

end Sigma

section Inexact

open Fintype

open Classical in
/-- The count on fixed rows, for `n ≤ 2^t` rows and a sampling set `C`. Let the values `v_i` of
the fresh rows and `a_i` of the accumulator's not all be zero. If every triple `(σ, δ, α_f)` with
`p σ δ α_f` satisfies `∑_i pow_i(σ⃗ + α_f δ⃗) v_i = 0` and
`∑_i pow_i(σ⃗ + α_f δ⃗) a_i = ∑_{i=1}^t F_i α_f^i`, at most `(n − 1 + t)|C|²` of the triples
`(σ, δ, α_f) ∈ C³` satisfy `p`. -/
theorem count_inexact {R : Type*} [CommRing R] {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) {n t : ℕ} (hn : n ≤ 2 ^ t)
    {v a : Fin n → R} (hva : ¬ ∀ i, v i = 0 ∧ a i = 0) (p : R → R → R → Prop)
    [∀ σ δ, DecidablePred (p σ δ)] (F : R → R → Fin t → R)
    (hid : ∀ σ δ α, p σ δ α →
      (∑ i : Fin n, pow (fun l => sigmaVec t σ l + α * δ ^ 2 ^ (l : ℕ)) i * v i = 0) ∧
        ∑ i : Fin n, pow (fun l => sigmaVec t σ l + α * δ ^ 2 ^ (l : ℕ)) i * a i =
          0 + ∑ i : Fin t, F σ δ i * α ^ ((i : ℕ) + 1)) :
    ∑ σ ∈ C, ∑ δ ∈ C, #{α ∈ C | p σ δ α} ≤ (n - 1 + t) * #C ^ 2 := by
  by_cases hv : ∃ i, v i ≠ 0
  · obtain ⟨i₀, hi₀⟩ := hv
    calc ∑ σ ∈ C, ∑ δ ∈ C, #{α ∈ C | p σ δ α}
        ≤ ∑ σ ∈ C, #{x ∈ C ×ˢ C | ∑ i : Fin n,
            pow (fun l => sigmaVec t σ l + x.2 * x.1 ^ 2 ^ (l : ℕ)) i * v i = 0} := by
          refine sum_le_sum fun σ _ => ?_
          rw [card_filter_product]
          exact sum_le_sum fun δ _ => card_le_card fun α hα => by
            rw [mem_filter] at hα ⊢
            exact ⟨hα.1, (hid σ δ α hα.2).1⟩
      _ ≤ ∑ _σ ∈ C, (n - 1 + t) * #C :=
          sum_le_sum fun σ _ => card_seed_zeros_le hC hn (sigmaVec t σ) hi₀
      _ = (n - 1 + t) * #C ^ 2 := by
          rw [sum_const, smul_eq_mul]
          ring
  · push Not at hv
    obtain ⟨i₀, hi₀⟩ : ∃ i, a i ≠ 0 := by
      by_contra h
      push Not at h
      exact hva fun i => ⟨hv i, h i⟩
    have hσ : ∀ σ ∈ C, ¬ (∑ i : Fin n, pow (sigmaVec t σ) i * a i = 0) →
        ∑ δ ∈ C, #{α ∈ C | p σ δ α} ≤ #C * t := fun σ _ hσ' => by
      calc ∑ δ ∈ C, #{α ∈ C | p σ δ α}
          ≤ ∑ _δ ∈ C, t := sum_le_sum fun δ _ =>
            (card_le_card fun α hα => by
              rw [mem_filter] at hα ⊢
              exact ⟨hα.1, (hid σ δ α hα.2).2⟩).trans
            (card_seed_acc_le hC (sigmaVec t σ) a hσ' δ (F σ δ))
        _ = #C * t := by rw [sum_const, smul_eq_mul]
    calc ∑ σ ∈ C, ∑ δ ∈ C, #{α ∈ C | p σ δ α}
        ≤ #{σ ∈ C | ∑ i : Fin n, pow (sigmaVec t σ) i * a i = 0} * (#C * #C) + #C * (#C * t) :=
          sum_le_card_filter_mul_add C _ _ (fun σ _ _ =>
            (sum_le_sum fun δ _ => card_filter_le _ _).trans (by rw [sum_const, smul_eq_mul])) hσ
      _ ≤ (n - 1) * (#C * #C) + #C * (#C * t) :=
          Nat.add_le_add_right (Nat.mul_le_mul_right _ (card_sigma_bad_le hC hn hi₀)) _
      _ = (n - 1 + t) * #C ^ 2 := by ring

end Inexact

section Rows

/-! ## The fold on rows of total degree at most `1` -/

variable {R : Type*} [CommRing R] {κ m mRP n t : ℕ}

/-- An accepted fold's output witness, with slack `1`, is in DR-001's homogenized relation with
bound `γ`. -/
theorem rowFold_out {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {γ : ℕ} {inp : HFoldInput R κ mRP t 1}
    {P : HFoldProver R m t 1} {δ α : R} {c : Fin 1 → R} (h : HFoldAccepts N A f 1 γ inp P δ α c) :
    HAccRel N A f 1 γ 1 (hfoldVerifier inp δ α (P.F δ) (P.G δ α) c) ⟨(P.out δ α c).w, 1⟩ := by
  obtain ⟨-, hs, hrel⟩ := h
  have he : (⟨(P.out δ α c).w, 1⟩ : RelWit R m) = P.out δ α c := by
    rw [← hs]
  rw [he]
  exact hrel

/-- Completeness of the fold at `d = 1` on rows of total degree at most `1` (DR-015 section 6).
Let every row vanish at `(1, Y_1, w_1)` and its homogenization at `(u_0, Y_0, w_0)`, with
`A w_0 = cm_0`, `‖w_0‖ ≤ γ`, `A w_1 = cm_1` and `‖w_1‖ ≤ B`. For every `σ`, `δ` and `α`, the honest
fold on the input `(cm_0, Y_0, σ⃗, 0, u_0)`, `(cm_1, Y_1)` is accepted at every `c ∈ C` with output
bound `γ + TB`, and its output witness is `w_0 + c w_1`. -/
theorem rowFold_complete {N : NormModel R} (Ch : ChallengeSet N) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hf : ∀ i, (f i).totalDegree ≤ 1)
    {cm0 cm1 : Fin κ → R} {u0 : R} {Y0 Y1 : Fin mRP → R} {w0 w1 : Fin m → R} {γ B : ℕ}
    (h0 : A *ᵥ w0 = cm0) (hn0 : N.vecNorm w0 ≤ γ) (h1 : A *ᵥ w1 = cm1) (hn1 : N.vecNorm w1 ≤ B)
    (hex : ∀ i, eval (Sum.elim Y1 w1) (f i) = 0 ∧
      eval (Option.elim' u0 (Sum.elim Y0 w0)) (homogenize 1 (f i)) = 0)
    (σ δ α : R) {c : R} (hc : c ∈ Ch.C) :
    HFoldAccepts N A f 1 (γ + Ch.T * B) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
        (hfoldHonest 1 f (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) (Fin.cons w0 fun _ => w1)) δ α
        (fun _ => c) ∧
      ((hfoldHonest 1 f (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) (Fin.cons w0 fun _ => w1)).out δ α
        fun _ => c).w = w0 + c • w1 := by
  have hacc : HAccRel N A f 1 γ 1 (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ).acc
      ⟨(Fin.cons w0 fun _ => w1 : Fin (1 + 1) → _) 0, 1⟩ := by
    refine ⟨N.opNorm_one_le, h0, by rw [one_smul]; exact hn0, ?_⟩
    show ∑ i : Fin n, pow (sigmaVec t σ) i * eval (Option.elim' u0 (Sum.elim Y0 w0))
      (homogenize 1 (f i)) = 0
    exact sum_eq_zero fun i _ => by rw [(hex i).2, mul_zero]
  have hfr : ∀ j, FoldRel N A f B 1 ((pointFoldInput t cm0 cm1 u0 Y0 Y1 σ).fresh j)
      ⟨(Fin.cons w0 fun _ => w1 : Fin (1 + 1) → _) j.succ, 1⟩ := fun j =>
    ⟨N.opNorm_one_le, h1, by rw [one_smul]; exact hn1, fun i => (hex i).1⟩
  obtain ⟨hchk, hout⟩ := hfold_complete Ch hf hacc hfr δ α
  have hw : ((hfoldHonest 1 f (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
      (Fin.cons w0 fun _ => w1)).out δ α fun _ => c).w = w0 + c • w1 := by
    show w0 + ∑ _j : Fin 1, c • w1 = w0 + c • w1
    rw [Fin.sum_univ_one]
  have h := hout (fun _ => c) fun _ => hc
  rw [one_mul] at h
  exact ⟨⟨hchk, rfl, h⟩, hw⟩

/-- The fold at one `(δ, α)` and `d = 1` on rows of total degree at most `1` (`hfold_sound_at`).
Let `S` be a sampling set with at least two elements. If `G` passes the checks and the output
equation holds for `w̄_0 + c w̄_1` at every `c ∈ S`, then
`∑_i pow_i(β + α δ⃗) f_i(Y_1, w̄_1) = 0` for the fresh input `(cm_1, Y_1)` and
`∑_i pow_i(β + α δ⃗) f_i^h(u_0, Y_0, w̄_0) = e + ∑_{i=1}^t F_i α^i` for the accumulator. -/
theorem rowFold_identity_at {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hcard : 1 < #S)
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hf : ∀ i, (f i).totalDegree ≤ 1)
    {inp : HFoldInput R κ mRP t 1} {F : Fin t → R} {G : MvPolynomial (Fin 1) R}
    (hchk : hfoldChecks 1 G) {δ α : R} {w0 w1 : Fin m → R}
    (hout : ∀ c ∈ S, HAccEq f 1 (hfoldVerifier inp δ α F G fun _ => c) (w0 + c • w1)) :
    ∑ i : Fin n, pow (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) i *
        eval (Sum.elim (inp.fresh 0).x w1) (f i) = 0 ∧
      ∑ i : Fin n, pow (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) i *
          eval (Option.elim' inp.acc.u (Sum.elim inp.acc.x w0)) (homogenize 1 (f i)) =
        inp.acc.e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1) := by
  obtain ⟨hfr, hac⟩ := hfold_sound_at hS le_rfl hcard hf hchk (ws := Fin.cons w0 fun _ => w1)
    fun c hc => by
      have h := hout (c 0) (hc 0)
      rw [show c = fun _ => c 0 from funext fun j => by rw [Subsingleton.elim j 0]]
      simpa only [Fin.sum_univ_one, Fin.cons_zero, Fin.cons_succ] using h
  exact ⟨by simpa only [Fin.cons_succ] using hfr 0, by simpa only [Fin.cons_zero] using hac⟩

/-- Soundness of the fold at `d = 1` with `σ` on a tree, on `n ≤ 2^t` rows of total degree at most
`1` (DR-015 section 5, step 4). Let `C` be a sampling set. Take a tree of challenges in `C`: at
least `n` values `σ ∈ Sσ`, under each at least `n` values `δ ∈ Sδ σ`, under each at least `t + 1`
values `α ∈ Sα σ δ`, and under each at least `2` values `c ∈ Sc σ δ α`. Let `P σ` be the fold's
prover on the input `(cm_0, Y_0, σ⃗, 0, u_0)`, `(cm_1, Y_1)`. If `G` passes the checks at every
node and the output equation holds for `w̄_0 + c w̄_1` at every leaf, then every row vanishes at
`(1, Y_1, w̄_1)` and every homogenized row at `(u_0, Y_0, w̄_0)`. -/
theorem rowFold_sound_tree {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) (hn : n ≤ 2 ^ t)
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hf : ∀ i, (f i).totalDegree ≤ 1)
    (cm0 cm1 : Fin κ → R) (u0 : R) (Y0 Y1 : Fin mRP → R) {Sσ : Finset R} (hSσ : Sσ ⊆ C)
    (hσ : n ≤ #Sσ) {Sδ : R → Finset R} {Sα : R → R → Finset R} {Sc : R → R → R → Finset R}
    (hSδ : ∀ σ ∈ Sσ, Sδ σ ⊆ C ∧ n ≤ #(Sδ σ))
    (hSα : ∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, Sα σ δ ⊆ C ∧ t < #(Sα σ δ))
    (hSc : ∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, Sc σ δ α ⊆ C ∧ 1 < #(Sc σ δ α))
    (P : R → HFoldProver R m t 1)
    (hchk : ∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, hfoldChecks 1 ((P σ).G δ α))
    {w0 w1 : Fin m → R}
    (hout : ∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, ∀ c ∈ Sc σ δ α,
      HAccEq f 1
        (hfoldVerifier (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) δ α ((P σ).F δ) ((P σ).G δ α)
          fun _ => c) (w0 + c • w1)) :
    ∀ i, eval (Sum.elim Y1 w1) (f i) = 0 ∧
      eval (Option.elim' u0 (Sum.elim Y0 w0)) (homogenize 1 (f i)) = 0 := by
  intro i
  have hn0 : 0 < n := i.pos
  have hat := fun σ hσ' δ hδ α hα => rowFold_identity_at
    (sampling_mono hC (hSc σ hσ' δ hδ α hα).1) (hSc σ hσ' δ hδ α hα).2 hf
    (inp := pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) (hchk σ hσ' δ hδ α hα)
    (hout σ hσ' δ hδ α hα)
  obtain ⟨σ₀, hσ₀⟩ : Sσ.Nonempty := card_pos.mp (by omega)
  have hfresh : ∀ i, eval (Sum.elim Y1 w1) (f i) = 0 :=
    eq_zero_of_pow_seed_tree hC hn (hSδ σ₀ hσ₀).1 (hSδ σ₀ hσ₀).2 (hSα σ₀ hσ₀) (sigmaVec t σ₀)
      fun δ hδ α hα => (hat σ₀ hσ₀ δ hδ α hα).1
  have hzero : ∀ σ ∈ Sσ, ∑ i : Fin n, σ ^ (i : ℕ) *
      eval (Option.elim' u0 (Sum.elim Y0 w0)) (homogenize 1 (f i)) = 0 := fun σ hσ' => by
    obtain ⟨δ, hδ⟩ : (Sδ σ).Nonempty := card_pos.mp (by have := (hSδ σ hσ').2; omega)
    rw [← sum_pow_sigma hn σ]
    exact sum_pow_eq_of_seed (sampling_mono hC (hSα σ hσ' δ hδ).1) (hSα σ hσ' δ hδ).2
      (sigmaVec t σ) _ δ fun α hα => (hat σ hσ' δ hδ α hα).2
  exact ⟨hfresh i, eq_zero_of_sigma (sampling_mono hC hSσ) hσ hzero i⟩

end Rows

/-! ## The claim rows at a point -/

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {E : Type*} [Field E]
  [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ m s κ t : ℕ}
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m)

/-- DR-001's accumulator `(cm, x, β, e, u)` with the carried point `r`: `(cm, r, x, β, e, u)`. -/
def pointInst {n : ℕ} (o : HAccInst R κ n t) (r : Fin ℓ₁ → E) : PointAccInst R E κ ℓ₁ n t :=
  ⟨o.cm, r, o.x, o.β, o.e, o.u⟩

/-- For the rows at `r` and slack `1`, DR-001's homogenized relation is `PointAccRel` at `r`. -/
theorem pointAccRel_pointInst_iff (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (γ : ℕ) (o : HAccInst R κ ((s + 1) * ν) t) (r : Fin ℓ₁ → E)
    (w : Fin m → R) :
    PointAccRel bE pos N A cs γ (pointInst o r) w ↔
      HAccRel N A (pointRowPoly bE pos cs r) 1 γ 1 o ⟨w, 1⟩ := by
  have he := pointAccEq_iff bE pos cs (pointInst o r) w
  constructor
  · rintro ⟨hA, hn, heq⟩
    exact ⟨N.opNorm_one_le, hA, by rw [one_smul]; exact hn, he.mp heq⟩
  · rintro ⟨-, hA, hn, heq⟩
    rw [one_smul] at hn
    exact ⟨hA, hn, he.mpr heq⟩

/-- An accepted fold's output, with the carried point `r`, is in `PointAccRel` at `r` with the
output witness (`rowFold_out`). -/
theorem pointFold_out {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s} {r : Fin ℓ₁ → E} {γ : ℕ}
    {inp : HFoldInput R κ ((s + 1) * ν) t 1} {P : HFoldProver R m t 1} {δ α : R}
    {c : Fin 1 → R} (h : HFoldAccepts N A (pointRowPoly bE pos cs r) 1 γ inp P δ α c) :
    PointAccRel bE pos N A cs γ (pointInst (hfoldVerifier inp δ α (P.F δ) (P.G δ α) c) r)
      (P.out δ α c).w :=
  (pointAccRel_pointInst_iff bE pos N A cs γ _ r _).mpr (rowFold_out h)

/-- Completeness of the fold at `d = 1` (DR-015 section 6, `rowFold_complete`). Let the claims at
`r` be exact for `w_0` and `w_1`, with `A w_0 = cm_0`, `‖w_0‖ ≤ γ`, `A w_1 = cm_1` and
`‖w_1‖ ≤ B`. For every `σ`, `δ` and `α`, the honest fold on the input `(cm_0, Y_0, σ⃗, 0, u_0)`,
`(cm_1, Y_1)` is accepted at every `c ∈ C` with output bound `γ + TB`, and its output witness is
`w_0 + c w_1`. -/
theorem pointFold_complete {N : NormModel R} (Ch : ChallengeSet N) {A : Matrix (Fin κ) (Fin m) R}
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) {cm0 cm1 : Fin κ → R} {u0 : R}
    {Y0 Y1 : Fin ((s + 1) * ν) → R} {w0 w1 : Fin m → R} {γ B : ℕ} (h0 : A *ᵥ w0 = cm0)
    (hn0 : N.vecNorm w0 ≤ γ) (h1 : A *ᵥ w1 = cm1) (hn1 : N.vecNorm w1 ≤ B)
    (hex : ClaimsExact bE pos cs r u0 Y1 Y0 w0 w1) (σ δ α : R) {c : R} (hc : c ∈ Ch.C) :
    HFoldAccepts N A (pointRowPoly bE pos cs r) 1 (γ + Ch.T * B)
        (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
        (hfoldHonest 1 (pointRowPoly bE pos cs r) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
          (Fin.cons w0 fun _ => w1)) δ α (fun _ => c) ∧
      ((hfoldHonest 1 (pointRowPoly bE pos cs r) (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ)
          (Fin.cons w0 fun _ => w1)).out δ α fun _ => c).w = w0 + c • w1 :=
  rowFold_complete Ch (totalDegree_pointRowPoly_le bE pos cs r) h0 hn0 h1 hn1
    (fun i => by rw [eval_pointRowPoly, eval_homogenize_pointRowPoly]; exact hex i) σ δ α hc

/-- The fold at one `(δ, α)` and `d = 1` (`rowFold_identity_at`). Let `S` be a sampling set with
at least two elements. If `G` passes the checks and the output equation holds for `w̄_0 + c w̄_1`
at every `c ∈ S`, then `∑_i pow_i(β + α δ⃗) row_i(1, Y_1, w̄_1) = 0` for the fresh input
`(cm_1, Y_1)` and `∑_i pow_i(β + α δ⃗) row_i(u_0, Y_0, w̄_0) = e + ∑_{i=1}^t F_i α^i` for the
accumulator. -/
theorem pointFold_identity_at {S : Finset R}
    (hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R) (hcard : 1 < #S)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) {inp : HFoldInput R κ ((s + 1) * ν) t 1}
    {F : Fin t → R} {G : MvPolynomial (Fin 1) R} (hchk : hfoldChecks 1 G) {δ α : R}
    {w0 w1 : Fin m → R}
    (hout : ∀ c ∈ S, HAccEq (pointRowPoly bE pos cs r) 1 (hfoldVerifier inp δ α F G fun _ => c)
      (w0 + c • w1)) :
    ∑ i : Fin ((s + 1) * ν), pow (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) i *
        pointRow bE pos cs r i 1 (inp.fresh 0).x w1 = 0 ∧
      ∑ i : Fin ((s + 1) * ν), pow (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) i *
          pointRow bE pos cs r i inp.acc.u inp.acc.x w0 =
        inp.acc.e + ∑ i : Fin t, F i * α ^ ((i : ℕ) + 1) := by
  simpa only [eval_pointRowPoly, eval_homogenize_pointRowPoly] using
    rowFold_identity_at hS hcard (totalDegree_pointRowPoly_le bE pos cs r) hchk hout

/-- Soundness of the fold at `d = 1` with `σ` on a tree (DR-015 section 5, step 4,
`rowFold_sound_tree`). Let `C` be a sampling set and `n = (s + 1) ν ≤ 2^t` the number of rows.
Take a tree of challenges in `C`: at least `n` values `σ ∈ Sσ`, under each at least `n` values
`δ ∈ Sδ σ`, under each at least `t + 1` values `α ∈ Sα σ δ`, and under each at least `2` values
`c ∈ Sc σ δ α`. Let `P σ` be the fold's prover on the input `(cm_0, Y_0, σ⃗, 0, u_0)`,
`(cm_1, Y_1)`. If `G` passes the checks at every node and the output equation holds for
`w̄_0 + c w̄_1` at every leaf, then the claims at `r` are exact for `(w̄_0, w̄_1)`: every row of the
fresh input vanishes at `(1, Y_1, w̄_1)` and every row of the accumulator at `(u_0, Y_0, w̄_0)`. -/
theorem pointFold_sound_tree {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) (hn : (s + 1) * ν ≤ 2 ^ t)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (cm0 cm1 : Fin κ → R) (u0 : R)
    (Y0 Y1 : Fin ((s + 1) * ν) → R) {Sσ : Finset R} (hSσ : Sσ ⊆ C) (hσ : (s + 1) * ν ≤ #Sσ)
    {Sδ : R → Finset R} {Sα : R → R → Finset R} {Sc : R → R → R → Finset R}
    (hSδ : ∀ σ ∈ Sσ, Sδ σ ⊆ C ∧ (s + 1) * ν ≤ #(Sδ σ))
    (hSα : ∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, Sα σ δ ⊆ C ∧ t < #(Sα σ δ))
    (hSc : ∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, Sc σ δ α ⊆ C ∧ 1 < #(Sc σ δ α))
    (P : R → HFoldProver R m t 1)
    (hchk : ∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, hfoldChecks 1 ((P σ).G δ α))
    {w0 w1 : Fin m → R}
    (hout : ∀ σ ∈ Sσ, ∀ δ ∈ Sδ σ, ∀ α ∈ Sα σ δ, ∀ c ∈ Sc σ δ α,
      HAccEq (pointRowPoly bE pos cs r) 1
        (hfoldVerifier (pointFoldInput t cm0 cm1 u0 Y0 Y1 σ) δ α ((P σ).F δ) ((P σ).G δ α)
          fun _ => c) (w0 + c • w1)) :
    ClaimsExact bE pos cs r u0 Y1 Y0 w0 w1 := fun i => by
  simpa only [eval_pointRowPoly, eval_homogenize_pointRowPoly] using
    rowFold_sound_tree hC hn (totalDegree_pointRowPoly_le bE pos cs r) cm0 cm1 u0 Y0 Y1 hSσ hσ
      hSδ hSα hSc P hchk hout i

end ProtogaLattice.Protocols
