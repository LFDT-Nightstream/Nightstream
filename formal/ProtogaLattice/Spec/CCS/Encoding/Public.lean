import ProtogaLattice.Spec.CCS.Linearization.Linearize

/-!
# A CCS with public columns: the private CCS, the instance CCS and the verifier's term

Decision record: `paper/decisions/DR-014-public-state-linked-runs.md`, decisions 2 and 3.

A CCS over `K` (`FieldCCS`) with a set `P` of public columns and public values `x`, of which only
the values on `P` are read. The prover's claims read only the private columns, and the verifier
adds the public columns' contribution itself.

* `priv P` is the CCS with every entry in a column of `P` set to `0`.
* `inst P x` is the CCS whose column `0` absorbs the public columns' contribution: entry `(row, 0)`
  gains `∑_{c ∈ P} M_l(row, c) x_c`, and the entries in `P` are `0`.
* `pubEval P x l u = ∑_{c ∈ P} \widetilde{M_l}(u, c) x_c`, the verifier's term for matrix `l` at
  the sum-check's point `u`.
* `pubSubst P x z` is `z` with its public columns replaced by `x`.

`priv P` and `inst P x` keep the terms, so their `degree` and `combine` are the CCS's by
definition. For `z` with `z_0 = 1`:

* `eval_mle_inst`: `\widetilde{M^x_l z}(u) = \widetilde{M^{priv}_l z}(u) + pubEval P x l u`;
* `inst_sat_iff`: `inst P x` holds for `z` exactly when the CCS holds for `pubSubst P x z`.

So a sum-check on `inst P x`, with claims on `priv P` plus `pubEval`, proves that `z` with
`z_P = x` satisfies the CCS (DR-015's merged front end, `Spec.Folding.Merged.FrontEnd`). DR-014 keeps the constant column out of `P`; the statements here hold
for every `P`. At `P = ∅` they are the CCS itself (`priv_empty`, `pubEval_empty`,
`pubSubst_empty`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset

section Subst

variable {K : Type*} {ℓz : ℕ}

/-- `z` with its public columns replaced by `x`. -/
def pubSubst (P : Finset (Fin ℓz → Bool)) (x z : (Fin ℓz → Bool) → K) (b : Fin ℓz → Bool) : K :=
  if b ∈ P then x b else z b

theorem pubSubst_empty (x z : (Fin ℓz → Bool) → K) : pubSubst ∅ x z = z :=
  funext fun _ => by simp only [pubSubst, notMem_empty, ite_false]

theorem pubSubst_of_eqOn {P : Finset (Fin ℓz → Bool)} {x z : (Fin ℓz → Bool) → K}
    (hx : ∀ c ∈ P, z c = x c) : pubSubst P x z = z :=
  funext fun b => by
    unfold pubSubst
    split_ifs with hb
    · exact (hx b hb).symm
    · rfl

end Subst

variable {K E : Type*} [Field K] [Field E] [Algebra K E] {ℓn ℓz s : ℕ}

namespace FieldCCS

variable (C : FieldCCS K ℓn ℓz s) (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → K)

/-- The CCS without its public cells: every entry in a column of `P` is `0`. -/
def priv : FieldCCS K ℓn ℓz s :=
  ⟨fun l row b => if b ∈ P then 0 else C.M l row b, C.terms⟩

/-- The CCS of the public values `x`: column `0` absorbs `∑_{c ∈ P} M_l(row, c) x_c`, and the
entries in `P` are `0`. -/
def inst : FieldCCS K ℓn ℓz s :=
  ⟨fun l row b => (C.priv P).M l row b +
    if b = (fun _ => false) then ∑ c ∈ P, C.M l row c * x c else 0, C.terms⟩

/-- The verifier's term for matrix `l` at `u`: `∑_{c ∈ P} \widetilde{M_l}(u, c) x_c`. -/
noncomputable def pubEval (l : Fin s) (u : Fin ℓn → E) : E :=
  eval u (mle fun row => ∑ c ∈ P, C.M l row c * x c)

theorem priv_terms : (C.priv P).terms = C.terms :=
  rfl

theorem inst_terms : (C.inst P x).terms = C.terms :=
  rfl

theorem degree_priv : (C.priv P).degree = C.degree :=
  rfl

theorem degree_inst : (C.inst P x).degree = C.degree :=
  rfl

theorem mulVec_pubSubst (l : Fin s) (z : (Fin ℓz → Bool) → K) (row : Fin ℓn → Bool) :
    C.mulVec l (pubSubst P x z) row = (C.priv P).mulVec l z row + ∑ c ∈ P, C.M l row c * x c := by
  have h : ∀ b, C.M l row b * pubSubst P x z b =
      (C.priv P).M l row b * z b + if b ∈ P then C.M l row b * x b else 0 := fun b => by
    by_cases hb : b ∈ P <;> simp [priv, pubSubst, hb]
  simp only [mulVec, h, sum_add_distrib, sum_ite_mem, univ_inter]

theorem mulVec_inst {z : (Fin ℓz → Bool) → K} (hz : z (fun _ => false) = 1) (l : Fin s)
    (row : Fin ℓn → Bool) : (C.inst P x).mulVec l z row = C.mulVec l (pubSubst P x z) row := by
  rw [mulVec_pubSubst]
  simp only [mulVec, inst, add_mul, sum_add_distrib, ite_mul, zero_mul, sum_ite_eq', mem_univ,
    ite_true, hz, mul_one]

/-- For `z_0 = 1`: `\widetilde{M^x_l z}(u) = \widetilde{M^{priv}_l z}(u) + pubEval P x l u`. -/
theorem eval_mle_inst {z : (Fin ℓz → Bool) → K} (hz : z (fun _ => false) = 1) (l : Fin s)
    (u : Fin ℓn → E) :
    eval u (mle ((C.inst P x).mulVec l z)) =
      eval u (mle ((C.priv P).mulVec l z)) + C.pubEval P x l u := by
  simp only [pubEval, eval_mle, C.mulVec_inst P x hz, mulVec_pubSubst, map_add, add_mul,
    sum_add_distrib]

/-- For `z_0 = 1`: `inst P x` holds for `z` exactly when the CCS holds for `z` with `z_P = x`. -/
theorem inst_sat_iff {z : (Fin ℓz → Bool) → K} (hz : z (fun _ => false) = 1) :
    (C.inst P x).Sat z ↔ C.Sat (pubSubst P x z) := by
  simp only [Sat, rowVal, inst_terms, C.mulVec_inst P x hz]

theorem priv_empty : C.priv ∅ = C := by
  simp only [priv, notMem_empty, ite_false]

theorem pubEval_empty (l : Fin s) (u : Fin ℓn → E) : C.pubEval ∅ x l u = 0 := by
  simp only [pubEval, sum_empty, eval_mle, map_zero, zero_mul, sum_const_zero]

end FieldCCS

end ProtogaLattice.Protocols
