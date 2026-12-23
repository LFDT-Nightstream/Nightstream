import ProtogaLattice.Spec.Accumulation.Hash.EquationSystem
import ProtogaLattice.Implementation.CCS.Computation.Field

/-!
# A CCS over `ℤ_q` as a system of polynomial equations

Paper: ePrint 2025/753, Remark 5.4: `p̂_i(Z) = ∑_j c_j ∏_{a ∈ S_j} ⟨m_{a,i}, Z⟩`. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 1.

Remark 5.4 gives a CCS no constant column and takes `z = (x, w)` in that order. This project's CCS
(`FqCCS`) holds the constant `1` in column `0`, the public state in columns `1, …, 2w` and the
private values in the others. The choices made here:

* The public input is the `2w` state elements. The witness is a full column vector, one value per
  column, as DR-041 commits a padded assignment. The system never reads the witness at column `0`
  or at a public column.
* `colVar c` is what a row reads at column `c`: the constant `1` at column `0`, public variable
  `c − 1` at a public column, and witness variable `c` at any other.
* `toSystem` is the system, with row `i` named by the point `(binEquiv m).symm i`. `assign x w` is
  the column assignment that it evaluates: `1` in column `0`, `x` in the public columns as
  `pubAt` places it, and `w` in the others.
-/

namespace ProtogaLattice.Exec.FqCCS

open MvPolynomial ProtogaLattice.Protocols.HashAccumulation

variable {q : ℕ} [NeZero q] {n M s : ℕ} (C : FqCCS q n M s)

/-- What a row reads at column `c`: `1` at column `0`, the public variable `c − 1` at a public
column, and the witness variable `c` at any other. -/
noncomputable def colVar (c : Fin M) : MvPolynomial (Fin (C.w + C.w) ⊕ Fin M) (ZMod q) :=
  if c.val = 0 then 1
  else if h : 0 < c.val ∧ c.val ≤ C.w + C.w then X (.inl ⟨c.val - 1, by omega⟩)
  else X (.inr c)

/-- `⟨m_{l,i}, Z⟩`: row `i` of matrix `l` as a linear form. -/
noncomputable def linPoly (l : Fin s) (i : Fin n) :
    MvPolynomial (Fin (C.w + C.w) ⊕ Fin M) (ZMod q) :=
  ((C.mats l).filter fun c => c.row = i).foldr
    (fun c acc => MvPolynomial.C (toZ c.val) * C.colVar c.col + acc) 0

/-- Remark 5.4's `p̂_i(Z) = ∑_j c_j ∏_{l ∈ S_j} ⟨m_{l,i}, Z⟩`. -/
noncomputable def rowPoly (i : Fin n) : MvPolynomial (Fin (C.w + C.w) ⊕ Fin M) (ZMod q) :=
  (C.terms.map fun T => MvPolynomial.C (toZ T.1) * (T.2.map fun l => C.linPoly l i).prod).sum

/-- The column assignment of a public input `x` and a witness `w`: `1` in column `0`, `x` in the
public columns, and `w` in the others. -/
def assign (x : Fin (C.w + C.w) → Fin q) (w : Fin M → Fin q) (c : Fin M) : Fin q :=
  if c.val = 0 then 1 else if C.isPub c then C.pubAt x c else w c

/-- The CCS on `2^m` rows as a system of `2^m` polynomial equations in its `2w` public state
elements and one witness variable per column (Remark 5.4 of ePrint 2025/753). -/
noncomputable def toSystem {m : ℕ} (C : FqCCS q (2 ^ m) M s) :
    EquationSystem (ZMod q) m (C.w + C.w) M :=
  ⟨fun i => C.rowPoly (binEquiv m i)⟩

end ProtogaLattice.Exec.FqCCS
