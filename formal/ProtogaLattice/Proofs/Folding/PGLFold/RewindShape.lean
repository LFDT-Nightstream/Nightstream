import ProtogaLattice.Proofs.Folding.PGLFold.Extract

/-!
# The rewinding bounds use no inverse

Paper: Appendix D.4, steps 2–7 and the norm bounds (lines 1255–1333) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; ERR-PGL-009.

The extracted openings `w̄_i = z_i⁻¹ (w(c) − w(c[i ↦ c'_i]))` involve inverses of the gaps
`z_i = c_i − c'_i`, whose norms nothing bounds. Every bound of `Proofs.Folding.SlackFold.Extract`,
`Proofs.Folding.Boot.Extract` and `Proofs.Folding.PGLFold.Extract` is on a vector multiplied by a product of
gaps, which clears the inverses:

* `s w̄_i = (∏_{l ≠ i} z_l)(w(c) − w(c[i ↦ c'_i]))` with `s = ∏_l z_l`
  (`rewindSlack_smul_rewindOpening`);
* the binding break at an output `w''` for the tuple `c''` is
  `s (w'' − w(c)) + ∑_i (c_i − c''_i)(∏_{l ≠ i} z_l)(w(c) − w(c[i ↦ c'_i]))`
  (`rewindCollision_eq_sum`), a combination of accepted outputs whose coefficients are products
  of challenges and gaps. With `‖z‖_op ≤ 2T`, `‖c_i − c''_i‖_op ≤ 2T` and outputs of norm at most
  `γ`, its `k + 1` terms are each at most `(2T)^k (2γ)`, which is `rewindCollision_spec`'s
  `2(k + 1)(2T)^k γ`.
-/

namespace ProtogaLattice.Protocols

open Finset

variable {R : Type*} [CommRing R] {m k : ℕ}

/-- The slack clears the inverse of each gap: `s w̄_i = (∏_{l ≠ i} z_l)(w(c) − w(c[i ↦ c'_i]))`. -/
theorem rewindSlack_smul_rewindOpening {w : (Fin k → R) → Fin m → R} {c c' : Fin k → R}
    (hz : ∀ j, IsUnit (c j - c' j)) (i : Fin k) :
    rewindSlack c c' • rewindOpening w c c' i =
      (∏ l ∈ univ.erase i, (c l - c' l)) • (w c - w (Function.update c i (c' i))) := by
  rw [rewindSlack, ← mul_prod_erase univ (fun l => c l - c' l) (mem_univ i), mul_comm, mul_smul,
    smul_rewindOpening (hz i)]

/-- The binding break as a combination of accepted outputs: `s (w'' − w̄_0 − ∑_i c''_i w̄_i)` is
`s (w'' − w(c)) + ∑_i (c_i − c''_i)(∏_{l ≠ i} z_l)(w(c) − w(c[i ↦ c'_i]))`. No inverse appears
on the right. -/
theorem rewindCollision_eq_sum {w : (Fin k → R) → Fin m → R} {c c' : Fin k → R}
    (hz : ∀ j, IsUnit (c j - c' j)) (c'' : Fin k → R) (w'' : Fin m → R) :
    rewindCollision w c c' c'' w'' = rewindSlack c c' • (w'' - w c) +
      ∑ i, (c i - c'' i) • ((∏ l ∈ univ.erase i, (c l - c' l)) •
        (w c - w (Function.update c i (c' i)))) := by
  have hv : w'' - (rewindExtract w c c' 0 + ∑ j, c'' j • rewindExtract w c c' j.succ) =
      (w'' - w c) + ∑ j, (c j - c'' j) • rewindOpening w c c' j := by
    show w'' - (w c - ∑ j, c j • rewindOpening w c c' j + ∑ j, c'' j • rewindOpening w c c' j) = _
    simp only [sub_smul, sum_sub_distrib]
    abel
  rw [rewindCollision, hv, smul_add, Finset.smul_sum]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [smul_comm, rewindSlack_smul_rewindOpening hz i]

end ProtogaLattice.Protocols
