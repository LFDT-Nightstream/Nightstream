import ProtogaLattice.Implementation.FPrime.TwoSlot.AccVerifier
import tests.Meta.AxiomAudit

/-!
# The compiled accumulation verifier's circuit at variant R's sizes

Decision record: `paper/decisions/DR-041-refresh-certificate.md`. Roadmap of variant R, unit U5a.
`Exec.Circuit.accVerifierFC` counted at variant R's parameters: `2^26` equations (`m = 26`),
8 public inputs, positions of 25 bits, `2^7` claims, one old accumulator, 132 shift queries,
`ρ = 8`, both trees of arity 3 with digests of 4 elements and height 16, 65 fresh words a leaf of
the fresh tree, one element of the challenge field a leaf of an accumulator's tree, and rounds of
degree 34 in the first sum-check. Every number is closed arithmetic on the counts: no circuit is
unfolded.

* `RSizes`: the sizes of a compiled step of variant R.
* `rTranscriptCalls`, `rVerifyCalls`: the transcript calls the permutation 774 times and the
  verifier 5,922 times.
* `rQuery`: one shift query is 6,396 columns and 6,439 rows.
* `rArith`: the tables and the decision's formulas are 93,322 columns.
* `rAccVerifierColumns`, `rAccVerifierRows`, `rAccVerifier_sized`: the verifier is 1,053,694
  columns and 1,059,742 rows.
* `rRefresh_fits`: with the 285,568 columns of the refresh step circuit of
  `Claims.TwoAccumulator.refresh_step_size_nine` the total is 1,339,262, below the capacity
  1,636,801 by 297,539.
-/

namespace ProtogaLattice.Tests.AccVerifierCount

open ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.Duplex ProtogaLattice.Exec
  ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.HashAccumulation

local notation "Q" => ProtogaLattice.Params.v1Modulus

variable {r k s : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 26 8 k 25 7 1 s 132 8)

/-- The sizes of a compiled step of variant R: both trees of arity 3 with digests of 4 elements
and height 16, 65 fresh words a leaf of the fresh tree, one element of the challenge field a leaf
of an accumulator's tree, and rounds of degree 34 in the first sum-check. -/
structure RSizes : Prop where
  freshArity : Z.fresh.arity = 3
  freshWidth : Z.fresh.width = 65
  freshDigestLen : Z.fresh.digest = 4
  accArity : Z.acc.arity = 3
  accWidth : Z.acc.width = 4
  accDigestLen : Z.acc.digest = 4
  freshHeight : Z.freshHeight = 16
  accHeight : Z.accHeight = 16
  roundDegree : Z.step.roundDegree = 34

variable {Z}

theorem hashCalls_twelve (n d : ℕ) : hashCalls 12 n d = (n - 1) / 12 + (d + 11) / 12 :=
  hashCalls_eq (by norm_num) n d

/-- The mid squeeze of variant R is not empty. -/
theorem rMid_pos : 0 < Z.midSize := by
  rw [CompiledStep.midSize]
  omega

/-- The transcript of variant R calls the permutation 774 times. -/
theorem rTranscriptCalls (h : RSizes Z) : Z.transcriptCalls 12 = 774 := by
  simp only [CompiledStep.transcriptCalls, CompiledStep.headAbsorb, CompiledStep.headSize,
    CompiledStep.midSize, pairCalls, h.freshWidth, h.freshDigestLen, h.accWidth, h.accDigestLen,
    h.roundDegree]

/-- A path of the fresh tree of variant R is 22 permutation calls and a path of an accumulator's
tree 17. -/
theorem rPathCalls (h : RSizes Z) :
    Z.fresh.pathCalls 12 Z.freshHeight = 22 ∧ Z.acc.pathCalls 12 Z.accHeight = 17 := by
  simp only [SpongeTree.pathCalls, hashCalls_twelve, h.freshArity, h.freshWidth, h.freshDigestLen,
    h.accArity, h.accWidth, h.accDigestLen, h.freshHeight, h.accHeight]
  norm_num

/-- The compiled verifier of variant R calls the permutation 5,922 times. -/
theorem rVerifyCalls (h : RSizes Z) : Z.verifyCalls 12 = 5922 := by
  rw [CompiledStep.verifyCalls, rTranscriptCalls h, (rPathCalls h).1, (rPathCalls h).2]

/-- One shift query of variant R: 6,396 columns and 6,439 rows. -/
theorem rQuery (h : RSizes Z) : accQueryColumns Z = 6396 ∧ accQueryRows Z = 6439 := by
  rw [accQueryColumns, accQueryRows, (rPathCalls h).1, (rPathCalls h).2, h.freshArity,
    h.freshDigestLen, h.accArity, h.accDigestLen, h.freshHeight, h.accHeight]
  norm_num

/-- The tables of `eq` and the decision's formulas of variant R: 93,322 columns, 6,246 products
in the challenge field and 12,400 products with an element of the base field. -/
theorem rArith (h : RSizes Z) :
    accArithColumns Z = 93322 ∧ 93322 = 7 * 6246 + 4 * 12400 := by
  simp only [accArithColumns, accChecksCost, h.freshWidth, h.roundDegree]
  norm_num

/-- **The verifier's circuit of variant R has 1,053,694 columns.** -/
theorem rAccVerifierColumns (h : RSizes Z) : accVerifierColumns Z = 1053694 := by
  rw [accVerifierColumns, rTranscriptCalls h, (rQuery h).1, (rArith h).1]

/-- **The verifier's circuit of variant R has 1,059,742 rows.** -/
theorem rAccVerifierRows (h : RSizes Z) : accVerifierRows Z = 1059742 := by
  rw [accVerifierRows, rTranscriptCalls h, (rQuery h).2, (rArith h).1]

/-- Both trees' arities at variant R are positive and at most half of `q`. -/
theorem rArities (h : RSizes Z) : AccArities Z := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [h.freshArity, h.accArity, Q_val] <;> norm_num

/-- **The compiled accumulation verifier at variant R's sizes**: 1,053,694 columns and 1,059,742
rows, from any start and for any input forms. -/
theorem rAccVerifier_sized (h : RSizes Z) (η₀ : Fq4 Q r) (I : AccVerifierIn Z) :
    (accVerifierFC (rArities h) η₀ I).Sized 1053694 1059742 :=
  (accVerifierFC_sized (rArities h) η₀ I h.accWidth rMid_pos).congr (rAccVerifierColumns h)
    (rAccVerifierRows h)

/-- **The refresh circuit of variant R fits its key.** The verifier's 1,053,694 columns with the
285,568 of the refresh step circuit with 9 children are 1,339,262, below the capacity 1,636,801
by 297,539. -/
theorem rRefresh_fits (h : RSizes Z) :
    285568 + accVerifierColumns Z = 1339262 ∧
      285568 + accVerifierColumns Z + 297539 = 1636801 := by
  rw [rAccVerifierColumns h]
  norm_num

end ProtogaLattice.Tests.AccVerifierCount

#audit_axioms ProtogaLattice.Exec.Circuit.FormalCircuit.Sized.atStart
#audit_axioms ProtogaLattice.Exec.Circuit.KExpr.length_roundChecks
#audit_axioms ProtogaLattice.Exec.Circuit.KExpr.cost_sumE
#audit_axioms ProtogaLattice.Exec.Circuit.KExpr.cost_sumE_ofFn
#audit_axioms ProtogaLattice.Exec.Circuit.KExpr.cost_prodE
#audit_axioms ProtogaLattice.Exec.Circuit.KExpr.cost_prodE_ofFn
#audit_axioms ProtogaLattice.Exec.Circuit.KExpr.cost_hornerE
#audit_axioms ProtogaLattice.Exec.Circuit.KExpr.cost_roundChecks
#audit_axioms ProtogaLattice.Exec.Circuit.KExpr.compile_sized
#audit_axioms ProtogaLattice.Exec.Circuit.diffsFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.diffsFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.zerosFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.eqTabFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.eqTabFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.accQueryFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.cost_eqValE
#audit_axioms ProtogaLattice.Exec.Circuit.accChecks_cost
#audit_axioms ProtogaLattice.Exec.Circuit.accChecks_length
#audit_axioms ProtogaLattice.Exec.Circuit.length_kVecForms
#audit_axioms ProtogaLattice.Exec.Circuit.AccClaimForms.length_enc
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.length_encStatement
#audit_axioms ProtogaLattice.Exec.Circuit.costs_roundOpsOf
#audit_axioms ProtogaLattice.Exec.Circuit.AccVerifierIn.calls_ops
#audit_axioms ProtogaLattice.Exec.Circuit.accPreFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.accPreFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.accVerifierFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.accVerifierColumns_eq
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.hashCalls_twelve
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rMid_pos
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rTranscriptCalls
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rPathCalls
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rVerifyCalls
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rQuery
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rArith
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rAccVerifierColumns
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rAccVerifierRows
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rArities
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rAccVerifier_sized
#audit_axioms ProtogaLattice.Tests.AccVerifierCount.rRefresh_fits
