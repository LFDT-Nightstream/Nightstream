import ProtogaLattice.Proofs.Compression.Argument.LaneSender
import ProtogaLattice.Proofs.Compression.Transcript.Substitution
import ProtogaLattice.Proofs.Folding.Lane.Sumcheck

/-!
# Reusing the lane prover for the kind-15 fresh sum-check

The low bits select the coefficient within a ring element. With this indexing,
the fresh tables give exactly the fresh terms of DR-030's lane polynomial.
The accumulator term vanishes identically at zero slack and zero witness, so
the two provers agree even on prefixes that no transcript will reach.
-/

namespace ProtogaLattice.Exec.TableRounds

theorem toMv_columns {K : Type} [Field K] {k : ℕ} (n : ℕ) (T : Fin k → ℕ → K) (e : TExpr K k) :
    (TExpr.toV (columns n T) e).toMv =
      MvPolynomial.aeval (fun j => VPoly.tabPoly (fun y => T j (binEquiv n y))) (polynomial e) := by
  induction e <;> simp_all [TExpr.toV, polynomial, columns]
  apply congrArg VPoly.tabPoly
  funext y
  simp [cubeGet]

end ProtogaLattice.Exec.TableRounds

namespace ProtogaLattice.Protocols

open ProtogaLattice.Math

/-- No constraint on the accumulator weights or on the low-bit challenge is needed. -/
theorem laneAccPoly_zero {q : ℕ} [Fact q.Prime] {R : Type*} [CommRing R] [Algebra (ZMod q) R]
    {D : ℕ} {cr : CoeffRep q R D} {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
    (bE : Module.Basis (Fin ν) (ZMod q) E) (rt : RingTwist cr) {ℓ₀ ℓ₁ ℓz m s M : ℕ}
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (lay : Layout q ℓz m D) (ctw : CtTwist E D)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (ω : Fin ((s + 1) * ν) → R) (βlo : Fin ℓ₀ → E) :
    laneAccPoly bE rt pos lay ctw idx cs r ω βlo 0 0 = 0 := by
  simp [laneAccPoly, mle, cfVec, laneAccV, laneRowVal_zero, ctAt_eq_sum]

end ProtogaLattice.Protocols

namespace ProtogaLattice.Exec.Compress.Lane.FreshRounds

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Relations ProtogaLattice.RoK
open IVC.Lane.CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => ProtogaLattice.Params.v1Modulus

variable {ℓ₀ ℓ₁ ℓz s : ℕ}

theorem witnessCell_binEquiv {p : ℕ} [Fact p.Prime]
    (w : Fin (2 ^ ℓ₁) → NegaQ p (2 ^ ℓ₀)) (y : Fin (ℓ₀ + ℓ₁) → Bool) :
    witnessCell w (binEquiv _ y) =
      freshCf (negaCoeffRep p (2 ^ ℓ₀)) (binEquiv ℓ₀) (binEquiv ℓ₁) w y := by
  let j := binEquiv ℓ₁ fun k => y (Fin.natAdd ℓ₀ k)
  let i := binEquiv ℓ₀ fun k => y (Fin.castAdd ℓ₁ k)
  have index : (binEquiv _ y : ℕ) = 2 ^ ℓ₀ * j.val + i.val := by
    unfold j i
    rw [val_binEquiv, val_binEquiv, val_binEquiv, Fin.sum_univ_add, add_comm, Finset.mul_sum]
    simp [pow_add, mul_ite]
  rw [index, witnessCell_block w j i.isLt, cells_eq_coeff _ i.isLt]
  rfl

variable (cs : FieldCCS Base (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
  (x : (Fin ℓz → Bool) → Base) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
  (b : ℕ) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)

theorem toSpec_fresh :
    (TExpr.prover (TableRounds.columns _ (freshTables cs P x L w α))
      (expression cs.terms b γ)).toSpec =
    honest (ncQ b α 1 (fun _ : Fin 1 =>
      freshCf (negaCoeffRep q (2 ^ ℓ₀)) (binEquiv ℓ₀) (binEquiv ℓ₁) w) +
      MvPolynomial.C γ * (eqPoly α * (cs.inst P x).poly (freshZ L w))) := by
  rw [TExpr.toSpec_prover, toSpec_prover, TableRounds.toMv_columns, expression_eq]
  apply congrArg honest
  simp only [freshComb, ncComb, combPoly, map_mul, map_add, map_prod, map_sub,
    MvPolynomial.aeval_X, MvPolynomial.aeval_C, map_list_sum, map_list_prod, List.map_map,
    Function.comp_def, freshTables, Fin.cases_zero, Fin.cases_succ, eqAt_binEquiv,
    witnessCell_binEquiv, freshRow_binEquiv, tabPoly_algebraMap, ncQ, ncPoly,
    Fin.sum_univ_one, one_pow, map_one, one_mul, FieldCCS.poly]
  rw [show (fun y => eqVal (cube y) α) = eqTab α from rfl, tabPoly_eqTab,
    mul_add, mul_left_comm (MvPolynomial.C γ) (eqPoly α)]
  rfl

/-- Equality of the two online provers before choosing any round challenges. -/
theorem laneScC_fresh (layout : LaneLayoutC ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (C : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (pub : Fin (C.w + C.w) → Fin q)
    (Lin : AccLin (RqC q (2 ^ ℓ₀)) E (ℓ₀ + ℓ₁) ((s + 1) * 2)) (hu : Lin.u = 0)
    (wf : Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀)) (βlo : Fin ℓ₀ → E) :
    (laneScC b layout (binEquiv ℓ₀) C pub Lin 0 wf α βlo γ).run.toSpec =
      (TExpr.prover (TableRounds.columns (ℓ₀ + ℓ₁)
        (freshTables C.toSpec C.pubSet (C.pubVals pub) layout.span (fun j => RqC.toRq (wf j)) α))
        (expression C.toSpec.terms b γ)).toSpec := by
  rw [toSpec_laneScC, toSpec_fresh, laneQ]
  simp only [toRqLin, hu, Pi.zero_apply, RqC.toRq_zero]
  rw [show (fun _ : Fin (2 ^ ℓ₁) => (0 : NegaQ q (2 ^ ℓ₀))) = 0 from rfl,
    laneAccPoly_zero, mul_zero, add_zero]
  rfl

end ProtogaLattice.Exec.Compress.Lane.FreshRounds

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse

open Circuit Compress Compress.Lane CompressedTranscript
attribute [local instance] fact_nonSquare_v1
local notation "q" => Params.v1Modulus

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block q 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (runs : Runs (v1Runs h8 seed B spans)) (wf : Fin k → Fin (2^19) → RqC q 64)

abbrev Strategies :=
  ∀ c : Fin k, LaneRounds.Strategy (κ := 17) (t := 1) (r := 2) (X c).dk.cs (X c).b
    (X c).lay (X c).idx (X c).bits

local notation "initial" => (laneInitState : LaneRunState q 2 64 17 6 19 4 3 1 (2^19))

/-- Start the ordinary lane prover at the initial accumulator with a zero low-bit challenge,
as in `crates/protogalattice/src/folding/prove.rs` (`on_fresh` and its callers). -/
def change (S : Strategies h8 seed B spans) :
    Online.FreshChange (reference h8 seed B spans runs wf) := fun c α γ =>
  let sender := S c (runs c).fresh.2 (initial).acc (initial).w (wf c) α 0 γ
  ⟨sender.toSumcheckBox, by
    have eq := FreshRounds.laneScC_fresh (X c).b α γ (X c).lay (X c).dk.cs (runs c).fresh.2
      (laneToLinC (binEquiv 6) (X c).bits (initial).acc) rfl (wf c) 0
    have same : sender.run.toSpec = (reference h8 seed B spans runs wf c α γ).toSpec :=
      sender.toSpec.trans eq
    exact fun i past => congrFun (congrFun same i) past⟩

theorem wire_eq (S : Strategies h8 seed B spans) (c : Fin k) (d : FreshDraws) :
    Online.freshWire (fun α γ => (change h8 seed B spans runs wf S c α γ).run) d =
      laneFresh h8 seed B spans runs c (wf c) d := by
  rw [← reference_wire, Online.freshWire, Online.freshWire, Online.wire_eq]

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.LaneReuse
