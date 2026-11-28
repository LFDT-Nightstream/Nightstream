import AkitaOpeningRequests
import NightstreamFPrime.Spec.Compression.Production

open Aeneas Aeneas.Std nightstream
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust (decodeNative)
open scoped NightstreamFPrime.Spec.Compression.Production

namespace Nightstream.ClaimedSumModel

open Verifier

private abbrev Coord := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize

def atDraw {n : ℕ} (xs : List Coord) (size : xs.length = n) (i : Fin n) : K :=
  decodeNative (xs[i.val]'(size.symm ▸ i.isLt))

theorem orderedDraws {n : ℕ} (xs : List Coord) (size : xs.length = n) :
    List.ofFn (atDraw xs size) = xs.map decodeNative := by
  subst n
  exact List.ofFn_getElem_eq_map xs decodeNative

noncomputable def challenges {n span : ℕ} (ch : ns_compress.weights.Challenges)
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = span)
    (freshXi : K := 0) (freshLam : K := 0) :
    RingDraw K × LookupDraw K 4 (n + 1) span :=
  ((decodeNative ch.mu, decodeNative ch.omega, decodeNative ch.delta, decodeNative ch.gamma),
    atDraw ch.psi.val ch.psi.property, (Fin.snoc (atDraw ch.xi.val xi) freshXi, Fin.snoc (atDraw ch.lambda.val lam) freshLam),
    atDraw ch.beta.val beta)

theorem challenges_in_order {n span : ℕ} (ch : ns_compress.weights.Challenges)
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = span)
    (freshXi freshLam : K) :
    let ds := challenges ch xi lam beta freshXi freshLam
    ds.1 = (decodeNative ch.mu, decodeNative ch.omega, decodeNative ch.delta, decodeNative ch.gamma) ∧
    List.ofFn ds.2.1 = ch.psi.val.map decodeNative ∧
    List.ofFn (fun i : Fin n => ds.2.2.1.1 i.castSucc) = ch.xi.val.map decodeNative ∧
    List.ofFn (fun i : Fin n => ds.2.2.1.2 i.castSucc) = ch.lambda.val.map decodeNative ∧
    List.ofFn ds.2.2.2 = ch.beta.val.map decodeNative := by
  simp only [challenges, Fin.snoc_castSucc]
  exact ⟨trivial, orderedDraws _ _, orderedDraws _ _, orderedDraws _ _, orderedDraws _ _⟩

noncomputable def rowTarget (v : ClaimValues F K) (matrices publicCells : ℕ) (ω δ γ : K) : K :=
  Algebra.claimTarget 64 (18 + 1 + matrices) publicCells
    (fun e => if e < 18 then fun l => algebraMap F K (v.commitment e l)
      else if e = 18 then v.evalK else v.evalA (e - 18 - 1))
    (fun y => algebraMap F K (v.publicInput y)) ω δ γ

noncomputable def padded (v : ClaimValues F K) (matrices publicCells : ℕ) : ClaimValues F K where
  commitment e l := if e < 18 ∧ l < 64 then v.commitment e l else 0
  publicInput y := if y < publicCells then v.publicInput y else 0
  point := v.point
  evalK l := if l < 64 then v.evalK l else 0
  evalA m l := if m < matrices ∧ l < 64 then v.evalA m l else 0

theorem rowTarget_padded (v : ClaimValues F K) (matrices publicCells : ℕ) (ω δ γ : K) :
    rowTarget (padded v matrices publicCells) matrices publicCells ω δ γ =
      rowTarget v matrices publicCells ω δ γ := by
  unfold rowTarget Algebra.claimTarget
  apply congrArg₂ (· + ·)
  · apply Finset.sum_congr rfl
    intro e he
    apply congrArg (_ * ·)
    apply Finset.sum_congr rfl
    intro l hl
    have lane := Finset.mem_range.mp hl
    have equation := Finset.mem_range.mp he
    by_cases row : e < 18
    · simp [row, padded, lane]
    · by_cases ev : e = 18
      · simp [ev, padded, lane]
      · have matrix : e - 18 - 1 < matrices := by omega
        simp [row, ev, padded, matrix, lane]
  · apply congrArg (_ * ·)
    apply Finset.sum_congr rfl
    intro y hy
    simp [padded, Finset.mem_range.mp hy]

theorem assembly {n : ℕ} (key : ℕ → ℕ → ℕ → F) (matrices : Fin (n + 1) → Matrices F)
    (depths : Fin n → ℕ) (layout : Production.Layout (n + 1))
    (v : Fin (n + 1) → ClaimValues F K) (ch : ns_compress.weights.Challenges)
    (xi : ch.xi.val.length = n) (lam : ch.lambda.val.length = n) (beta : ch.beta.val.length = layout.spanVars)
    (freshXi : K := 0) (freshLam : K := 0) :
    claimedSum (Production.params key matrices depths layout) v (challenges ch xi lam beta freshXi freshLam) =
      (∑ i : Fin (n + 1), decodeNative ch.mu ^ i.val * rowTarget (v i) 4 320
        (decodeNative ch.omega) (decodeNative ch.delta) (decodeNative ch.gamma)) +
      (ch.psi.val.map decodeNative).sum * (ch.xi.val.map decodeNative).sum := by
  have sumDraws {m : ℕ} (xs : List Coord) (size : xs.length = m) :
      (∑ i : Fin m, atDraw xs size i) = (xs.map decodeNative).sum :=
    List.sum_ofFn.symm.trans (congrArg List.sum (orderedDraws xs size))
  have lookup : (∑ i : Fin (n + 1), (if i.val < n then (1 : K) else 0) *
        Fin.snoc (α := fun _ => K) (atDraw ch.xi.val xi) freshXi i) = (ch.xi.val.map decodeNative).sum := by
    rw [Fin.sum_univ_castSucc]
    simpa only [Fin.val_castSucc, Fin.is_lt, ite_true, one_mul, Fin.snoc_castSucc,
      Fin.val_last, lt_self_iff_false, ite_false, zero_mul, add_zero] using sumDraws ch.xi.val xi
  rw [← sumDraws ch.psi.val ch.psi.property, ← lookup]
  unfold claimedSum
  congr 1
  apply congrArg (_ * ·)
  apply Finset.sum_congr rfl
  intro c _
  change (if decide (c.val < n) = true then (1 : K) else 0) * _ = _
  simp only [decide_eq_true_eq]
  rfl

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for thm in [``challenges_in_order, ``assembly] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter (!allowed.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"

end Nightstream.ClaimedSumModel
