import TerminalCountModel
import SpongeAbsorb

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalCounts

open neo_math.field (Fq)
open ClaimRows (lane)
open TerminalClosed (fieldReciprocal)

private abbrev W := akita.requests.Word
private abbrev Fr := weights.counts.Fraction
private abbrev embed := algebraMap F K

private theorem lane_cast (a : U64) : lane a = (a.val : F) := rfl

private theorem reduced {a : U64} {n : ℕ} (h : a.val = n % fieldModulus) :
    a.val < fieldModulus ∧ lane a = (n : F) := by
  refine ⟨h ▸ Nat.mod_lt _ (by decide), Fin.ext ?_⟩
  change a.val % fieldModulus = n % fieldModulus
  rw [h, Nat.mod_mod]

private theorem scalarNew {a out : U64} (h : Fq.new a = .ok out) :
    out.val < fieldModulus ∧ lane out = lane a := reduced (fq_new_value h)

private theorem scalarMul {a b out : U64}
    (h : Fq.Insts.CoreOpsArithMulFqFq.mul a b = .ok out) :
    out.val < fieldModulus ∧ lane out = lane a * lane b := by
  obtain ⟨c,e⟩ := reduced (PoseidonReplay.mul_value _ _ _ h)
  exact ⟨c, e.trans (Nat.cast_mul ..)⟩

private theorem scalarAdd {a b out : U64} (ac : a.val < fieldModulus) (bc : b.val < fieldModulus)
    (h : Fq.Insts.CoreOpsArithAddFqFq.add a b = .ok out) :
    out.val < fieldModulus ∧ lane out = lane a + lane b := by
  obtain ⟨c,e⟩ := reduced (PoseidonReplay.add_value _ _ _ ac bc h)
  exact ⟨c, e.trans (Nat.cast_add ..)⟩

theorem startValue {bound tau b start : U64} (raw : Fq.new bound = .ok b)
    (add : Fq.add_wide tau b = .ok start) :
    start.val < fieldModulus ∧ lane start = lane tau + (bound.val : F) := by
  obtain ⟨c,e⟩ := reduced (SpongeAbsorb.add_wide_value _ _ _ add)
  exact ⟨c, by rw [e, Nat.cast_add, ← lane_cast, ← lane_cast b, (scalarNew raw).2, lane_cast bound]⟩

private def numerator (f : Fr) : K := ⟨lane f.real, lane f.imaginary⟩
private def ratio (f : Fr) : K := numerator f * embed (fieldReciprocal (lane f.denominator))

private theorem scaled (x : K) (d : F) : x * embed d = ⟨x.c0 * d, x.c1 * d⟩ := by
  rw [FieldExtensionRing.mul_eq]
  change K.mul x ⟨d,0⟩ = _
  simp [K.mul]

private theorem added {f g : Fr} {w : W} {d : U64} (h : f.add w d = .ok g) :
    g.denominator.val < fieldModulus ∧ lane g.denominator = lane f.denominator * lane d ∧
    numerator g = numerator f * embed (lane d) + decode w * embed (lane f.denominator) := by
  unfold weights.counts.Fraction.add at h
  obtain ⟨_, xp, h⟩ := returned h
  obtain ⟨_, x, h⟩ := returned h
  obtain ⟨_, xd, h⟩ := returned h
  obtain ⟨_, xsum, h⟩ := returned h
  obtain ⟨_, yp, h⟩ := returned h
  obtain ⟨_, y, h⟩ := returned h
  obtain ⟨_, yd, h⟩ := returned h
  obtain ⟨_, ysum, h⟩ := returned h
  obtain ⟨_, dp, h⟩ := returned h
  cases Result.ok.injEq.mp h
  refine ⟨(scalarMul dp).1, (scalarMul dp).2, ?_⟩
  rw [scaled, scaled, FieldExtensionRing.add_eq]
  unfold numerator K.add
  congr 1
  · rw [(scalarAdd (scalarMul xp).1 (scalarMul xd).1 xsum).2, (scalarMul xp).2,
      (scalarMul xd).2, (scalarNew x).2]
    rfl
  · rw [(scalarAdd (scalarMul yp).1 (scalarMul yd).1 ysum).2, (scalarMul yp).2,
      (scalarMul yd).2, (scalarNew y).2]
    rfl

private theorem reciprocal_mul {E L : Type} [Field E] [Field L] [Algebra E L]
    (x y : E) (a b : L) (hx : x ≠ 0) (hy : y ≠ 0) :
    (a * algebraMap E L y + b * algebraMap E L x) * algebraMap E L (fieldReciprocal (x*y)) =
      a * algebraMap E L (fieldReciprocal x) + b * algebraMap E L (fieldReciprocal y) := by
  simp only [fieldReciprocal, one_div, map_inv₀, map_mul]
  have mx := (map_ne_zero (algebraMap E L)).mpr hx
  have my := (map_ne_zero (algebraMap E L)).mpr hy
  field_simp

private theorem stepped {f g : Fr} {w : W} {d : U64} (h : f.add w d = .ok g)
    (nz : lane g.denominator ≠ 0) :
    lane f.denominator ≠ 0 ∧ lane d ≠ 0 ∧ ratio g = ratio f + decode w * embed (fieldReciprocal (lane d)) := by
  obtain ⟨_, gd, gn⟩ := added h
  rw [gd, mul_ne_zero_iff] at nz
  refine ⟨nz.1, nz.2, ?_⟩
  rw [ratio, ratio, gn, gd]
  exact reciprocal_mul _ _ _ _ nz.1 nz.2


private theorem invExp {E : Type} [Field E] [Fintype E] (x : E) (nz : x ≠ 0) :
    x ^ (Fintype.card E - 2) = fieldReciprocal x := by
  have two : 1 < Fintype.card E := Fintype.one_lt_card
  apply (mul_right_inj' nz).mp
  rw [← pow_succ', show Fintype.card E - 2 + 1 = Fintype.card E - 1 by omega,
    FiniteField.pow_card_sub_one_eq_one _ nz, fieldReciprocal, one_div, mul_inv_cancel₀ nz]

private theorem fractionValue {f : Fr} {out : W} (canonical : f.denominator.val < fieldModulus)
    (h : f.value = .ok (.Ok out)) : lane f.denominator ≠ 0 ∧ decode out = ratio f := by
  unfold weights.counts.Fraction.value at h
  have zero : neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
    unfold neo_math.field.Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q
    rfl
  simp only [zero, bind_ok, p3_field.extension.binomial_extension.BinomialExtensionField.new, massert,
    show 2#usize > 1#usize by decide, ↓reduceIte, coordinate_projection, Aeneas.Std.lift] at h
  split at h
  next _ => cases Result.ok.injEq.mp h
  next nonzero =>
    change f.denominator ≠ 0#u64 at nonzero
    have nz : lane f.denominator ≠ 0 := by
      intro bad
      apply nonzero
      apply UScalar.eq_of_val_eq
      have val := congrArg Fin.val bad
      change f.denominator.val % fieldModulus = 0 at val
      rwa [Nat.mod_eq_of_lt canonical] at val
    obtain ⟨power, raised, h⟩ := returned h
    obtain ⟨inv, convert, h⟩ := returned h
    obtain ⟨x, xr, h⟩ := returned h
    obtain ⟨y, yi, h⟩ := returned h
    cases core.result.Result.Ok.inj (Result.ok.injEq.mp h)
    have exponent : (U128.wrapping_sub (UScalar.cast .U128 neo_math.field.Q) 2#u128).val =
        Fintype.card F - 2 := by
      rw [Production.card_F]
      unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q Verifier.fieldOrder
      decide
    have powerVal := decode_word_pow raised
    change decode power = (embed (lane f.denominator)) ^ _ at powerVal
    rw [exponent, ← map_pow, invExp _ nz] at powerVal
    have invVal : lane inv = fieldReciprocal (lane f.denominator) :=
      (scalarNew convert).2.trans (congrArg K.c0 powerVal)
    refine ⟨nz, ?_⟩
    rw [ratio, scaled]
    change K.mk (lane x) (lane y) = _
    rw [(scalarMul xr).2, (scalarMul yi).2, invVal]
    rfl

private def series (d : F) (ws : List W) : K :=
  match ws with
  | [] => 0
  | x :: xs => decode x * embed (fieldReciprocal d) + series (d-1) xs

private def noPole (d : F) (n : ℕ) := ∀ v < n, d - (v : F) ≠ 0

private theorem poleCons {d : F} {n : ℕ} (head : d ≠ 0) (tail : noPole (d-1) n) :
    noPole d (n+1) := by
  intro v inside
  cases v with
  | zero => simpa using head
  | succ v =>
    have e : d - ((v+1 : ℕ) : F) = d-1-v := by rw [Nat.cast_add, Nat.cast_one]; ring
    rw [e]
    exact tail v (by omega)

private theorem lookupLoop (ws : Slice W) (f : Fr) (d : U64) (i : Usize) (g : Fr)
    (fc : f.denominator.val < fieldModulus) (dc : d.val < fieldModulus)
    (h : weights.counts.lookup_loop ws f d i = .ok g) :
    g.denominator.val < fieldModulus ∧ (lane g.denominator ≠ 0 →
      lane f.denominator ≠ 0 ∧ noPole (lane d) (ws.val.drop i.val).length ∧
      ratio g = ratio f + series (lane d) (ws.val.drop i.val)) := by
  unfold weights.counts.lookup_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold weights.counts.lookup_loop.body at body
  dsimp only at body
  split at body
  next inside =>
    change i.val < ws.val.length at inside
    obtain ⟨x, read, body⟩ := returned body
    obtain ⟨next, add, body⟩ := returned body
    simp only [lift, bind_ok] at body
    obtain ⟨neg, minus, body⟩ := returned body
    obtain ⟨delta, advance, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have step := sliceNextIndex ws i inside
    have decreasing : ws.val.length - (i.wrapping_add 1#usize).val < ws.val.length - i.val := by omega
    have sc := scalarAdd dc (scalarNew minus).1 advance
    have negOne : lane (U64.wrapping_sub neo_math.field.Q 1#u64) = (-1 : F) := by
      unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q
      decide
    have deltaVal : lane delta = lane d - 1 := by rw [sc.2, (scalarNew minus).2, negOne, sub_eq_add_neg]
    have ix := Slice.index_usize_spec ws i inside
    rw [read, WP.spec_ok] at ix
    obtain ⟨gc, ih⟩ := lookupLoop ws next delta _ g (added add).1 sc.1 tail
    refine ⟨gc, fun nz => ?_⟩
    obtain ⟨nn, poles, eq⟩ := ih nz
    obtain ⟨old, head, update⟩ := stepped add nn
    rw [step, deltaVal] at poles eq
    rw [List.drop_eq_getElem_cons inside, List.length_cons, series, ← ix]
    exact ⟨old, poleCons head poles, by rw [eq, update, add_assoc]⟩
  next done =>
    change ¬ i.val < ws.val.length at done
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simpa [List.drop_eq_nil_of_le (Nat.le_of_not_lt done), series, noPole] using fc
termination_by ws.val.length - i.val
decreasing_by exact decreasing

private theorem seriesSum (d : F) (ws : List W) :
    series d ws = ∑ v ∈ Finset.range ws.length, ((ws[v]?).map decode).getD 0 *
      embed (fieldReciprocal (d - (v : F))) := by
  induction ws generalizing d with
  | nil => simp [series]
  | cons x xs ih =>
    rw [List.length_cons, Finset.sum_range_succ', series, ih, add_comm]
    simp only [Nat.cast_zero, sub_zero, List.getElem?_cons_zero, Option.map_some, Option.getD_some,
      List.getElem?_cons_succ, add_left_inj]
    apply Finset.sum_congr rfl
    intro j _
    rw [Nat.cast_add, Nat.cast_one, show d - (j + 1) = d - 1 - j by ring]

theorem lookup {ws : Slice W} {start : U64} {out : W} (canonical : start.val < fieldModulus)
    (h : weights.counts.lookup ws start = .ok (.Ok out)) :
    decode out = ∑ v ∈ Finset.range ws.val.length, ((ws.val[v]?).map decode).getD 0 *
      embed (fieldReciprocal (lane start - (v : F))) ∧ noPole (lane start) ws.val.length := by
  unfold weights.counts.lookup at h
  have zero : Fq.new 0#u64 = .ok 0#u64 := by unfold Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q; rfl
  have one : Fq.new 1#u64 = .ok 1#u64 := by unfold Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q; rfl
  simp only [zero, one, bind_ok] at h
  obtain ⟨f, run, result⟩ := returned h
  obtain ⟨fc, checked⟩ := lookupLoop _ _ _ _ _ (by decide) canonical run
  obtain ⟨nz, finalValue⟩ := fractionValue fc result
  obtain ⟨_, ps, eq⟩ := checked nz
  have init : ratio { real := 0#u64, imaginary := 0#u64, denominator := 1#u64 } = 0 := by
    change (0 : K) * _ = _
    exact zero_mul _
  rw [show (0#usize).val = 0 by rfl, List.drop_zero] at eq ps
  exact ⟨by rw [finalValue, eq, init, zero_add, seriesSum], ps⟩

open Lean Elab Command in
run_cmd do
  let proofs := [``startValue, ``lookup]
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  for proof in proofs do
    let axioms ← liftCoreM <| collectAxioms proof
    let extra := axioms.toList.filter (!allowed.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {proof}: {extra}"

end Nightstream.TerminalCounts
