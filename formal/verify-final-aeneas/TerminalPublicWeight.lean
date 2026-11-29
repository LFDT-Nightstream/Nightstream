import AkitaOpeningRequests

open Aeneas Aeneas.Std Result ControlFlow Error nightstream ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalPublicWeight

private def term (xs : List K) (γ : K) (j : ℕ) : K := Lib.eqAt xs j * γ ^ j

private theorem term_pair (x : K) (xs : List K) (γ : K) (j : ℕ) :
    term (x :: xs) γ (2 * j) = (1 - x) * term xs (γ * γ) j ∧
    term (x :: xs) γ (2 * j + 1) = (x * γ) * term xs (γ * γ) j := by
  simp only [term, Lib.eqAt, show 2 * j % 2 = 0 by omega, show (2 * j + 1) % 2 = 1 by omega,
    show 2 * j / 2 = j by omega, show (2 * j + 1) / 2 = j by omega, ite_true,
    show ¬ (0 : ℕ) = 1 by decide, ite_false, pow_succ, pow_mul]
  constructor <;> ring

private theorem sum_pairs (x : K) (xs : List K) (γ : K) (n : ℕ) :
    ∑ j ∈ Finset.range (2 * n), term (x :: xs) γ j =
      (1 - x + x * γ) * ∑ j ∈ Finset.range n, term xs (γ * γ) j := by
  rw [Algebra.sum_range_double, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [(term_pair x xs γ j).1, (term_pair x xs γ j).2, add_mul]

private abbrev Word := akita.requests.Word
private abbrev Coord := p3_field.extension.binomial_extension.BinomialExtensionField
  neo_math.field.Fq neo_math.field.Fq 2#usize

open CompressionTrace

private theorem read {α : Type} {s : Slice α} {i : Usize} {v : α}
    (h : s.index_usize i = .ok v) : s.val[i.val]? = some v := by
  unfold Slice.index_usize at h
  cases hx : s.val[i.val]? <;> simp_all

private theorem even_case (x : K) (xs : List K) (γ : K) (n : ℕ) :
    let acc := ∑ j ∈ Finset.range n, term xs (γ * γ) j
    let next := term xs (γ * γ) n
    let w := 1 - x + x * γ
    (w * acc, (1 - x) * next) =
      (∑ j ∈ Finset.range (2*n), term (x :: xs) γ j, term (x :: xs) γ (2*n)) := by
  simp only [sum_pairs, (term_pair x xs γ n).1]

private theorem odd_case (x : K) (xs : List K) (γ : K) (n : ℕ) :
    let acc := ∑ j ∈ Finset.range n, term xs (γ * γ) j
    let next := term xs (γ * γ) n
    let w := 1 - x + x * γ
    (w * acc + (1-x) * next, x * γ * next) =
      (∑ j ∈ Finset.range (2*n+1), term (x :: xs) γ j, term (x :: xs) γ (2*n+1)) := by
  simp only [Finset.sum_range_succ, sum_pairs, (term_pair x xs γ n).1, (term_pair x xs γ n).2]
private theorem prefix_result {point : Slice Coord} {i n : Usize} {γ lo next : Word}
    (ok : weights.public.prefix point i n γ = .ok (lo,next)) :
    let xs := (point.val.drop i.val).map decodeNative
    (decode lo, decode next) = (∑ j ∈ Finset.range n.val, term xs (decode γ) j, term xs (decode γ) n.val) := by
  rw [weights.public.prefix.eq_1] at ok
  split at ok
  next done =>
    have hi : i.val = point.val.length := congrArg UScalar.val done
    cases v : n.val with
    | zero =>
      simp only [v] at ok
      cases Result.ok.injEq.mp ok
      simp [hi, term, Lib.eqAt]
      exact ⟨rfl, rfl⟩
    | succ k =>
      cases k with
      | zero =>
        simp only [v] at ok
        cases Result.ok.injEq.mp ok
        simp [hi, term, Lib.eqAt]
        rfl
      | succ k => simp [v] at ok
  next _ =>
    obtain ⟨native, ix, ok⟩ := returned ok
    simp only [coordinate_projection, lift, bind_ok] at ok
    obtain ⟨z, hz, ok⟩ := returned ok
    obtain ⟨o, ho, ok⟩ := returned ok
    obtain ⟨q, hq, ok⟩ := returned ok
    obtain ⟨sq, hs, ok⟩ := returned ok
    obtain ⟨⟨below, atN⟩, recd, ok⟩ := returned ok
    obtain ⟨s, add, ok⟩ := returned ok
    obtain ⟨pairs, mul, ok⟩ := returned ok
    obtain ⟨r, hr, ok⟩ := returned ok
    have qval := UScalar.div_spec n (y := 2#usize) (by decide)
    obtain ⟨q', hq', vq⟩ := qval
    rw [hq] at hq'
    cases Result.ok.injEq.mp hq'
    change q.val = n.val / 2 at vq
    have rv := UScalar.rem_spec n (y := 2#usize) (by decide)
    rw [hr, WP.spec_ok] at rv
    change r.val = n.val % 2 at rv
    have get := read ix
    obtain ⟨room, valx⟩ := List.getElem?_eq_some_iff.mp get
    have adv := sliceNextIndex point i room
    have dec : point.val.length - (i.wrapping_add 1#usize).val < point.val.length - i.val := by omega
    have ih := prefix_result recd
    simp only [adv, decode_word_mul hs] at ih
    have hb := congrArg Prod.fst ih
    have he := congrArg Prod.snd ih
    dsimp only at hb he
    let xs := (point.val.drop (i.val + 1)).map decodeNative
    change (decode lo, decode next) = _
    rw [List.drop_eq_getElem_cons room, List.map_cons, valx]
    have hx : decode (coordinateWord native) = decodeNative native := rfl
    split at ok
    next odd =>
      obtain ⟨v, hm, ok⟩ := returned ok
      obtain ⟨a, ha, ok⟩ := returned ok
      obtain ⟨b, hm', ok⟩ := returned ok
      cases Result.ok.injEq.mp ok
      have odd' : r.val = 1 := congrArg UScalar.val odd
      have shape : n.val = 2 * q.val + 1 := by omega
      rw [decode_word_add ha, decode_word_mul hm', decode_word_mul hm, decode_word_mul mul,
        decode_word_add add, decode_word_mul ho, decode_word_one_minus hz, hx, hb, he, shape]
      exact odd_case _ xs _ _
    next even =>
      obtain ⟨v, hm, ok⟩ := returned ok
      cases Result.ok.injEq.mp ok
      have even' : r.val ≠ 1 := fun e => even ((UScalar.eq_equiv _ _).mpr e)
      have shape : n.val = 2 * q.val := by omega
      rw [decode_word_mul hm, decode_word_mul mul, decode_word_add add, decode_word_mul ho,
        decode_word_one_minus hz, hx, hb, he, shape]
      exact even_case _ xs _ _
termination_by point.val.length - i.val
decreasing_by exact dec

theorem weight {point : Slice Coord} {n : Usize} {γ out : Coord}
    (ok : weights.public.weight point n γ = .ok out) :
    decodeNative out = ∑ j ∈ Finset.range n.val, Lib.eqAt (point.val.map decodeNative) j * decodeNative γ ^ j := by
  unfold weights.public.weight at ok
  simp only [coordinate_projection, bind_ok] at ok
  obtain ⟨⟨a, b⟩, recd, ok⟩ := returned ok
  have vals := congrArg Prod.fst (prefix_result recd)
  rw [decode_coordinate ok]
  simpa only [show (0#usize).val = 0 by rfl, List.drop_zero, term, show decode (coordinateWord γ) = decodeNative γ by rfl] using vals

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``weight
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let extra := deps.toList.filter (!allowed.contains ·)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in weight: {extra}"

end Nightstream.TerminalPublicWeight
