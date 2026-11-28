import TerminalFactors

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalFactors

private abbrev Native := ClaimRows.Coord
private abbrev W := akita.requests.Word
private abbrev Four (α : Type) := Aeneas.Std.Array α 4#usize

def ext (xs : List Native) (k : ℕ) : K := ((xs[k]?).map decodeNative).getD 0
def tau (xs : List U64) (k : ℕ) : F := ((xs[k]?).map ClaimRows.lane).getD 0

theorem arrayRead {α : Type} (xs : Four α) (i : Usize) (hi : i.val < 4) {v : α}
    (h : xs.index_usize i = .ok v) : xs.val[i.val]? = some v := by
  have len : i.val < xs.val.length := by simpa using hi
  have eq := Aeneas.Std.Array.index_usize_spec xs i (by simpa using hi)
  rw [h, WP.spec_ok] at eq
  rw [getElem?_pos xs.val i.val len, eq]

private def term (ch : weights.Challenges) (vals : Four Native) (k : ℕ) : K :=
  ext ch.psi.val k * ext vals.val k
private def tauTerm (ch : weights.Challenges) (vals : Four Native) (k : ℕ) : K :=
  ext ch.psi.val k * algebraMap F K (tau ch.taus.val k) * ext vals.val k

private theorem inverseLoop (ch : weights.Challenges) (vals : Four Native) (a b : W) (k : Usize)
    (out : W × W) (bound : k.val ≤ 4)
    (h : verifier.inverse_weights_loop ch vals a b k = .ok out) :
    decode out.1 + ∑ j ∈ Finset.range k.val, term ch vals j = decode a + ∑ j ∈ Finset.range 4, term ch vals j ∧
    decode out.2 + ∑ j ∈ Finset.range k.val, tauTerm ch vals j = decode b + ∑ j ∈ Finset.range 4, tauTerm ch vals j := by
  unfold verifier.inverse_weights_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold verifier.inverse_weights_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change k.val < layout.LOOKUPS.val at room
    unfold layout.LOOKUPS at room
    change k.val < 4 at room
    obtain ⟨psi, hp, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨v, hv, body⟩ := returned body
    obtain ⟨t, ht, body⟩ := returned body
    have zero : neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
      unfold neo_math.field.Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q
      rfl
    simp only [zero, bind_ok, p3_field.extension.binomial_extension.BinomialExtensionField.new,
      massert, show (2#usize > 1#usize) from by decide, ↓reduceIte] at body
    obtain ⟨_, product, body⟩ := returned body
    obtain ⟨a', added, body⟩ := returned body
    obtain ⟨_, scaled, body⟩ := returned body
    obtain ⟨_, tprod, body⟩ := returned body
    obtain ⟨b', badded, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have next := sliceNextIndex vals.to_slice k (by simpa [Array.to_slice, Slice.from_val] using room)
    have dec : 4 - (k.wrapping_add 1#usize).val < 4 - k.val := by omega
    obtain ⟨ai, bi⟩ := inverseLoop ch vals a' b' _ out (by omega) tail
    rw [next, Finset.sum_range_succ, decode_word_add added, decode_word_mul product] at ai
    rw [next, Finset.sum_range_succ, decode_word_add badded, decode_word_mul tprod, decode_word_mul scaled] at bi
    have tx : term ch vals k.val = decodeNative psi * decodeNative v := by
      simp [term, ext, arrayRead _ k room hp, arrayRead _ k room hv]
    have ty : tauTerm ch vals k.val = decodeNative psi * algebraMap F K (ClaimRows.lane t) * decodeNative v := by
      simp [tauTerm, ext, tau, arrayRead _ k room hp, arrayRead _ k room hv, arrayRead _ k room ht]
    change decode out.1 + (_ + term ch vals k.val) = decode a + (decodeNative psi * decodeNative v) + _ at ai
    change decode out.2 + (_ + tauTerm ch vals k.val) =
      decode b + (decodeNative psi * algebraMap F K (ClaimRows.lane t) * decodeNative v) + _ at bi
    rw [← tx] at ai
    rw [← ty] at bi
    constructor
    · linear_combination ai
    · linear_combination bi
  next stop =>
    change ¬ k.val < layout.LOOKUPS.val at stop
    unfold layout.LOOKUPS at stop
    change ¬ k.val < 4 at stop
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simp [show k.val = 4 by omega]
termination_by 4 - k.val
decreasing_by exact dec

theorem inverse_weights {ch : weights.Challenges} {vals : Four Native} {low} {inv scaled : W}
    (h : verifier.inverse_weights ch vals low = .ok (inv, scaled)) :
    decode inv = decodeNative low * ∑ k : Fin 4, ext ch.psi.val k * ext vals.val k ∧
    decode scaled = decodeNative low * ∑ k : Fin 4, ext ch.psi.val k * algebraMap F K (tau ch.taus.val k) * ext vals.val k := by
  unfold verifier.inverse_weights at h
  obtain ⟨⟨a,b⟩, computed, h⟩ := returned h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨_, ai, h⟩ := returned h
  obtain ⟨_, bi, h⟩ := returned h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Result.ok.injEq.mp h)
  have ⟨af,bf⟩ := inverseLoop ch vals _ _ 0#usize (a,b) (by decide) computed
  simp only [show decode akita.requests.Word.ZERO = 0 by unfold akita.requests.Word.ZERO; rfl,
    show (0#usize).val = 0 by rfl, Finset.range_zero, Finset.sum_empty, add_zero, zero_add] at af bf
  rw [decode_word_mul ai, decode_word_mul bi, af, bf, ← Fin.sum_univ_eq_sum_range (term ch vals), ← Fin.sum_univ_eq_sum_range (tauTerm ch vals)]
  exact ⟨rfl, rfl⟩

end Nightstream.TerminalFactors
