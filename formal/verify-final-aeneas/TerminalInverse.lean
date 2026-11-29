import TerminalFactors
import NightstreamFPrime.Spec.Compression.Verifier.LookupWeights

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

private def update (ch : weights.Challenges) (w : K) (d : K × K) (k : Fin 4) : K × K :=
  Verifier.lookupUpdate (algebraMap F K (tau ch.taus.val k)) (ext ch.psi.val k) w d

private theorem lookupLoop (ch : weights.Challenges) (w d n : W) (k : Usize) (out : W × W)
    (h : verifier.lookup_weights_loop ch w d n k = .ok out) :
    (decode out.1, decode out.2) =
      ((List.finRange 4).drop k.val).foldl (update ch (decode w)) (decode d, decode n) := by
  unfold verifier.lookup_weights_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold verifier.lookup_weights_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change k.val < layout.LOOKUPS.val at room
    unfold layout.LOOKUPS at room
    change k.val < 4 at room
    obtain ⟨t, ht, body⟩ := returned body
    have zero : neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
      unfold neo_math.field.Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q
      rfl
    simp only [zero, bind_ok, p3_field.extension.binomial_extension.BinomialExtensionField.new,
      massert, show (2#usize > 1#usize) from by decide, ↓reduceIte, coordinate_projection] at body
    obtain ⟨factor, sub, body⟩ := returned body
    obtain ⟨_, weighted, body⟩ := returned body
    obtain ⟨psi, hp, body⟩ := returned body
    obtain ⟨_, product, body⟩ := returned body
    obtain ⟨n', add, body⟩ := returned body
    obtain ⟨d', mul, body⟩ := returned body
    simp only [lift, bind_ok] at body
    cases Result.ok.injEq.mp body
    have next := sliceNextIndex ch.taus.to_slice k (by simpa [Array.to_slice, Slice.from_val] using room)
    have smaller : 4 - (k.wrapping_add 1#usize).val < 4 - k.val := by omega
    have rest := lookupLoop ch w d' n' _ out tail
    rw [next] at rest
    have live : k.val < (List.finRange 4).length := by simpa using room
    rw [List.drop_eq_getElem_cons live, List.foldl_cons]
    rw [rest, decode_word_mul mul, decode_word_add add, decode_word_mul weighted, decode_word_mul product,
      decode_word_sub sub]
    simp [update, Verifier.lookupUpdate, tau, ext, arrayRead _ k room ht, arrayRead _ k room hp]
    rfl
  next done =>
    change ¬ k.val < layout.LOOKUPS.val at done
    unfold layout.LOOKUPS at done
    change ¬ k.val < 4 at done
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    rw [List.drop_eq_nil_of_le (by simpa using Nat.le_of_not_lt done)]
    rfl
termination_by 4 - k.val
decreasing_by exact smaller

theorem lookup_weights {ch : weights.Challenges} {w : Native} {d n : W}
    (h : verifier.lookup_weights ch w = .ok (d,n)) :
    decode d = Verifier.denominator (fun k : Fin 4 => algebraMap F K (tau ch.taus.val k)) (decodeNative w) ∧
    decode n = ∑ k : Fin 4, ext ch.psi.val k *
      Verifier.cofactor (fun j : Fin 4 => algebraMap F K (tau ch.taus.val j)) k (decodeNative w) := by
  unfold verifier.lookup_weights at h
  simp only [coordinate_projection, bind_ok] at h
  have rest := lookupLoop ch _ _ _ _ _ h
  simp only [show (0#usize).val = 0 by rfl, List.drop_zero,
    show decode akita.requests.Word.ONE = 1 by unfold akita.requests.Word.ONE; rfl,
    show decode akita.requests.Word.ZERO = 0 by unfold akita.requests.Word.ZERO; rfl] at rest
  change (decode d, decode n) = (List.finRange 4).foldl (update ch (decodeNative w)) (1, 0) at rest
  unfold update at rest
  rw [Verifier.lookupWeights_four (fun k : Fin 4 => algebraMap F K (tau ch.taus.val k))
      (fun k : Fin 4 => ext ch.psi.val k) (decodeNative w)] at rest
  exact Prod.ext_iff.mp rest

end Nightstream.TerminalFactors
