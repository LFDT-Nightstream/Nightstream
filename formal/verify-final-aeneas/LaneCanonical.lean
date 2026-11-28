import TerminalLaneForm

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.LaneConjugate

abbrev Native := p3_field.extension.binomial_extension.BinomialExtensionField neo_math.field.Fq neo_math.field.Fq 2#usize
abbrev Lanes := Array Native 64#usize

def Canonical (x : Native) : Prop := x.value.val[0]!.val < fieldModulus ∧ x.value.val[1]!.val < fieldModulus

private theorem converted {v : akita.requests.Word} {x : Native} (run : key.Word.coordinate v = .ok x) :
    Canonical x := by
  unfold key.Word.coordinate at run
  obtain ⟨a, first, run⟩ := returned run
  obtain ⟨b, second, run⟩ := returned run
  simp only [p3_field.extension.binomial_extension.BinomialExtensionField.new,
    massert, show 2#usize > 1#usize by decide, ite_true, bind_ok] at run
  cases Result.ok.injEq.mp run
  change a.val < fieldModulus ∧ b.val < fieldModulus
  rw [fq_new_value first, fq_new_value second]
  exact ⟨Nat.mod_lt _ (by decide), Nat.mod_lt _ (by decide)⟩

private theorem updated (s next : Lanes) (i : Usize) (x : Native) (room : i.val < 64)
    (written : s.update i x = .ok next) (canonical : Canonical x)
    (prev : ∀ j < i.val, ∀ v, s.val[j]? = some v → Canonical v) :
    ∀ j < i.val + 1, ∀ v, next.val[j]? = some v → Canonical v := by
  have bound : i.val < s.val.length := s.property ▸ room
  have changeAt := Array.update_spec s i x bound
  rw [written, WP.spec_ok] at changeAt
  subst next
  intro j hj v hv
  by_cases same : i.val = j
  · subst j
    rw [Array.set_val_eq, List.getElem?_set_self bound] at hv
    exact Option.some.inj hv ▸ canonical
  · rw [Array.set_val_eq, List.getElem?_set_ne same] at hv
    exact prev j (by omega) v hv

private theorem assembled (a : Array akita.requests.Word 64#usize) (v d w : akita.requests.Word)
    (b : Lanes) (i : Usize) (out : Lanes) (small : i.val ≤ 64)
    (prev : ∀ j < i.val, ∀ x, b.val[j]? = some x → Canonical x)
    (h : weights.prefix.lane_form_loop1 d a v w b i = .ok out) :
    ∀ j < 64, ∀ x, out.val[j]? = some x → Canonical x := by
  unfold weights.prefix.lane_form_loop1 loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold weights.prefix.lane_form_loop1.body at body
  dsimp only at body
  split at body
  next room =>
    have sm : i.val < 64 := by unfold neo_math.ring.D at room; exact room
    obtain ⟨x, cv, body⟩ := returned body
    obtain ⟨b1, upd, body⟩ := returned body
    obtain ⟨_, _, body⟩ := returned body
    simp only [lift, bind_ok] at body
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨_, _, body⟩ := returned body
    obtain ⟨v1, _, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have advance : (i.wrapping_add 1#usize).val = i.val+1 := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      · rfl
      · have := (64#usize).hSize
        change 64 < UScalar.size .Usize at this
        change i.val + 1 < UScalar.size .Usize
        omega
    exact assembled a v1 d w b1 _ out (by omega) (advance ▸ updated b b1 i x sm upd (converted cv) prev) tail
  next done =>
    have hi : i.val = 64 := by unfold neo_math.ring.D at done; change ¬i.val < 64 at done; omega
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    rw [hi] at prev
    exact prev
termination_by 64-i.val
decreasing_by omega

theorem laneForm {d : Native} {p : Slice Native} {out : Lanes}
    (run : weights.prefix.lane_form d p = .ok out) :
    ∀ j < 64, ∀ x, out.val[j]? = some x → Canonical x := by
  unfold weights.prefix.lane_form at run
  simp only [coordinate_projection, bind_ok] at run
  obtain ⟨⟨cs, v, _⟩, _, run⟩ := returned run
  obtain ⟨w, _, run⟩ := returned run
  obtain ⟨_, _, run⟩ := returned run
  obtain ⟨_, _, run⟩ := returned run
  exact assembled cs v _ w _ 0#usize out (by decide) (by simp) run

end Nightstream.LaneConjugate
