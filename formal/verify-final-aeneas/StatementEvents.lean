import ClaimRows
import TranscriptEvents

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Export.BoundedDepth.CompressionSponge
open Nightstream.TranscriptEvents

namespace Nightstream.StatementEvents

abbrev Message := alloc.vec.Vec U64

private def asEvent (message : Message) : Event := .absorb (fields message.val)

private theorem claimLoop (s finish : State) (messages : Slice Message) (index : Usize)
    (h : absorb_claim_messages_loop s messages index = .ok finish) :
    Steps s ((messages.val.drop index.val).map asEvent) finish := by
  unfold absorb_claim_messages_loop loop at h
  obtain ⟨_, body, tail⟩ := returned h
  unfold absorb_claim_messages_loop.body at body
  dsimp only at body
  split at body
  next active =>
    change index.val < messages.val.length at active
    obtain ⟨v, hv, body⟩ := returned body
    have read := Slice.index_usize_spec messages index active
    rw [hv] at read
    have eq : v = messages.val[index.val] := by simpa only [WP.spec_ok] using read
    obtain ⟨mid, ha, body⟩ := returned body
    simp only [lift, bind_ok, Result.ok.injEq] at body
    subst_vars
    have next : (index.wrapping_add 1#usize).val = index.val + 1 := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      · rfl
      · have room := UScalar.hSize messages.len
        change messages.val.length < _ at room
        change index.val + 1 < _
        omega
    have rest := claimLoop mid finish messages _ tail
    rw [next] at rest
    rw [List.drop_eq_getElem_cons active, List.map_cons]
    simpa [asEvent, alloc.vec.Vec.deref, Slice.from_val] using Steps.absorb ha rest
  next inactive =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    change ¬ index.val < messages.val.length at inactive
    simp only [List.drop_eq_nil_of_le (Nat.le_of_not_gt inactive), List.map_nil]
    exact .nil _
termination_by messages.val.length - index.val
decreasing_by omega

def PrefixWords (vk : key.VerificationKey) (st : Slice Statement) (inputs : List (List F)) : Prop :=
  ∃ keyBytes claims, key.VerificationKey.to_bytes vk = .ok keyBytes ∧ claim_messages st = .ok claims ∧
    List.Forall₂ ClaimRows.Framed st.val claims.val ∧
    inputs = argumentDomain :: NightstreamFPrime.Lifecycle.RandomOracle.Sponge.byteWords
      (keyBytes.val.map Frame.byteValue) :: claims.val.map fun claim => fields claim.val

theorem statementPrefix (s finish : State) (vk : key.VerificationKey) (st : Slice Statement)
    (h : absorb_statements s vk st = .ok finish) :
    ∃ inputs, PrefixWords vk st inputs ∧ Steps s (inputs.map Operation.absorb) finish := by
  unfold absorb_statements at h
  simp only [lift, bind_ok] at h
  obtain ⟨s₁, h₁, h⟩ := returned h
  obtain ⟨keyBytes, hk, h⟩ := returned h
  obtain ⟨s₂, h₂, h⟩ := returned h
  obtain ⟨claims, hc, h⟩ := returned h
  obtain ⟨words, encoded, absorbed⟩ := Frame.absorbed_bytes _ _ _ h₂
  refine ⟨_, ⟨keyBytes, claims, hk, hc, ClaimRows.framedInOrder _ _ hc, rfl⟩, ?_⟩
  simp only [List.map_cons, List.map_map]
  have tailSteps := claimLoop s₂ finish claims.deref 0#usize h
  have keyStep := Steps.absorb absorbed tailSteps
  have allSteps := Steps.absorb h₁ keyStep
  change fields words.val = _ at encoded
  have zero : (0#usize).val = 0 := by decide
  simp only [zero, List.drop_zero, alloc.vec.Vec.deref, Slice.from_val, encoded] at allSteps
  convert allSteps using 2 <;> rfl

end Nightstream.StatementEvents
