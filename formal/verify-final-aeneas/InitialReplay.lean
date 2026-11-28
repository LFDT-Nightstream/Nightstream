import StatementEvents
import SpongeAbsorb

open Aeneas Aeneas.Std nightstream
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle
open NightstreamFPrime.Export.BoundedDepth.CompressionSponge
open Nightstream.ReadCoin

namespace Nightstream.TranscriptEvents

theorem steps_replay {start finish : State} {events : List Event} (steps : Steps start events finish)
    (canonical : SpongeAbsorb.Canonical start.st.val) :
    replay (fields start.st.val) (position start.coin_slot) (events.map erase) = events := by
  induction steps with
  | nil => rfl
  | @absorb s next finish words rest ha _ ih =>
    obtain ⟨_, valid, state, _, cursor⟩ := SpongeAbsorb.absorb _ _ _ canonical ha
    have nextSteps := ih valid
    change fields next.st.val = Transcript.absorb (fields s.st.val) (fields words.val) at state
    rw [state, cursor] at nextSteps
    simp only [List.map_cons, erase, replay, List.cons.injEq, true_and]
    cases wordsEmpty : words.val.isEmpty <;>
      simpa [fields, wordsEmpty, position] using nextSteps
  | @draw s next finish coin value rest call lanes _ ih =>
    obtain ⟨_, _, cursor, valid, pair, state⟩ := SpongeAbsorb.read _ _ _ canonical call
    have expected := serializeK_injective (pair.symm.trans lanes)
    have nextSteps := ih valid
    change fields next.st.val = (Transcript.squeezeAt (fields s.st.val) (position s.coin_slot)).2 at state
    rw [cursor, state] at nextSteps
    simp only [List.map_cons, erase, replay, List.cons.injEq]
    exact ⟨congrArg Operation.draw expected, nextSteps⟩

theorem initial_replay {finish : State} {events : List Event} (steps : Steps SpongeAbsorb.zero events finish) :
    replay Transcript.initialState 0 (events.map erase) = events := by
  have result := steps_replay steps SpongeAbsorb.zero_canonical
  change replay (SpongeAbsorb.decode SpongeAbsorb.zero.st.val) 0 _ = events at result
  rwa [SpongeAbsorb.zero_denotes_initial] at result

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``initial_replay
  let standard := [``propext, ``Classical.choice, ``Quot.sound]
  let extra := deps.toList.filter (!standard.contains ·)
  unless extra.isEmpty do
    throwError m!"Unexpected assumptions in initial_replay: {extra}"

end Nightstream.TranscriptEvents
