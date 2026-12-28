import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open Sponge (split answerOf spongeOf)
open Replayer

section Agree

/-- The answer functions `a` and `a'` agree at each squeeze of `events`. -/
def AgreeOn (events : List Duplex.Event) (a a' : List Duplex.Event → ℕ → ByteArray) : Prop :=
  ∀ before count, (Duplex.Event.squeeze count :: before) <:+ events →
    a before count = a' before count

variable {events early : List Duplex.Event} {a a' : List Duplex.Event → ℕ → ByteArray}

theorem AgreeOn.refl (events : List Duplex.Event) (a : List Duplex.Event → ℕ → ByteArray) :
    AgreeOn events a a := fun _ _ _ => rfl

theorem AgreeOn.symm (agree : AgreeOn events a a') : AgreeOn events a' a :=
  fun before count inside => (agree before count inside).symm

theorem AgreeOn.suffix (suffix : early <:+ events) (agree : AgreeOn events a a') :
    AgreeOn early a a' :=
  fun before count inside => agree before count (inside.trans suffix)

/-- Two tables with the same answers at the base of each squeeze of the events give answer
functions that agree on the events. -/
theorem agreeOn_answerOf {L B C S : ℕ} {fs fs' : Sponge.Base L B C → Sponge.Y S C}
    (same : ∀ before count (base : Sponge.Base L B C) (sub : Sponge.Sub S C),
      (Duplex.Event.squeeze count :: before) <:+ events →
      split before count = some (base, sub) → fs base = fs' base) :
    AgreeOn events (answerOf fs) (answerOf fs') := by
  intro before count inside
  cases found : (split before count : Option (Sponge.Base L B C × Sponge.Sub S C)) with
  | none => rw [Sponge.answerOf_none fs found, Sponge.answerOf_none fs' found]
  | some pair =>
      obtain ⟨base, sub⟩ := pair
      rw [Sponge.answerOf_some fs found, Sponge.answerOf_some fs' found,
        same before count base sub inside found]

end Agree

/-- The public input with the answers `ideal` in its sponge. -/
abbrev Public.reideal (pub : Public) (ideal : Option (List Duplex.Event → ℕ → ByteArray)) :
    Public :=
  pub.withSponge (pub.sponge.reideal ideal)

theorem Public.reideal_self {pub : Public} {a : List Duplex.Event → ℕ → ByteArray}
    (ideal : pub.sponge.ideal = some a) : pub.reideal (some a) = pub := by
  have sponge : pub.sponge.reideal (some a) = pub.sponge := by
    rw [← ideal]
    rfl
  show ({ pub with sponge := pub.sponge.reideal (some a) } : Public) = pub
  rw [sponge]

/-- The sponge of the code with the answers of a table is the empty sponge with these answers. -/
theorem Public.withSponge_spongeOf {L B C S : ℕ} (pub : Public)
    (fs : Sponge.Base L B C → Sponge.Y S C) :
    pub.withSponge (spongeOf fs) = (pub.withSponge Duplex.empty).reideal (some (answerOf fs)) :=
  rfl

namespace Replayer

theorem core_reideal (s : Replayer) (ideal : Option (List Duplex.Event → ℕ → ByteArray)) :
    core (reideal s ideal) = core s := rfl

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- An operation that is not a work with bits and not a draw asks nothing. -/
theorem asks_none (s : Replayer) {op : Op}
    (quiet : ¬((∃ site level bits, op = .work site level bits ∧ bits ≠ 0) ∨ isDraw op = true)) :
    asks proof messages s op = none := by
  cases op with
  | work site level bits =>
      have zero : bits = 0 := by
        by_contra positive
        exact quiet (Or.inl ⟨site, level, bits, rfl, positive⟩)
      simp only [asks, zero, ↓reduceIte]
  | challenge key count => exact absurd (Or.inr rfl) quiet
  | squeeze level group G => exact absurd (Or.inr rfl) quiet
  | _ => rfl

/-- A run with no stop gives the same result and the same state for two answer functions that
agree at each squeeze of the events of its last state. -/
theorem runFrom_reideal : ∀ (l : List (Op × ℕ)) (s : Replayer)
    {a a' : List Duplex.Event → ℕ → ByteArray}, s.sponge.ideal = some a →
    (runFrom pub proof messages l s).1 = .ok () →
    AgreeOn (runFrom pub proof messages l s).2.sponge.events a a' →
    runFrom pub proof messages l (reideal s (some a')) =
      (.ok (), reideal (runFrom pub proof messages l s).2 (some a'))
  | [], _, _, _, _, _, _ => rfl
  | x :: l, s, a, a', ideal, ok, agree => by
      obtain ⟨stepped, tail⟩ := (runFrom_cons_fst pub proof messages x l s).mp ok
      rw [runFrom_cons_snd pub proof messages x l s stepped] at agree ⊢
      obtain ⟨grown, later⟩ := runFrom_suffix pub proof messages l
        (((step pub proof messages x.2 x.1).run).run s).2
      have blind : BlindAt (step pub proof messages x.2 x.1) s (some a') := by
        refine step_reideal pub proof messages x.2 x.1 s ideal fun p asked => ?_
        by_cases squeezes : (∃ site level bits, x.1 = .work site level bits ∧ bits ≠ 0) ∨
            isDraw x.1 = true
        · obtain ⟨events, count, found, after⟩ :=
            step_asked pub proof messages x.2 x.1 s squeezes stepped
          obtain rfl : p = (events, count) := Option.some.inj (asked.symm.trans found)
          refine agree events count ⟨grown, ?_⟩
          rw [later, after]
        · rw [asks_none proof messages s squeezes] at asked
          cases asked
      have kept : (((step pub proof messages x.2 x.1).run).run s).2.sponge.ideal = some a :=
        (Eq.symm (step_kept pub proof messages x.2 x.1 s)).trans ideal
      unfold BlindAt at blind
      rw [stepped] at blind
      rw [runFrom_cons, blind]
      exact runFrom_reideal l _ kept tail agree

end Replayer

section States

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  {a a' : List Duplex.Event → ℕ → ByteArray}

theorem channelStart_reideal (ideal : Option (List Duplex.Event → ℕ → ByteArray)) :
    channelStart (pub.reideal ideal) = reideal (channelStart pub) ideal :=
  congrArg (fun d => (⟨d, 0, {}, {}, {}, {}⟩ : Replayer))
    (channel_reideal pub.session pub.descriptor pub.sponge ideal)

variable {pub}

/-- The run before the operation `c` with the answers `a'` in the sponge of the public input: it
has no stop, and its last state is the state of the run with the answers `a`, when `a` and `a'`
agree on the events of this state. -/
theorem stateBefore_reideal (ideal : pub.sponge.ideal = some a) (c : ℕ)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take c) (channelStart pub)).1 =
      .ok ())
    (agree : AgreeOn (stateBefore pub proof messages pub.ops c).sponge.events a a') :
    (runFrom (pub.reideal (some a')) proof messages
        ((pub.reideal (some a')).ops.zipIdx.toList.take c)
        (channelStart (pub.reideal (some a')))).1 = .ok () ∧
      stateBefore (pub.reideal (some a')) proof messages (pub.reideal (some a')).ops c =
        reideal (stateBefore pub proof messages pub.ops c) (some a') := by
  have start : (channelStart pub).sponge.ideal = some a := by
    simp only [channelStart, channel, Duplex.absorb_ideal]
    exact ideal
  have run := runFrom_reideal pub proof messages _ (channelStart pub) start ran agree
  have moved : runFrom (pub.reideal (some a')) proof messages (pub.ops.zipIdx.toList.take c)
      (channelStart (pub.reideal (some a'))) =
      (.ok (), reideal (stateBefore pub proof messages pub.ops c) (some a')) := by
    rw [channelStart_reideal]
    exact (runFrom_withSponge pub proof messages _ _ _).trans run
  exact ⟨congrArg Prod.fst moved, congrArg Prod.snd moved⟩

end States

end NightstreamFPrime.Spec.Compression.Akita.Replay
