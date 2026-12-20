import W24OffsetsReplay
import W24TimelineSponge
import NightstreamFPrime.Spec.Compression.Akita.Replay.SpongeFree

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CausalState

open NightstreamFPrime.Spec.Compression.Akita hiding offset
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work.Law (Stage stage)
open Timeline (answer sponge count offset)

section

def PrefixOK (pub : Public) (proof : ByteArray) (ms : Array Replay.Message) (cut : ℕ) : Prop :=
  (runFrom pub proof ms (pub.ops.zipIdx.toList.take cut) (channelStart pub)).1 = .ok ()

variable {pub : Public} {proof : ByteArray} {ms : Array Replay.Message}
    {a a' : List Duplex.Event → ℕ → ByteArray} {cut limit : ℕ}

theorem count_mono {before after : List Duplex.Event} (h : before <:+ after) :
    count before ≤ count after := by
  obtain ⟨more, rfl⟩ := h
  induction more with
  | nil => exact le_rfl
  | cons e es ih =>
    cases e with
    | absorb => exact ih
    | squeeze => exact Nat.le_succ_of_le ih

theorem agree {events : List Duplex.Event} (size : count events ≤ limit)
    (same : ∀ before n, count before < limit → a before n = a' before n) :
    AgreeOn events a a' := by
  intro before n inside
  exact same before n ((count_mono inside).trans size)

/-- Prefix restriction of Replay.stateBefore_reideal, using the suffix argument of
Replay.stateBefore_suffix20 (SuperNeo #296, 68b0b0d, Apache-2.0). -/
theorem callback (ideal : pub.sponge.ideal = some a) (ran : PrefixOK pub proof ms cut)
    (agrees : AgreeOn (Work.state pub proof ms cut).sponge.events a a')
    (off : ℕ) (le : off ≤ cut) :
    PrefixOK (pub.reideal (some a')) proof ms off ∧
      Work.state (pub.reideal (some a')) proof ms off =
        reideal (Work.state pub proof ms off) (some a') := by
  obtain ⟨early, _, later⟩ := stateBefore_le pub proof ms pub.ops le ran
  obtain ⟨grown, events⟩ := runFrom_suffix pub proof ms
    ((pub.ops.zipIdx.toList.take cut).drop off) (stateBefore pub proof ms pub.ops off)
  rw [← later] at events
  exact stateBefore_reideal proof ms ideal off early (agrees.suffix ⟨grown, events.symm⟩)

theorem locate_lt (i : Stage) (n : ℕ) (h : n < offset i) : Timeline.locate n < i.val := by
  unfold Timeline.locate
  unfold offset at h
  split_ifs at * <;> omega

variable {y y' : Coupling.Y} {k zMax rice : ℕ}

theorem earlier (i : Stage) (same : ∀ j : Stage, stage j < stage i → y j = y' j)
    (events : List Duplex.Event) (n : ℕ) (h : count events < offset i) :
    answer y events n = answer y' events n := by
  have lt := locate_lt i _ h
  let j : Stage := ⟨Timeline.locate (count events), lt.trans i.isLt⟩
  have eq := same j (Nat.add_lt_add_left lt 75)
  have key : Timeline.atIndex y (count events) = Timeline.atIndex y' (count events) := by
    unfold Timeline.atIndex
    rw [dite_eq_left j.isLt, dite_eq_left j.isLt]
    dsimp only
    rw [eq]
  simp only [answer, key]

variable (initial : pub.sponge = sponge y)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof ms).1 = none)
    (lo : 75 ≤ k) (hi : k < 568) (same : ∀ i : Stage, stage i < k → y i = y' i)

include initial layout scripted replayed lo hi same

theorem replace (off : ℕ) (le : off ≤ Work.index k) :
    PrefixOK {pub with sponge := sponge y'} proof ms off ∧
      Work.state {pub with sponge := sponge y'} proof ms off =
        reideal (Work.state pub proof ms off) (some (answer y')) := by
  obtain ⟨i, rfl⟩ := Work.Law.covered k lo hi
  have empty : pub.sponge.events = [] := by rw [initial]; rfl
  have ideal : pub.sponge.ideal = some (answer y) := by rw [initial]; rfl
  have size := (Timeline.stateOffset pub proof ms empty layout scripted replayed i 0
    (Or.inl (by decide))).2
  have agreeAt := agree size.le (earlier i same)
  have h := callback (proof := proof) (ms := ms) (cut := Work.index (stage i)) ideal
    (before_of_replay pub proof ms replayed (Work.index (stage i))) agreeAt off le
  have eq : pub.reideal (some (answer y')) = {pub with sponge := sponge y'} := by
    unfold Public.reideal Public.withSponge
    rw [initial]
    rfl
  rwa [eq] at h

theorem core_eq (off : ℕ) (le : off ≤ Work.index k) :
    core (Work.state {pub with sponge := sponge y'} proof ms off) =
      core (Work.state pub proof ms off) := by
  rw [(replace initial layout scripted replayed lo hi same off le).2]
  rfl

theorem next_eq (off : ℕ) (le : off ≤ Work.index k) :
    (Work.state {pub with sponge := sponge y'} proof ms off).next =
      (Work.state pub proof ms off).next := by
  rw [(replace initial layout scripted replayed lo hi same off le).2]
  rfl

theorem nonce_eq (off : ℕ) (le : off ≤ Work.index k) :
    Work.nonce ms (Work.state {pub with sponge := sponge y'} proof ms off) =
      Work.nonce ms (Work.state pub proof ms off) := by
  rw [(replace initial layout scripted replayed lo hi same off le).2]
  rfl

theorem events_eq (off : ℕ) (le : off ≤ Work.index k) :
    (Work.state {pub with sponge := sponge y'} proof ms off).sponge.events =
      (Work.state pub proof ms off).sponge.events := by
  rw [(replace initial layout scripted replayed lo hi same off le).2]
  rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.count_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.agree
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.callback
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.locate_lt
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.earlier
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.replace
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.core_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.next_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.nonce_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalState.events_eq

end
end ProtogaLattice.Akita.Fresh24.W24Link.CausalState
