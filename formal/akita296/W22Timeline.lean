import W22CouplingReplay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.W22.Native.Timeline

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link.Work (state)
open Fresh24.W24Link.Timeline (count)

noncomputable section

def locate (n : ℕ) := n / 2

theorem locate_offset (i : Stage) (d : ℕ) (h : d ≤ 1) : locate (offset i + d) = i.val := by
  unfold locate offset
  omega

def payload : (c : Coupling.Kind) → c.Bytes → ℕ → ByteArray
  | .field .., u, 0 => Bytes.array u.1
  | .field .., u, 1 => Bytes.array u.2
  | .field .., _, _ + 2 => ByteArray.empty
  | .sparse _, u, 0 => Bytes.array u.1
  | .sparse j, u, g + 1 =>
    if h : g < Native.Sparse.count j then Bytes.array (Native.Sparse.drawBytes j u.2 ⟨g, h⟩)
    else ByteArray.empty

def atIndex (y : Coupling.Y) (n : ℕ) : ByteArray :=
  if h : locate n < 436 then
    let i : Stage := ⟨locate n, h⟩
    payload (Coupling.route i) (y i) (n - offset i)
  else ByteArray.empty

theorem at_offset (y : Coupling.Y) (i : Stage) (d : ℕ) (h : d ≤ 1) :
    atIndex y (offset i + d) = payload (Coupling.route i) (y i) d := by
  unfold atIndex
  rw [locate_offset i d h, dite_eq_left i.isLt]
  simp only [Fin.eta, Nat.add_sub_cancel_left]


def answer (y : Coupling.Y) (events : List Duplex.Event) (n : ℕ) : ByteArray :=
  let b := atIndex y (count events)
  if b.size = n then b else ⟨Array.replicate n 0⟩

def sponge (y : Coupling.Y) : Duplex := { Duplex.empty with ideal := some (answer y) }

theorem answer_size (y : Coupling.Y) (events : List Duplex.Event) (n : ℕ) :
    (answer y events n).size = n := by
  unfold answer
  dsimp only
  split
  · assumption
  · simp [ByteArray.size]

theorem wrong_size (y : Coupling.Y) (events : List Duplex.Event) (n : ℕ)
    (h : (atIndex y (count events)).size ≠ n) :
    answer y events n = ⟨Array.replicate n 0⟩ := by
  exact ite_eq_right h

theorem exhausted (y : Coupling.Y) (events : List Duplex.Event) (n : ℕ)
    (h : 872 ≤ count events) : answer y events n = ⟨Array.replicate n 0⟩ := by
  have done : ¬locate (count events) < 436 := by unfold locate; omega
  simp only [answer, atIndex, dite_eq_right done]
  split
  next zero =>
    have eq : 0 = n := zero
    subst n
    rfl
  next => rfl

def Supplies (y : Coupling.Y) (i : Stage) (d : ℕ) {n : ℕ} (b : Bytes n) :=
  ∀ events, count events = offset i + d → answer y events n = Bytes.array b

def Outputs (y : Coupling.Y) (i : Stage) : (c : Coupling.Kind) → c.Bytes → Prop
  | .field .., u => Supplies y i 0 u.1 ∧ Supplies y i 1 u.2
  | .sparse j, u => Supplies y i 0 u.1 ∧ ∀ g : Fin (Native.Sparse.count j),
    Supplies y i (1 + g.val) (Native.Sparse.drawBytes j u.2 g)

private theorem outputs_at (y : Coupling.Y) (i : Stage) (c : Coupling.Kind) (u : c.Bytes)
    (slices : ∀ d, d ≤ 1 → atIndex y (offset i + d) = payload c u d) :
    Outputs y i c u := by
  have read (d : ℕ) (valid : d ≤ 1) {n : ℕ} (b : Bytes n) (h : payload c u d = Bytes.array b) :
      Supplies y i d b := by
    intro events he
    simp only [answer, he, slices d valid, h, Bytes.size_array, ite_true]
  cases c with
  | field k lo hi only =>
    exact ⟨read 0 (by decide) _ rfl, read 1 le_rfl _ rfl⟩
  | sparse j =>
    refine ⟨read 0 (by decide) _ rfl, fun g => read _ (by have h : g.val < 1 := g.isLt; omega) _ ?_⟩
    rw [Nat.add_comm, payload, dite_eq_left g.isLt]

theorem outputs (y : Coupling.Y) (i : Stage) : Outputs y i (Coupling.route i) (y i) :=
  outputs_at y i (Coupling.route i) (y i) (at_offset y i)

private theorem squeeze_of {y : Coupling.Y} {i : Stage} {d n : ℕ} {b : Bytes n}
    (supplied : Supplies y i d b) (s : Duplex) (ideal : s.ideal = some (answer y))
    (events : count s.events = offset i + d) :
    (s.squeeze n).1 = Bytes.array b := by
  unfold Duplex.squeeze
  split
  next zero =>
    subst n
    apply ByteArray.ext
    apply Array.ext
    · simp [Bytes.array]
    · simp
  next =>
    rw [ideal]
    exact supplied s.events events

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

def Aligned (y : Coupling.Y) (pub : Public) (proof : ByteArray) (messages : Array Message) :=
  ∀ (i : Stage) (d : ℕ), d ≤ 1 →
    let s := (state pub proof messages (index (stage i) + d)).sponge
    s.ideal = some (answer y) ∧ count s.events = offset i + d

private theorem squeezes_at {y : Coupling.Y} {i : Stage} {c : Coupling.Kind} {u : c.Bytes}
    (aligned : Aligned y pub proof messages) (pos : c.position = stage i) (out : Outputs y i c u) :
    c.Squeezes pub proof messages u := by
  have here (d : ℕ) (h : d ≤ 1) :
      let s := (state pub proof messages (index c.position + d)).sponge
      s.ideal = some (answer y) ∧ count s.events = offset i + d := by
    rw [pos]
    exact aligned i d h
  have work (b : Bytes 8) (supply : Supplies y i 0 b) :
      FieldDraw.workBytes pub proof messages c.position = Bytes.array b := by
    obtain ⟨ideal, events⟩ := here 0 (by decide)
    apply squeeze_of supply
    · rw [Duplex.absorb_ideal]
      exact ideal
    · rw [Duplex.absorb_events, count]
      exact events
  cases c with
  | field k lo hi only =>
    obtain ⟨pay, field⟩ := out
    obtain ⟨ideal, events⟩ := here 1 le_rfl
    exact ⟨work _ pay, squeeze_of field _ ideal events⟩
  | sparse j =>
    obtain ⟨pay, sparse⟩ := out
    refine ⟨work _ pay, fun g => ?_⟩
    obtain ⟨ideal, events⟩ := here (1 + g.val) (by have h : g.val < 1 := g.isLt; omega)
    dsimp only
    rw [Nat.add_assoc]
    exact squeeze_of (sparse g) _ ideal events

theorem squeezes (y : Coupling.Y) (aligned : Aligned y pub proof messages) (i : Stage) :
    Coupling.Squeezes pub proof messages i (y i) :=
  squeezes_at aligned (Coupling.position i) (outputs y i)

theorem aligned {y : Coupling.Y} (initial : pub.sponge = sponge y)
    (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none) :
    Aligned y pub proof messages := by
  intro i d hd
  have empty : pub.sponge.events = [] := by rw [initial]; rfl
  have h := stateOffset layout scripted empty replayed i d hd
  rw [initial] at h
  exact h

#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.locate_offset
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.at_offset
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.aligned
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.answer_size
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.wrong_size
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.exhausted
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.outputs
#audit_axioms ProtogaLattice.Akita.W22.Native.Timeline.squeezes

end
end ProtogaLattice.Akita.W22.Native.Timeline
