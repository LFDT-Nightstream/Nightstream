import W24FieldReadoutPath

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

noncomputable section
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work.Law (Stage stage)

variable {E Wire α : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}


def Decoded (pub : Public) (proof : ByteArray) (messages : Array Message) (p : Path E Wire) : Prop :=
  ∀ i : Stage, ∀ reply, p.reply (stage i) = some reply → Coupling.Decoded pub proof messages i reply

structure Band (a b : ℕ) : Prop where
  lo : 75 ≤ a
  hi : b ≤ 568
  fields : ∀ i : Fin (b - (a + 1)), FieldCoupling.IsField (a + 1 + i.val)

theorem band₀ : Band 75 149 := ⟨by decide, by decide, by decide +kernel⟩
theorem band₁ : Band 150 223 := ⟨by decide, by decide, by decide +kernel⟩
theorem band₂ : Band 223 310 := ⟨by decide, by decide, by decide +kernel⟩
theorem band₃ : Band 310 395 := ⟨by decide, by decide, by decide +kernel⟩
theorem band₄ : Band 395 473 := ⟨by decide, by decide, by decide +kernel⟩
theorem band₅ : Band 473 567 := ⟨by decide, by decide, by decide +kernel⟩

variable {p : Path E Wire} {a b k : ℕ}

theorem Decoded.read (h : Decoded pub proof messages p)
    (lo : 75 ≤ k) (hi : k < 568) (only : FieldCoupling.IsField k)
    {reply : Coupling.Answer E} (answered : p.reply k = some reply)
    (C : Type) [Fintype C] [Nonempty C] (eq : atStage E k = C) :
    readValue E pub proof messages k C = some (Extract.sample _ C (view reply)) := by
  obtain ⟨i, rfl⟩ := Work.Law.covered k lo hi
  have hit := h i reply answered
  rw [Coupling.Decoded, Coupling.field i only] at hit
  obtain ⟨_, out, _, sampled, draw, _⟩ := hit _ (Nat.le_refl _)
  rw [readValue, sampled, Option.bind_some]
  exact value_of_draw draw C eq

abbrev inputs (p : Path E Wire) (a b : ℕ) :=
  Factored.inputs ((p.rest.drop (a + 1)).take (b - (a + 1)))

theorem Decoded.follows (h : Decoded pub proof messages p) (bounds : Band a b) :
    Follows pub proof messages p.wire (a + 1) (inputs p a b) := by
  intro i x got
  rw [inputs, Factored.inputs, List.getElem?_map] at got
  obtain ⟨y, found, rfl⟩ := Option.map_eq_some_iff.mp got
  have lt := (List.getElem?_eq_some_iff.mp found).choose
  rw [List.length_take] at lt
  have inside := lt.trans_le (Nat.min_le_left _ _)
  rw [List.getElem?_take, ite_eq_left inside, List.getElem?_drop] at found
  constructor
  · simp only [Prefix.wire, found, Option.map_some, Option.getD_some]
  · have lo := bounds.lo
    have hi := bounds.hi
    exact h.read (k := a + 1 + i) (by omega) (by omega) (bounds.fields ⟨i, inside⟩)
      (reply := y.1) (by simp [Prefix.reply, found])

variable {Block : Type} {Ring : Block → Type} {Stmt Brk Wit Weak Result : Type}
    {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table}

theorem Scheduled.pathOf_eq (sched : Scheduled E T a b) (bounds : Band a b)
    (complete : p.rest.length = 568) (decoded : Decoded pub proof messages p)
    (c : (i : Block) → Ring i) (table : Table) :
    pathOf T.read (T.check (p.wire a) c table) (p.wire (a + 1)) 0 (inputs p a b) =
      fieldPath E pub proof messages T.read p.wire (T.check (p.wire a) c table) (a + 1) 0 := by
  have len : (inputs p a b).length = b - (a + 1) := by
    have hi := bounds.hi
    simp only [inputs, Factored.inputs, List.length_map, List.length_take,
      List.length_drop, complete, Nat.min_eq_left (show b - (a + 1) ≤ 568 - (a + 1) by omega)]
  refine Exact.pathOf_eq (valid := (· ≠ none)) ?_ _ _ (decoded.follows bounds)
  rw [len]
  exact sched _ _ _

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.band₀
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.band₁
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.band₂
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.band₃
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.band₄
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.band₅
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Decoded.read
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Decoded.follows
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Scheduled.pathOf_eq

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
