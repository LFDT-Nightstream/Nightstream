import W24FieldReadoutTiers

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
open FieldCoupling (width Draw pool vector)

variable {E Wire α : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}

open scoped Classical

def value (E : Type) [Field E] [Algebra Zq E] [Degree2 E] (C : Type)
    (n : ℕ) (out : Array Ext) : Option C :=
  if n = 1 then
    if h : E = C then some (cast h ((out[0]!).into (E := E))) else none
  else
    if h : (Fin n → E) = C then some (cast h (vector n out)) else none

def readValue (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) (C : Type) : Option C :=
  (decodePool (pool pub proof messages k) (width k)).bind (value E C (width k))

private theorem sample_unique {R C : Type} {fr : Fintype R} [Nonempty C] {f f' : Fintype C} (r : R) :
    some (@Extract.sample R fr C f _ r) = some (@Extract.sample R fr C f' _ r) := by
  rw [Subsingleton.elim f f']

theorem value_of_draw {reply : Coupling.Answer E} {k : ℕ} {out : Array Ext}
    (draw : Draw (width k) reply out) (C : Type) [Fintype C] [Nonempty C]
    (same : atStage E k = C) :
    value E C (width k) out = some (Extract.sample _ C (view reply)) := by
  unfold atStage at same
  unfold Draw at draw
  by_cases scalar : width k = 1
  · rw [ite_eq_left scalar] at draw same
    subst C
    simp only [value, ite_eq_left scalar, dite_true, cast_eq, ← draw]
    exact sample_unique _
  · rw [ite_eq_right scalar] at draw same
    subst C
    simp only [value, ite_eq_right scalar, dite_true, cast_eq, ← draw]
    exact sample_unique _

/-- Read stage k starting at wire message i. The trace ends before a failed field read. -/
def fieldPath (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message)
    (read : Reader Wire) (wire : ℕ → Wire) : Game α → ℕ → ℕ → List Move
  | .pure _, _, _ => []
  | @Game.recv _ M _ next, k, i =>
    let msg := read.message M (wire k) i
    .recv msg :: fieldPath E pub proof messages read wire (next msg) k (i + 1)
  | @Game.draw _ C _ _ _ next, k, _ =>
    match readValue E pub proof messages k C with
    | none => []
    | some x => .draw x :: fieldPath E pub proof messages read wire (next x) (k + 1) 0

def Follows (pub : Public) (proof : ByteArray) (messages : Array Message) (wire : ℕ → Wire)
    (k : ℕ) (xs : List ((Coord → CodeSlot E) × Wire)) :=
  ∀ (i : ℕ) (x : (Coord → CodeSlot E) × Wire), xs[i]? = some x →
    x.2 = wire (k + i + 1) ∧
      ∀ (C : Type) [Fintype C] [Nonempty C], atStage E (k + i) = C →
        readValue E pub proof messages (k + i) C = some (Extract.sample _ C x.1)

theorem Exact.pathOf_eq {wire : ℕ → Wire} {k : ℕ} {game : Game α} {valid : α → Prop}
    {xs : List ((Coord → CodeSlot E) × Wire)}
    (h : Exact valid game ((List.range' k xs.length).map (atStage E)))
    (read : Reader Wire) (i : ℕ) (follows : Follows pub proof messages wire k xs) :
    pathOf read game (wire k) i xs = fieldPath E pub proof messages read wire game k i := by
  induction game generalizing k xs i with
  | pure => rfl
  | recv M next ih =>
    simp only [pathOf, fieldPath]
    exact congrArg _ (ih _ (h _) _ follows)
  | draw C bad next ih =>
    obtain ⟨tail, eq, later⟩ := h
    cases xs with
    | nil => cases eq
    | cons x xs =>
      simp only [List.length_cons, List.range'_succ, List.map_cons, List.cons.injEq] at eq
      obtain ⟨headEq, rfl⟩ := eq
      obtain ⟨same, hit⟩ := follows 0 x rfl
      have rest : Follows pub proof messages wire (k+1) xs := by
        intro j y hy
        rw [show k + 1 + j = k + (j+1) by omega]
        exact follows (j+1) y hy
      have atK : readValue E pub proof messages k C = some (Extract.sample _ C x.1) := hit C headEq
      simp only [pathOf, fieldPath, atK, same]
      exact congrArg _ (ih _ (later _) _ rest)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.value_of_draw
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Exact.pathOf_eq

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
