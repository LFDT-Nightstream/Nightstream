import K30SetupAll

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2400000

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30Schedule (Registered)

noncomputable section

abbrev Path (E Wire : Type) (total : ℕ) := Prefix Wire (Option Coord → Replay.CodeSlot E) total

def Tower (r : Registered) (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E]
    (Wire : Type) (total : ℕ) : Type :=
  match r with
  | .v27 => K30V27.Tower E Wire Coord total
  | .v28 => K30V28.Tower E Wire Coord total
  | .v29w28 => K30V29W28.Tower E Wire Coord total
  | .v29w29 => K30V29W29.Tower E Wire Coord total
  | .v30w29 => K30V30W29.Tower E Wire Coord total
  | .v30w30 => K30V30W30.Tower E Wire Coord total

structure Fixed (r : Registered) (s : Supply) (E : Type) [Field E] [Fintype E]
    [DecidableEq E] [Algebra Zq E] (Wire : Type) (total start : ℕ) where
  commit : Wire → (g : Fin 3) → (r.root.shape g).Payload
  value : Wire → Fin 3 → E
  place : Wire → Fin 3 → List E
  accept : Path E Wire total → Prop
  forVerifier : ∀ {stronger : Path E Wire total → Prop}, (∀ p, stronger p → accept p) →
    Opening.Engine (view r) (supply r s) start commit value place stronger (loss r E) r.loops r.tree

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire : Type} {total : ℕ}

def Fixed.engine {r : Registered} {s : Supply} {start : ℕ} (x : Fixed r s E Wire total start) :=
  x.forVerifier (stronger := x.accept) (fun _ h => h)

/-- Akita Theorem 10.46. The row chooses all stages, setup views and
draw positions. The caller supplies the readers of the typed messages. -/
def opening (r : Registered) (s : Supply) (start : ℕ) (o : Tower r E Wire total)
    (read : Reader Wire) (room : start + stages r ≤ total) : Fixed r s E Wire total start := by
  cases r
  · let t := V27.indexed o start
    let u := supply .v27 s
    exact ⟨t.commit, t.value, t.place, (V27.pin u t).links (V27.shared u t) read start,
      fun checked => V27.engine u t read start (V27.drawn u o start read room) V27.slots checked⟩
  · let t := V28.indexed o start
    let u := supply .v28 s
    exact ⟨t.commit, t.value, t.place, (V28.pin u t).links (V28.shared u t) read start,
      fun checked => V28.engine u t read start (V28.drawn u o start read room) V28.slots checked⟩
  · let t := V29W28.indexed o start
    let u := supply .v29w28 s
    exact ⟨t.commit, t.value, t.place, (V29W28.pin u t).links (V29W28.shared u t) read start,
      fun checked => V29W28.engine u t read start (V29W28.drawn u o start read room) V29W28.slots checked⟩
  · let t := V29W29.indexed o start
    let u := supply .v29w29 s
    exact ⟨t.commit, t.value, t.place, (V29W29.pin u t).links (V29W29.shared u t) read start,
      fun checked => V29W29.engine u t read start (V29W29.drawn u o start read room) V29W29.slots checked⟩
  · let t := V30W29.indexed o start
    let u := supply .v30w29 s
    exact ⟨t.commit, t.value, t.place, (V30W29.pin u t).links (V30W29.shared u t) read start,
      fun checked => V30W29.engine u t read start (V30W29.drawn u o start read room) V30W29.slots checked⟩
  · let t := V30W30.indexed o start
    let u := supply .v30w30 s
    exact ⟨t.commit, t.value, t.place, (V30W30.pin u t).links (V30W30.shared u t) read start,
      fun checked => V30W30.engine u t read start (V30W30.drawn u o start read room) V30W30.slots checked⟩

theorem pinned_ten (r : Registered) (s : Supply) (start : ℕ) (o : Tower r E Wire total)
    (read : Reader Wire) (room : start + stages r ≤ total)
    [Finite Wire] (p : Opening.Prover Wire Coord (Replay.CodeSlot E) total)
    {q : ℕ} (bounded : p.QueryBound q) (queries : q ≤ 2 ^ 21)
    (hard : (opening r s start o read room).engine.msis p (2 ^ 64) ≤ 1 / 2 ^ 12) :
    let x := (opening r s start o read room).engine
    x.failure p (2 ^ 64) < 1 / 2 ^ 10 ∧
      x.calls p (2 ^ 64) ≤ r.tree + (q + 1) * (r.tree - 1) :=
  (opening r s start o read room).engine.pinned_ten p bounded queries
    ((loops_le r).trans (by decide)) (loss_le r E) hard

end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Fixed.engine
#audit_axioms ProtogaLattice.Akita.K30.opening
#audit_axioms ProtogaLattice.Akita.K30.pinned_ten
