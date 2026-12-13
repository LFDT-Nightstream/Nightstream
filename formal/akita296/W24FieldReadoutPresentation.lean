import W24FieldReadoutSlice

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

def typesOf : List Move → List Type
  | [] => []
  | .recv _ :: tail => typesOf tail
  | @Move.draw C _ :: tail => C :: typesOf tail

theorem Exact.typesOf_eq {α : Type} {game : Game α} {valid : α → Prop} {types : List Type}
    {path : List Move} {result : α} (h : Exact valid game types)
    (run : game.Runs path result) (ok : valid result) : typesOf path = types := by
  induction game generalizing types path with
  | pure a =>
    cases path with
    | nil =>
      change a = result at run
      subst a
      exact (h ok).symm
    | cons m path => cases m <;> exact run.elim
  | recv M next ih =>
    cases path with
    | nil => exact run.elim
    | cons m path =>
      cases m with
      | draw => exact run.elim
      | recv =>
        obtain ⟨_, rest⟩ := run
        change typesOf path = types
        exact ih _ (h _) rest
  | draw C bad next ih =>
    cases path with
    | nil => exact run.elim
    | cons m path =>
      cases m with
      | recv => exact run.elim
      | draw =>
        obtain ⟨same, rest⟩ := run
        obtain ⟨tail, rfl, later⟩ := h
        exact congrArg₂ List.cons same (ih _ (later _) rest)

variable {E Wire : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}
  {p q : Path E Wire} {a b : ℕ} {Block : Type} {Ring : Block → Type}
  {Stmt Brk Wit Weak Result : Type}
  {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table}
  {c : (i : Block) → Ring i} {path : List Move}

omit [Field E] [Algebra Zq E] [Degree2 E] in
theorem Scheduled.draw_types (sched : Scheduled E T a b) {wire : Wire} {table : Table} {out : Result}
    (run : (T.check wire c table).Runs path (some out)) :
    typesOf path = schedule E a b :=
  Exact.typesOf_eq (sched _ _ _) run (by simp)

theorem Scheduled.path_congr (sched : Scheduled E T a b) (bounds : Band a b)
    (complete : p.rest.length = 568) (decoded : Decoded pub proof messages p)
    (complete' : q.rest.length = 568) (decoded' : Decoded pub proof messages q)
    (wires : p.wire = q.wire) (c : (i : Block) → Ring i) (table : Table) :
    pathOf T.read (T.check (p.wire a) c table) (p.wire (a + 1)) 0 (inputs p a b) =
      pathOf T.read (T.check (q.wire a) c table) (q.wire (a + 1)) 0 (inputs q a b) := by
  rw [sched.pathOf_eq bounds complete decoded, sched.pathOf_eq bounds complete' decoded', wires]

def Presented (pub : Public) (proof : ByteArray) (messages : Array Message)
    (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord (CodeSlot E) (Option Result) Table)
    (wire : ℕ → Wire) (a : ℕ) (c : (i : Block) → Ring i) (path : List Move) : Prop :=
  fieldPath E pub proof messages T.read wire (T.check (wire a) c (fun _ => 0)) (a + 1) 0 = path

theorem Scheduled.presented_iff (sched : Scheduled E T a b) (bounds : Band a b)
    (complete : p.rest.length = 568) (decoded : Decoded pub proof messages p) :
    (pathOf T.read (T.check (p.wire a) c (fun _ => 0)) (p.wire (a + 1)) 0 (inputs p a b) = path) ↔
      Presented pub proof messages T p.wire a c path := by
  rw [sched.pathOf_eq bounds complete decoded]
  rfl

theorem Scheduled.pathMatch (sched : Scheduled E T a b) (bounds : Band a b)
    (complete : p.rest.length = 568) (decoded : Decoded pub proof messages p)
    (challenge : ∃ reply, p.reply a = some reply ∧
      ∀ i, T.decode i (reply (T.block i)) = some (c i))
    (presented : Presented pub proof messages T p.wire a c path)
    {x y : Result} (result : x = y) : Work.PathMatch T p a b c path x y :=
  ⟨⟨challenge, (sched.presented_iff bounds complete decoded).mpr presented⟩, result⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Exact.typesOf_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Scheduled.draw_types
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Scheduled.path_congr
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Scheduled.presented_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Scheduled.pathMatch

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
