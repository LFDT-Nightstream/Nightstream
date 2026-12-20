import W24CouplingReplay

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract

noncomputable section

variable {α β Wire R : Type} {types more : List Type}

/-- All draws follow the given type sequence. A valid result consumes it in full. -/
def Exact (valid : α → Prop) : Game α → List Type → Prop
  | .pure a, ts => valid a → ts = []
  | @Game.recv _ _ _ next, ts => ∀ x, Exact valid (next x) ts
  | @Game.draw _ C _ _ _ next, ts => ∃ rest, ts = C :: rest ∧ ∀ x, Exact valid (next x) rest

abbrev Success (g : Game (Option α)) := Exact (· ≠ none) g

def SameSample [Fintype R] (C : Type) (x y : R) : Prop :=
  ∀ [Fintype C] [Nonempty C], sample R C x = sample R C y

structure Agree [Fintype R] (types : List Type) (xs ys : List (R × Wire)) : Prop where
  length : xs.length = ys.length
  step : ∀ (i : ℕ) (C : Type) (x y : R × Wire), types[i]? = some C → xs[i]? = some x → ys[i]? = some y →
    x.2 = y.2 ∧ SameSample C x.1 y.1

theorem Exact.pathOf_congr [Fintype R] {valid : α → Prop} {game : Game α}
    (h : Exact valid game types) (read : Reader Wire) (wire : Wire) (index : ℕ)
    {xs ys : List (R × Wire)} (agree : Agree types xs ys) :
    pathOf read game wire index xs = pathOf read game wire index ys := by
  induction game generalizing types wire index xs ys with
  | pure => rfl
  | recv M next ih =>
    simp only [pathOf]
    exact congrArg _ (ih _ (h _) wire _ agree)
  | draw C bad next ih =>
    obtain ⟨tail, rfl, later⟩ := h
    have len := agree.length
    cases xs <;> cases ys <;> simp only [List.length_cons, List.length_nil] at len
    · rfl
    · omega
    · omega
    rename_i x xs y ys
    obtain ⟨sameWire, same⟩ := agree.step 0 C x y rfl rfl rfl
    have rest : Agree tail xs ys :=
      ⟨Nat.succ.inj len, fun i T a b => agree.step (i + 1) T a b⟩
    have eq : sample R C x.1 = sample R C y.1 := same
    simp only [pathOf, eq, sameWire]
    exact congrArg _ (ih _ (later _) _ _ rest)

theorem Exact.bind {g : Game α} {f : α → Game β} {valid : α → Prop} {keep : β → Prop}
    (first : Exact valid g types)
    (second : ∀ x ts, (valid x → ts = more) → Exact keep (f x) ts) :
    Exact keep (g.bind f) (types ++ more) := by
  induction g generalizing types with
  | pure x => exact second x _ fun ok => by rw [first ok, List.nil_append]
  | recv M next ih => exact fun x => ih x (first x)
  | draw C bad next ih =>
    obtain ⟨tail, rfl, later⟩ := first
    exact ⟨_, rfl, fun x => ih x (later x)⟩

theorem allBind {g : Game α} {f : α → Game (Option β)}
    (first : Exact (fun _ => True) g types) (second : ∀ x, Success (f x) more) :
    Success (g.bind f) (types ++ more) :=
  first.bind fun x _ live => (live trivial).symm ▸ second x

theorem successBind {g : Game (Option α)} {f : Option α → Game (Option β)}
    (first : Success g types) (failed : f none = .pure none)
    (second : ∀ x, Success (f (some x)) more) :
    Success (g.bind f) (types ++ more) := by
  refine first.bind ?_
  rintro (_ | a) ts live
  · rw [failed]
    exact fun h => (h rfl).elim
  · rw [live (by simp)]
    exact second a

theorem reject : Success (.pure (none : Option α)) types := fun h => (h rfl).elim

theorem pure (x : Option α) : Success (.pure x) [] := fun _ => rfl

theorem branch {p : Prop} [Decidable p] {yes no : Game (Option α)}
    (good : Success yes types) (bad : Success no types) :
    Success (if p then yes else no) types := by split <;> assumption

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Exact.pathOf_congr
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Exact.bind
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.allBind
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.successBind
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.reject
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.pure
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.branch

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
