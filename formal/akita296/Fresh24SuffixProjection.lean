import tests.Meta.AxiomAudit

namespace ProtogaLattice.Akita.Fresh24.NativeSuffix

inductive Word (α : Type) where
  | value : α → Word α
  | aggregate : Nat → Option Nat → List (Word α) → Word α
  | ref : Word α → Word α
  | constant : Nat → Word α
  | invalid : Word α
  deriving Inhabited

abbrev Locals (α : Type) := Nat → Word α

inductive Place
  | local (n : Nat)
  | field (parent : Place) (n : Nat)
  | deref (parent : Place)

variable {α : Type}

def Word.field (v : Word α) (n : Nat) : Word α :=
  match v with
  | .aggregate _ _ xs => (xs[n]?).getD .invalid
  | _ => .invalid

def Place.read (m : Locals α) : Place → Word α
  | .local n => m n
  | .field p n => (p.read m).field n
  | .deref p => match p.read m with
    | .ref v => v
    | _ => .invalid

inductive Atom
  | read : Place → Atom
  | constant : Nat → Atom

def Atom.eval (m : Locals α) : Atom → Word α
  | .read p => p.read m
  | .constant c => .constant c

inductive Rhs
  | use : Atom → Rhs
  | aggregate : Nat → Option Nat → List Atom → Rhs

def Rhs.eval (m : Locals α) : Rhs → Word α
  | .use a => a.eval m
  | .aggregate t tag args => .aggregate t tag (args.map (Atom.eval m))

def update (m : Locals α) (n : Nat) (v : Word α) : Locals α :=
  fun k => if k = n then v else m k

def execute (m : Locals α) : List (Nat × Rhs) → Locals α
  | [] => m
  | (n, rhs) :: rest => execute (update m n (rhs.eval m)) rest

end ProtogaLattice.Akita.Fresh24.NativeSuffix
