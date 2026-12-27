namespace CreateHistory.JointProgram

inductive Wire where
  | active | store | isRam | localAddress | read | write | stamp | gap | prior | romHigh | ramHigh

inductive Expr where
  | wire (w : Wire)
  | one | zero
  | add (x y : Expr)
  | sub (x y : Expr)

instance : Add Expr := ⟨Expr.add⟩
instance : Sub Expr := ⟨Expr.sub⟩

structure Constraint where
  a : Expr
  b : Expr
  c : Expr

open Expr

def operation : List Constraint :=
  let isRom := one - wire .isRam
  [⟨one - wire .active, wire .isRam + wire .store + wire .localAddress + wire .read +
      wire .stamp + wire .gap, zero⟩,
   ⟨one - wire .store, wire .write - wire .read, zero⟩,
   ⟨wire .store, isRom, zero⟩,
   ⟨isRom, wire .romHigh, zero⟩,
   ⟨wire .isRam, wire .ramHigh, zero⟩,
   ⟨wire .active, wire .prior, wire .stamp + wire .gap⟩]

def switchGuard {α : Type} [Sub α] (a b left : α) : α × α :=
  (left - a, left - b)

def switchOther {α : Type} [Add α] [Sub α] (a b left : α) : α :=
  a + b - left

def routeTermCap : Nat := 9

structure Record where
  stamp : Expr
  value : Expr

def source : Record := ⟨wire .stamp + wire .gap + wire .active, wire .write⟩
def target : Record := ⟨wire .stamp, wire .read⟩

inductive Mode where
  | boundary | committedBoundary | history
  deriving DecidableEq

inductive Domain where
  | rom | boundary | history | ram | committed | link

def Domain.tag : Domain → Nat
  | .rom => 0x50474c52414d02
  | .boundary => 0x50474c52414d03
  | .history => 0x50474c52414d04
  | .ram => 0x50474c52414d05
  | .committed => 0x50474c52414d06
  | .link => 0x50474c52414d07

def Mode.boundaryDomain : Mode → Domain
  | .committedBoundary => .committed
  | .boundary | .history => .boundary

def Mode.txWords : Mode → Nat
  | .history => 8
  | .boundary | .committedBoundary => 0

def boundaryWords {α : Type} (header image state : Array α) : Array α :=
  header ++ image ++ state

def historyWords {α : Type} (previous tx initial terminal : Array α) : Array α :=
  previous ++ tx ++ initial ++ terminal

def indexBits : Nat := 6

def orderedWords : Nat := 4 + 4 + indexBits

def linkWords {α : Type} (prior initial : Array α) (steps : α) (terminal : Array α) : Array α :=
  prior ++ initial ++ #[steps] ++ terminal

def selection {α : Type} [Sub α] (prior continuation input : α) : α × α :=
  (prior - continuation, input - continuation)

end CreateHistory.JointProgram
