import scripts.Create.JointTemplate

namespace CreateHistory.JointCircuit

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory

def Layout.geometry (l : Layout) : Geometry :=
  ⟨l.rom.log2, l.ram.log2, l.stampWidth, l.slots, 0, 1, 1⟩

structure Slot (p : Geometry) where
  active : ℕ
  store : ℕ
  ram : ℕ
  address : Fin p.addrWidth → ℕ
  read : Fin 32 → ℕ
  write : Fin 32 → ℕ
  stamp : Fin p.wTs → ℕ
  gap : Fin p.wTs → ℕ

namespace Slot

variable {p : Geometry}

def columns (p : Geometry) (start : ℕ) : Slot p :=
  let addr := start + 3
  let read := addr + p.addrWidth
  let stamp := read + 64
  ⟨start, start + 1, start + 2, fun i => addr + i.val, fun i => read + i.val,
    fun i => read + 32 + i.val, fun i => stamp + i.val, fun i => stamp + p.wTs + i.val⟩

def lane (s : Slot p) : List ℕ :=
  [s.active, s.store, s.ram] ++ List.ofFn s.address ++ List.ofFn s.read ++
    List.ofFn s.write ++ List.ofFn s.stamp

def chunk : List ℕ → Linear
  | [] => 0
  | j :: js => Lin.var j + Lin.smul 2 (chunk js)

def wires (s : Slot p) (prior : Linear) : JointProgram.Wire → Linear :=
  let addr := List.ofFn s.address
  let localAddress := chunk addr
  let read := chunk (List.ofFn s.read)
  let write := chunk (List.ofFn s.write)
  let stamp := chunk (List.ofFn s.stamp)
  let gap := chunk (List.ofFn s.gap)
  fun
    | .active => .var s.active
    | .store => .var s.store
    | .isRam => .var s.ram
    | .localAddress => localAddress
    | .read => read
    | .write => write
    | .stamp => stamp
    | .gap => gap
    | .prior => prior
    | .romHigh => chunk (addr.drop p.r)
    | .ramHigh => chunk (addr.drop p.μ)

def lowerExpr (w : JointProgram.Wire → Linear) : JointProgram.Expr → Linear
  | .one => .ofConst 1
  | .zero => 0
  | .wire i => w i
  | .add x y => lowerExpr w x + lowerExpr w y
  | .sub x y => lowerExpr w x - lowerExpr w y

def guards (s : Slot p) (prior : Linear) : List Gate :=
  let w := s.wires prior
  JointProgram.operation.map fun r =>
    .product (lowerExpr w r.a) (lowerExpr w r.b) (lowerExpr w r.c)

def rows (s : Slot p) (prior : Linear) : List Gate :=
  ((s.lane ++ List.ofFn s.gap).map fun j => Row.bit (Lin.var j)) ++ s.guards prior

def record (s : Slot p) (r : JointProgram.Record) : Linear :=
  let w := s.wires 0
  let addr := w .localAddress + Lin.smul (natWord p.romSize) (w .isRam)
  Lin.smul (natWord (2^(32 + p.wTs))) addr +
    Lin.smul (natWord (2^32)) (lowerExpr w r.stamp) + lowerExpr w r.value

end Slot

end CreateHistory.JointCircuit
