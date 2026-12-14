import W22AuthorizedRouting

/-! # Registered switch counts and routing certificates -/

namespace ProtogaLattice.Tests.AuthorizedRouting

open Exec Exec.Memory Exec.Memory.Joint Exec.Memory.Joint.NativeRows Akita.Automatic.Authorized

def pair : Shape := ⟨⟨0, 0, 1, 0, 2, 1, 1⟩, 0, 0, 0, 0, 0⟩

def block : Block :=
  ⟨6, [⟨.var 9, .var 0, .var 12, 0⟩,
       ⟨.var 10, .var 0, .var 13, 0⟩,
       ⟨.var 11 - .var 12, .var 11 - .var 13, 0, 0⟩,
       ⟨0, 0, .var 12 + .var 13 - .var 11 - .var 14, 0⟩]⟩

def bundle : Bundle :=
  ⟨4, prunedRows 2 0 1 [.var 0, .var 1] [0, .var 3], []⟩

def plan (offset : ℕ) : Plan :=
  let (equations, gates) := routing pair offset
  ⟨#[.var 9, .var 10, .var 11, .var 14], equations, #[], gates⟩

#guard (plan 0).check block bundle
#guard !(plan 1).check block bundle

def phases (s : Shape) (sources switches targets application : ℕ) : Bool :=
  let (equations, gates) := routing s sources
  equations.size == gates.size &&
    gates.countP Option.isSome == switches &&
    equations.size == switches + (application - targets) &&
    (equations[switches]?.bind List.head?).map Prod.fst == some targets &&
    (equations.back?.bind List.head?).map Prod.fst == some (application - 1)

#guard phases wasm 188259 47457 246750 248510
#guard phases interleaver 402345 54049 468578 473170

end ProtogaLattice.Tests.AuthorizedRouting
