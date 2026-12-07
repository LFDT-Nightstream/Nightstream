import ProtogaLattice.Implementation.Machines.Bytecode.ByteChoice

/-!
# Packaging the finite types of a compiled byte program for use inside other machines
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline

structure Compiled where
  {K L V : Type}
  [stackEq : DecidableEq K]
  [stackFinite : Fintype K]
  [labelFinite : Fintype L]
  [registerFinite : Fintype V]
  body : Program K L V

attribute [instance] Compiled.stackEq Compiled.stackFinite Compiled.labelFinite Compiled.registerFinite

def Compiled.ofProgram {K L V : Type} [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
    (p : Program K L V) : Compiled := ⟨p⟩

def Compiled.choice (a b : Compiled) : Compiled := .ofProgram (ByteChoice.program a.body b.body)

def Compiled.sequence (a b : Compiled) : Compiled := .ofProgram (thenRun a.body b.body)

end ProtogaLattice.Protocols.IVC.BytePipeline
