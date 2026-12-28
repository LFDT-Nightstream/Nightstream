import Lean
import Lean.Replay

open Lean

def main : IO Unit := do
  initSearchPath (← findSysroot)
  let trusted := #[`Mathlib.Algebra.MvPolynomial.NoZeroDivisors,
    `Mathlib.Algebra.Order.BigOperators.Group.Finset,
    `Mathlib.Analysis.Normed.Group.InfiniteSum,
    `Mathlib.Analysis.SpecialFunctions.Exp,
    `Mathlib.Analysis.SpecialFunctions.Gaussian.PoissonSummation,
    `Mathlib.Analysis.Real.Pi.Bounds,
    `Mathlib.Basic.Real.Basic,
    `Mathlib.Algebra.Order.Floor.Div,
    `Mathlib.Data.Nat.Dist,
    `ProtogaLattice.Proofs.Compression.Akita.Frequency.Product,
    `ProtogaLattice.Proofs.Compression.Akita.Frequency.Certificate,
    `Mathlib.Tactic.FieldSimp,
    `Mathlib.Tactic.Linarith,
    `Mathlib.Tactic.NormNum,
    `Mathlib.Tactic.Ring,
    `ProtogaLattice.Implementation.Compression.Akita.Ordinary.Child,
    `ProtogaLattice.Implementation.Compression.Akita.Recursive.Packing,
    `ProtogaLattice.Implementation.Transcript.Keccak.Machine.KeyPadding,
    `ProtogaLattice.Proofs.Compression.Akita.Setup.PrefixTableStream,
    `ProtogaLattice.Implementation.Compression.Akita.Root.Sponge,
    `ProtogaLattice.Implementation.Compression.Akita.StageTwo.Rounds,
    `ProtogaLattice.Implementation.Compression.Akita.Transcript.CommitmentDigest,
    `ProtogaLattice.Spec.Compression.Akita.StageTwo.Relation,
    `ProtogaLattice.Implementation.Compression.Files.DirectReplay,
    `ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint,
    `ProtogaLattice.Proofs.Compression.Lib.FactoredRound,
    `Std]
  let source ← importModules #[{module := `tests.Whiteout}] {}
  let units := source.header.moduleNames.filter fun n => n.getPrefix == `tests.Whiteout
  unless units.size > 0 do throw <| IO.userError "No Whiteout modules"
  let base ← importModules (trusted.map fun name => {module := name}) {}
  let mut constants : Std.HashMap Name ConstantInfo := {}
  for unit in units do
    let some idx := source.header.moduleNames.idxOf? unit
      | throw <| IO.userError s!"Missing module {unit}"
    let names := source.header.moduleData[idx]!.constNames
    IO.println s!"Collecting {names.size} declarations from {unit}"
    for n in names do
      let some info := source.find? n | throw <| IO.userError s!"Missing declaration {n}"
      if base.contains n || constants.contains n then throw <| IO.userError s!"Duplicate {n}"
      constants := constants.insert n info
  let result ← base.toKernelEnv.replay constants
  let mut runtime := 0
  for (n, ci) in constants do
    if ci.isUnsafe || ci.isPartial then
      unless #["Whiteout.replay._unsafe_rec", "Whiteout.Outside._unsafe_rec",
        "Whiteout.Retry.Attempt.ctorIdx._impl",
        "_private.tests.Whiteout.Blake3.0.Whiteout.Blake3.subtree._unsafe_rec",
        "_private.tests.Whiteout.Transcript.0.Whiteout.Transcript.points._unsafe_rec"].contains n.toString do
        throw <| IO.userError s!"Unexpected runtime declaration {n}"
      IO.println s!"Runtime helper outside kernel replay {n}"
      runtime := runtime + 1
      continue
    unless result.find? n |>.isSome do throw <| IO.userError s!"Missing after replay {n}"
  IO.println s!"Kernel replay passed for {constants.size - runtime} declarations, {runtime} runtime helpers excluded"
