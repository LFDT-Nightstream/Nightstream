import WSampling
import Lean.Replay
import tests.Meta.AxiomAudit

open Lean Elab Command

run_cmd do
  let env ← getEnv
  let units := #[`WRoot, `WLevels, `WChain, `WRows, `WBinding, `WBridge, `WVerifier, `WExtract, `WQuery, `WSampling]
  let roots := #[`NightstreamFPrime.Spec.Compression.Akita.Key20Tower,
    `NightstreamFPrime.Spec.Compression.Akita.TraceProver, `tests.Whiteout.BoundResult]
  let base ← importModules (roots.map fun name => { module := name }) {}
  let mut constants : Std.HashMap Name ConstantInfo := {}
  for unit in units do
    let some idx := env.header.moduleNames.idxOf? unit | throwError "Missing {unit}"
    let names := env.header.moduleData[idx]!.constNames
    for n in names do
      unless isPrivateName n && (mkPrivateNameCore unit Name.anonymous).isPrefixOf n do
        throwError "Unexpected API or owner {n} in {unit}"
      if base.contains n || constants.contains n then throwError "Duplicate {n}"
      let some info := env.find? n | throwError "Missing declaration {n}"
      if info.isUnsafe || info.isPartial then throwError "Runtime declaration {n}"
      constants := constants.insert n info
    IO.println s!"{unit} {names.size} private"
  let result ← base.toKernelEnv.replay constants
  for (n, _) in constants do
    unless result.find? n |>.isSome do throwError "Missing after replay {n}"
  IO.println s!"Kernel replay passed for {constants.size} declarations"

set_option maxRecDepth 8192 in
run_cmd do
  for (m, names) in [
      (`WLevels, [`extents, `rows]),
      (`WChain, [`chain_suffix]),
      (`WBinding, [`tables_eq, `reference_eq, `no_full_field, `fits_of_cells, `recommit]),
      (`WRows, [`weighted]),
      (`WBridge, [`row_injective, `relation]),
      (`WVerifier, [`suffix]),
      (`WExtract, [`extraction, `obtain_opening, `binding, `two_evaluations,
        `to_whiteout, `recursive_reliability]),
      (`WQuery, [`roundtrip, `shared_read, `registered, `independent, `replay_pair,
        `direct, `reached, `reader]),
      (`WSampling, [`work, `classified, `pair_bound])] do
    for d in names do
      let decl := `Whiteout ++ m ++ d
      let ax ← ProtogaLattice.Tests.AxiomAudit.check (mkPrivateNameCore m decl)
      IO.println s!"{decl} axioms {ax.toList}"
