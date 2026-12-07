import ProtogaLattice.Proofs.Compression.Akita.Physical.TwoStage
import ProtogaLattice.Implementation.Compression.Akita.Registered.Cubic
import ProtogaLattice.Implementation.Compression.Akita.Recursive.SecondStage.Range
import ProtogaLattice.Proofs.Compression.Akita.Relation.Binding
import ProtogaLattice.Implementation.Compression.Akita.Setup.PrefixTable
import ProtogaLattice.Implementation.Compression.Akita.Recursive.Extension
import ProtogaLattice.Proofs.Compression.Akita.Registered.Radius
import ProtogaLattice.Implementation.Compression.Akita.Root.Key30Instances
import Lean.Data.Json.Parser

/-!
# Compare all three commitment roles across the six kind-15 rows with the trusted Rust schedule artifacts

Run in `formal/` with `lake exe pgl-kind15-profiles`.
Akita d50f700 defines the header in `akita-types::proof::commitment::write_group`,
the successor image width in `akita-params::CommittedGroupParams::outer_payload_geometry`,
and the alpha degree and point arities in `transcript_grinding/plan.rs::append_nonterminal`.
-/

open Lean ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane

private def field (j : Json) (path : List String) : Except String Json :=
  path.foldlM Json.getObjVal? j

private def integer (j : Json) (name : String) : Except String Nat :=
  (j.getObjVal? name).bind Json.getNat?

private def word (j : Json) (width : Nat) (name : String) : Except String (List UInt8) := do
  let n ← integer j name
  unless n < 256 ^ width do throw s!"{name} exceeds its field width"
  return wordBytes width n

private def digits (j : Json) : Except String (List UInt8) := do
  let d ← j.getObjVal? "digits"
  return (← word d 4 "log_basis") ++ (← word d 8 "num_digits")

private def matrix (j : Json) (inner : Bool) : Except String (List UInt8) := do
  let m ← j.getObjVal? "matrix"
  let key ← field m (if inner then ["security_route","Linf"] else ["sis_table_key"])
  for (name,value) in [("modulus_profile","Q64Offset59"),("policy","Quantum169BitADPS16"),
      ("role",if inner then "Inner" else "Outer")] do
    unless (← (key.getObjVal? name).bind Json.getStr?) == value do throw s!"unexpected matrix {name}"
  let digest ← (← (key.getObjVal? "table_digest").bind Json.getArr?).toList.mapM fun byte => do
    let n ← byte.getNat?
    unless n < 256 do throw "invalid digest byte"
    pure (UInt8.ofNat n)
  unless digest.length == 32 do throw "invalid matrix digest width"
  return [2,2,if inner then 1 else 2] ++ digest ++ (← word key 4 "ring_dimension") ++
    (← word m 8 "output_rank") ++ (← word m 8 "input_width") ++ (← word key 16 "coeff_linf_bound")

private def profileHeader (p : Json) : Except String (List UInt8) := do
  let g ← p.getObjVal? "group"
  let b ← p.getObjVal? "blocks"
  let a ← p.getObjVal? "inner"
  let v ← p.getObjVal? "outer"
  return (← word p 1 "version") ++ (← word g 8 "num_vars") ++ (← word g 8 "num_polynomials") ++
    (← word b 8 "live_ring_elements_per_claim") ++ (← word b 8 "positions_per_block") ++
    (← word b 8 "live_blocks") ++ (← word p 8 "outer_slice_count") ++
    (← digits a) ++ (← matrix a true) ++ (← digits v) ++ (← matrix v false)

private def checkRecursiveGroup (g : AkitaRecursiveGroups.Group) (blocks config : Json)
    (dimension ambient : ℕ) : Except String Unit := do
  unless (← integer blocks "live_blocks") == g.count && dimension == g.shell.dimension &&
      ambient == g.ambientDimension && (← integer config "count_pm1") == g.shell.countOne &&
      (← integer config "count_pm2") == g.shell.countTwo do
    throw "recursive signed-support dimensions or counts differ from the registered schedule"

private def successorWidth (next : Option Json) (terminal : Json) : Except String (Nat × Nat) := do
  match next with
  | none =>
    let #[group] ← (field terminal ["response_shape","layout","groups"]).bind Json.getArr?
      | throw "expected a single direct terminal T group"
    return (← integer group "t_field_elems",32)
  | some fold =>
    let params ← fold.getObjVal? "params"
    let mode ← (params.getObjVal? "payload_mode").bind Json.getStr?
    if mode == "Compressed" then return (32,0)
    unless mode == "Raw" do throw "unknown recursive successor payload mode"
    let entries ← (field params ["groups","entries"]).bind Json.getArr?
    let some last := entries.back? | throw "missing recursive successor group"
    let profile ← last.getObjVal? "profile"
    let outer ← field profile ["outer","matrix"]
    let d ← (field outer ["sis_table_key","ring_dimension"]).bind Json.getNat?
    return ((← integer profile "outer_slice_count")*(← integer outer "output_rank")*d,0)

private def checkTerminal (row : ℕ × ℕ) (params : Json) : Except String Unit := do
  let layout ← field params ["response_shape","layout"]
  let #[group] ← (layout.getObjVal? "groups").bind Json.getArr?
    | throw "expected one terminal response"
  let blocks ← params.getObjVal? "blocks"
  let inner ← params.getObjVal? "inner"
  let matrix ← inner.getObjVal? "matrix"
  let digits ← inner.getObjVal? "digits"
  let l2 ← field matrix ["security_route","L2"]
  let some pre := AkitaRecursiveSwitch.Shape.forLevel row 6 | throw "missing terminal predecessor"
  unless (← integer params "input_witness_len") == AkitaTerminalCheck.witnessLength &&
      pre.tau0Vars == AkitaTerminalCheck.openingArity && pre.successor == .terminalT &&
      (← integer layout "ring_dimension") == 64 &&
      (← integer matrix "input_width") == 256 && (← integer matrix "output_rank") == 8 &&
      (← integer blocks "positions_per_block") == 256 && (← integer blocks "live_blocks") == 5 &&
      (← integer digits "num_digits") == 1 &&
      (← integer group "z_coords") == AkitaTerminalCheck.zCoordinateCount &&
      (← integer group "e_field_elems") == AkitaTerminalCheck.eFieldElems &&
      (← integer group "t_field_elems") == AkitaTerminalCheck.tFieldElems &&
      (← integer group "z_rice_low_bits") == AkitaTerminalCheck.riceLowBits &&
      (← integer group "z_payload_bytes") == AkitaTerminalCheck.zPayloadLimit &&
      (← group.getObjVal? "z_linf_cap") == Json.null &&
      (← integer l2 "response_l2_sq_cap") == AkitaTerminalCheck.normLimit &&
      (← (field l2 ["table_key","collision_l2_sq"]).bind Json.getNat?) == AkitaRegisteredRadius.collisionLimit &&
      (← (field l2 ["norm_proof_shape","Direct","physical_response_len"]).bind Json.getNat?) ==
        AkitaTerminalCheck.zCoordinateCount do
    throw s!"terminal response, matrix, norm or opening geometry differs at {row}"

private def checkMiddleRoute (entry : Json) (mode : AkitaEvaluationCubic.RangeMode)
    (ringDim pos : Nat) : Except String Unit := do
  let natAt := fun v keys => (field v keys).bind Json.getNat?
  match mode with
  | .binary | .quartic =>
    unless (← natAt entry ["profile","inner","matrix","security_route","Linf","ring_dimension"]) == ringDim do
      throw "middle cubic Linf ring dimension differs"
  | .binaryPhysical cap | .quarticPhysical cap =>
    let route ← field entry ["profile","inner","matrix","security_route","L2"]
    unless (← natAt route ["table_key","ring_dimension"]) == ringDim &&
        (← integer route "response_l2_sq_cap") == cap &&
        (← natAt route ["norm_proof_shape","Direct","physical_response_len"]) == ringDim*pos do
      throw "middle cubic direct L2 route differs"

private def checkEvalMiddle (row : Nat × Nat) (fold entry : Json) (g : AkitaRecursiveSwitch.Shape)
    (geom : AkitaEvaluationCubic.Geometry) (rank pos blocks depth basis foldDigits outerRank openRank
      numVars outWitness : Nat) : Except String Unit := do
  let natAt := fun v keys => (field v keys).bind Json.getNat?
  let some mode := geom.route row | throw s!"missing middle cubic route at {row}, level {geom.level}"
  let ringDim := 2^geom.ringBits
  checkMiddleRoute entry mode ringDim pos
  unless geom.rounds == g.tau0Vars && geom.rowBits == g.tau1Vars && geom.setupWords == rank*pos*ringDim &&
      (← field fold ["params","payload_mode"]) == Json.str "Compressed" &&
      (← field fold ["params","ring_relation_mode"]) == Json.str "ReducedEvaluation" &&
      (← entry.getObjVal? "setup_natural_len") == Json.null &&
      (← field entry ["opening","opening_method"]) == Json.str "EvaluationTrace" &&
      (← natAt entry ["profile","group","num_vars"]) == numVars &&
      (← natAt entry ["profile","group","num_polynomials"]) == 1 &&
      (← natAt entry ["profile","outer_slice_count"]) == 1 &&
      (← natAt entry ["profile","blocks","positions_per_block"]) == pos &&
      (← natAt entry ["profile","blocks","live_blocks"]) == blocks &&
      (← natAt entry ["opening","num_digits_open"]) == depth &&
      (← natAt entry ["opening","log_basis_open"]) == basis &&
      (← natAt entry ["opening","num_digits_fold"]) == foldDigits &&
      (← natAt entry ["profile","inner","digits","num_digits"]) == 1 &&
      (← natAt entry ["profile","outer","digits","log_basis"]) == basis &&
      (← natAt entry ["profile","outer","digits","num_digits"]) == depth &&
      (← natAt entry ["profile","inner","matrix","output_rank"]) == rank &&
      (← natAt entry ["profile","inner","matrix","input_width"]) == pos &&
      (← natAt entry ["profile","outer","matrix","output_rank"]) == outerRank &&
      (← natAt entry ["profile","outer","matrix","input_width"]) == blocks*depth*rank &&
      (← natAt entry ["profile","outer","matrix","sis_table_key","ring_dimension"]) == ringDim &&
      (← natAt fold ["params","open_matrix","output_rank"]) == openRank &&
      (← natAt fold ["params","open_matrix","input_width"]) == blocks*depth &&
      (← natAt fold ["params","open_matrix","sis_table_key","ring_dimension"]) == ringDim &&
      (← integer fold "output_witness_len") == outWitness do
    throw s!"middle cubic geometry differs at {row}, level {geom.level}"

private def checkMiddleCubic (row : Nat × Nat) (level : Nat) (fold : Json) (entries : Array Json)
    (g : AkitaRecursiveSwitch.Shape) : Except String Unit := do
  let #[entry] := entries | throw "middle cubic expects one group"
  let natAt := fun v keys => (field v keys).bind Json.getNat?
  match row with
  | (26,27) | (27,28) =>
    let packed := level == 3
    let method ← field entry ["opening","opening_method"]
    let mode := if packed then "QuotientLift" else "ReducedEvaluation"
    let blocks := if packed then 23 else 8
    let rank := if packed then 5 else 4
    let depth := if packed then 16 else 13
    let basis := if packed then 4 else 5
    unless (← field fold ["params","payload_mode"]) == Json.str "Compressed" &&
        (← field fold ["params","ring_relation_mode"]) == Json.str mode && (← entry.getObjVal? "setup_natural_len") == Json.null &&
        (if packed then (field method ["SubringCoefficientPacking","challenge_subring_dimension"]).toOption == some (toJson 64)
         else method == Json.str "EvaluationTrace") &&
        (← natAt entry ["profile","group","num_vars"]) == (if packed then 21 else 19) &&
        (← natAt entry ["profile","group","num_polynomials"]) == 1 && (← natAt entry ["profile","outer_slice_count"]) == 1 &&
        (← natAt entry ["profile","blocks","positions_per_block"]) == 512 && (← natAt entry ["profile","blocks","live_blocks"]) == blocks &&
        (← natAt entry ["opening","num_digits_open"]) == depth && (← natAt entry ["opening","log_basis_open"]) == basis &&
        (← natAt entry ["opening","num_digits_fold"]) == (if packed then 3 else 2) &&
        (← natAt entry ["profile","inner","matrix","security_route","Linf","ring_dimension"]) == 128 &&
        (← natAt entry ["profile","inner","matrix","output_rank"]) == rank && (← natAt entry ["profile","inner","matrix","input_width"]) == 512 &&
        (← natAt entry ["profile","outer","matrix","output_rank"]) == 1 && (← natAt entry ["profile","outer","matrix","input_width"]) == blocks*depth*rank &&
        (← natAt fold ["params","open_matrix","output_rank"]) == 1 && (← natAt fold ["params","open_matrix","input_width"]) == blocks*depth &&
        (← natAt fold ["params","open_matrix","sis_table_key","ring_dimension"]) == 128 &&
        (← natAt entry ["profile","outer","matrix","sis_table_key","ring_dimension"]) == 128 &&
        (← integer fold "output_witness_len") == (if packed then 523264 else 222208) do
      throw s!"middle cubic geometry differs at {row}, level {level}"
  | (28,29) | (29,29) =>
    if level == 3 then
      let l := AkitaV29MiddleCubic.thirdLayout
      checkEvalMiddle row fold entry g AkitaV29MiddleCubic.third l.rank (2^l.positionBits) l.blocks
        l.opening.depth l.opening.logBasis l.foldDigits 1 1 22 453120
    else
      checkEvalMiddle row fold entry g AkitaV29MiddleCubic.fourth 8 512 14 13 5 3 2 2 19 227712
  | (29,30) =>
    let some (g3,g4) := AkitaRegisteredCubic.v30Layouts row | throw s!"missing v30 layouts at {row}"
    if level == 3 then
      checkEvalMiddle row fold entry g g3 4 512 26 16 4 3 1 1 21 487424
    else
      checkEvalMiddle row fold entry g g4 4 256 15 13 5 2 1 1 19 214912
  | (30,30) =>
    let some (g3,g4) := AkitaRegisteredCubic.v30Layouts row | throw s!"missing v30 layouts at {row}"
    if level == 3 then
      checkEvalMiddle row fold entry g g3 5 512 24 16 4 3 1 1 21 516096
    else
      checkEvalMiddle row fold entry g g4 4 512 8 13 5 2 1 1 19 222208
  | _ => throw s!"unhandled middle cubic row {row}"

private def checkRecursiveLevels (row : ℕ × ℕ) (r : Json) (folds : Array Json) : Except String Unit := do
  let some levels := AkitaRecursiveFold.schedule row | throw s!"missing recursive schedule for {row}"
  let some terminal := levels.getLast? | throw "empty recursive schedule"
  let ordinary := levels.dropLast
  unless ordinary.length == folds.size do throw s!"recursive level count differs at {row}"
  let params ← field r ["schedule","terminal"]
  for ((level,fold),i) in (ordinary.zip folds.toList).zipIdx do
    let entries ← (field fold ["params","groups","entries"]).bind Json.getArr?
    unless level.groups.length == entries.size do throw "recursive group count differs"
    let mut largest := 0
    let mut rows := (← (field fold ["params","open_matrix","output_rank"]).bind Json.getNat?) + 1
    for (group,entry) in level.groups.zip entries.toList do
      let route ← field entry ["profile","inner","matrix","security_route"]
      let expected := AkitaPhysicalNorm.registered row (i+1)
      let actual ← match route.getObjVal? "L2" with
        | .error _ => pure none
        | .ok l2 => do
          let count ← (field l2 ["norm_proof_shape","Direct","physical_response_len"]).bind Json.getNat?
          let opening ← entry.getObjVal? "opening"
          pure (some (AkitaPhysicalNorm.Shape.mk count (2^(← integer opening "log_basis_open"))
            (← integer opening "num_digits_fold")))
      unless actual == expected do throw s!"physical norm shape differs at {row}, level {i+1}"
      let keyPath := if (route.getObjVal? "L2").isOk then ["L2","table_key"] else ["Linf"]
      let ambient ← (field route (keyPath ++ ["ring_dimension"])).bind Json.getNat?
      if expected.isSome && ambient != AkitaPhysicalStageTwo.registeredStride (i+1) then
        throw s!"physical coefficient stride differs at {row}, level {i+1}"
      let method ← field entry ["opening","opening_method"]
      let width ← if method.getStr? == .ok "EvaluationTrace" then pure ambient else
        (field method ["SubringCoefficientPacking","challenge_subring_dimension"]).bind Json.getNat?
      checkRecursiveGroup group (← field entry ["profile","blocks"])
        (← field entry ["opening","fold_challenge_config"]) width ambient
      largest := max largest ambient
      let profile ← entry.getObjVal? "profile"
      let rankA ← (field profile ["inner","matrix","output_rank"]).bind Json.getNat?
      let rankB ← (field profile ["outer","matrix","output_rank"]).bind Json.getNat?
      rows := rows + 1 + rankA + rankB*(← integer profile "outer_slice_count")
    if (← (field fold ["params","payload_mode"]).bind Json.getStr?) == "Compressed" then
      rows := rows + 2*(entries.size+1)
    let some g := AkitaRecursiveSwitch.Shape.forLevel row (i+1) | throw s!"missing ring-switch level {i+1}"
    if i == 0 then
      let some route := AkitaRecursiveStageOne.route row | throw "missing recursive range route"
      let some first := AkitaRecursiveRelation.rows.lookup row | throw "missing recursive compression rows"
      unless entries.size == 2 && first + 4 == rows && g.tau0Vars == route.variables &&
          (← field fold ["params","ring_relation_mode"]) == Json.str "QuotientLift" &&
          (← field fold ["params","payload_mode"]) == Json.str "Compressed" do
        throw s!"first recursive relation or compression mode differs at {row}"
      for entry in entries do
        let basis ← (field entry ["opening","log_basis_open"]).bind Json.getNat?
        let linf ← field entry ["profile","inner","matrix","security_route","Linf"]
        let packed ← (field entry ["opening","opening_method","SubringCoefficientPacking","challenge_subring_dimension"]).bind Json.getNat?
        unless linf.getObj?.isOk && basis == (if route == .basis16 then 4 else 3) && packed == 2^route.low do
          throw s!"recursive digit basis, norm or packing dimension differs at {row}"
    if i == 1 then
      let #[witness] := entries | throw "second fold must have one witness group"
      let method ← field witness ["opening","opening_method"]
      let vars ← (field witness ["profile","group","num_vars"]).bind Json.getNat?
      unless (← field fold ["params","payload_mode"]) == Json.str "Compressed" &&
          (← witness.getObjVal? "setup_natural_len") == Json.null &&
          (← (field witness ["profile","group","num_polynomials"]).bind Json.getNat?) == 1 do
        throw s!"second fold witness group differs at {row}"
      let some range := AkitaRecursiveSecondRange.shape row | throw "missing second-fold range shape"
      let basis ← (field witness ["opening","log_basis_open"]).bind Json.getNat?
      let linf ← field witness ["profile","inner","matrix","security_route","Linf"]
      let inner ← integer linf "ring_dimension"
      let outer ← (field witness ["profile","outer","matrix","sis_table_key","ring_dimension"]).bind Json.getNat?
      let opening ← (field fold ["params","open_matrix","sis_table_key","ring_dimension"]).bind Json.getNat?
      let consistency ← if method == Json.str "EvaluationTrace" then pure inner else
        (field method ["SubringCoefficientPacking","challenge_subring_dimension"]).bind Json.getNat?
      let innerRows ← (field witness ["profile","inner","matrix","output_rank"]).bind Json.getNat?
      let outerRows ← (field witness ["profile","outer","matrix","output_rank"]).bind Json.getNat?
      let openingRows ← (field fold ["params","open_matrix","output_rank"]).bind Json.getNat?
      -- Akita d50f700, `layout/relation_rows.rs::relation_coefficient_block_len`.
      let coefficientModulus := ([(innerRows,inner), (outerRows,outer), (openingRows,opening)].filter (·.1 != 0)).foldl
        (fun d rows => min d rows.2) consistency
      unless linf.getObj?.isOk && basis == (if range.product then 4 else 3) && range.rounds == g.tau0Vars do
        throw s!"second-fold range basis, norm or round count differs at {row}"
      unless coefficientModulus == 2^range.low do
        throw s!"second-fold range equality coefficient width differs at {row}"
      match AkitaRecursiveHandoff.arity row with
      | some n =>
        unless n == vars && (← field method ["SubringCoefficientPacking","challenge_subring_dimension"]) == toJson 64 do
          throw s!"second fold coefficient-packing layout differs at {row}"
      | none =>
        unless row == (30,30) && method == Json.str "EvaluationTrace" do
          throw s!"unexpected second fold opening method at {row}"
    if i == 2 || i == 3 then checkMiddleCubic row (i+1) fold entries g
    let outgoing ← successorWidth folds[i+1]? params
    unless (g.successor.words,g.successor.digestBytes.val) == outgoing &&
        g.alphaBits == Nat.clog 2 (2*largest-1) && g.tau0Vars == Nat.clog 2 (← integer fold "output_witness_len") &&
        g.tau1Vars == Nat.clog 2 rows do
      throw s!"recursive ring-switch payload, work or point geometry differs at {row}, level {i+1}"
  let [g] := terminal.groups | throw "expected one terminal group"
  let width ← (field params ["response_shape","layout","ring_dimension"]).bind Json.getNat?
  checkRecursiveGroup g (← params.getObjVal? "blocks") (← params.getObjVal? "fold_challenge_config") width width
  checkTerminal row params

private def fifthRow (row : Nat × Nat) (params : Json) : Except String Unit := do
  let #[g] ← (field params ["groups","entries"]).bind Json.getArr? | throw "expected one fifth-level raw group"
  let natAt := fun v keys => (field v keys).bind Json.getNat?
  let route ← field g ["profile","inner","matrix","security_route","L2"]
  unless (← field params ["payload_mode"]) == Json.str "Raw" &&
      (← field params ["ring_relation_mode"]) == Json.str "ReducedEvaluation" &&
      (← natAt params ["witness_chunk","num_chunks"]) == 1 && (← natAt params ["witness_chunk","num_activated_levels"]) == 0 &&
      (← field g ["opening","opening_method"]) == Json.str "EvaluationTrace" && (← g.getObjVal? "setup_natural_len") == Json.null &&
      (← natAt g ["profile","blocks","positions_per_block"]) == 512 && (← natAt g ["profile","blocks","live_blocks"]) == 7 &&
      (← natAt g ["profile","group","num_polynomials"]) == 1 && (← natAt g ["profile","outer_slice_count"]) == 1 &&
      (← natAt g ["opening","log_basis_open"]) == 6 && (← natAt g ["opening","num_digits_open"]) == 11 &&
      (← natAt g ["opening","num_digits_fold"]) == 2 && (← natAt g ["profile","inner","digits","num_digits"]) == 1 &&
      (← natAt g ["profile","outer","digits","log_basis"]) == 6 && (← natAt g ["profile","outer","digits","num_digits"]) == 11 &&
      (← natAt g ["profile","inner","matrix","output_rank"]) == 8 && (← natAt g ["profile","inner","matrix","input_width"]) == 512 &&
      (← natAt g ["profile","outer","matrix","output_rank"]) == 3 && (← natAt g ["profile","outer","matrix","input_width"]) == 616 &&
      (← natAt params ["open_matrix","output_rank"]) == 2 && (← natAt params ["open_matrix","input_width"]) == 77 &&
      (← natAt params ["open_matrix","sis_table_key","ring_dimension"]) == 64 &&
      (← natAt g ["profile","outer","matrix","sis_table_key","ring_dimension"]) == 64 &&
      (← natAt route ["table_key","ring_dimension"]) == 64 && (← natAt route ["norm_proof_shape","Direct","physical_response_len"]) == 32768 &&
      AkitaFifthCubic.normCap row == some (← integer route "response_l2_sq_cap") do
    throw s!"fifth raw matrix, trace or direct L2 route differs at {row}"

private def checkRow (r : Json) : Except String (Nat × Nat) := do
  let #[key,w,v] ← (field r ["schedule","root","params","groups","entries"]).bind Json.getArr?
    | throw "expected key, witness and inverse groups"
  let folds ← (field r ["schedule","recursive_folds"]).bind Json.getArr?
  let some next := folds[0]? | throw "missing root successor"
  unless (← (field next ["params","payload_mode"]).bind Json.getStr?) == "Compressed" do
    throw "unexpected successor outer image encoding"
  let root ← field r ["schedule","root","params"]
  unless (← (root.getObjVal? "payload_mode").bind Json.getStr?) == "Compressed" &&
      (← (field root ["open_matrix","output_rank"]).bind Json.getNat?) == 1 &&
      (← (field root ["open_matrix","sis_table_key","ring_dimension"]).bind Json.getNat?) == 256 do
    throw "unexpected root opening payload geometry"
  for g in [key,w,v] do
    let config ← field g ["opening","fold_challenge_config"]
    unless (← integer config "count_pm1") == 31 && (← integer config "count_pm2") == 0 do
      throw "unexpected root sparse coefficient counts"
    unless (← (field g ["opening","opening_method","SubringCoefficientPacking","challenge_subring_dimension"]).bind Json.getNat?) == 128 do
      throw "unexpected root packing subring"
  let vars := fun j => (field j ["profile","group","num_vars"]).bind Json.getNat?
  unless (← vars key) == 30 do throw "unexpected key dimension"
  let row := (← vars w, ← vars v)
  let some fifth := folds[4]? | throw "missing fifth raw fold"
  fifthRow row (← fifth.getObjVal? "params")
  let some last := folds.back? | throw "missing final nonterminal fold"
  let #[group] ← (field last ["params","groups","entries"]).bind Json.getArr?
    | throw "expected one group in the final nonterminal fold"
  let route ← field group ["profile","inner","matrix","security_route","L2"]
  unless (← field group ["opening","opening_method"]) == Json.str "EvaluationTrace" &&
      (← (field group ["profile","blocks","live_blocks"]).bind Json.getNat?) == 7 &&
      (← (field group ["profile","blocks","positions_per_block"]).bind Json.getNat?) == 256 &&
      (← (field group ["opening","num_digits_open"]).bind Json.getNat?) == 11 &&
      (← (field group ["opening","num_digits_fold"]).bind Json.getNat?) == 2 &&
      (← group.getObjVal? "setup_natural_len") == Json.null &&
      (← (field group ["profile","group","num_polynomials"]).bind Json.getNat?) == 1 &&
      (← (field group ["profile","inner","matrix","output_rank"]).bind Json.getNat?) == 8 &&
      (← (field group ["profile","outer","matrix","output_rank"]).bind Json.getNat?) == 3 &&
      (← (field group ["profile","outer_slice_count"]).bind Json.getNat?) == 1 &&
      (← (field group ["profile","outer","matrix","sis_table_key","ring_dimension"]).bind Json.getNat?) == 64 &&
      (← (field last ["params","open_matrix","output_rank"]).bind Json.getNat?) == 2 &&
      (← (field last ["params","open_matrix","sis_table_key","ring_dimension"]).bind Json.getNat?) == 64 do
    throw s!"level-six raw relation or trace-opening row differs at {row}"
  unless (← field last ["params","ring_relation_mode"]) == Json.str "ReducedEvaluation" &&
      (← (field last ["params","witness_chunk","num_chunks"]).bind Json.getNat?) == 1 &&
      (← (field last ["params","witness_chunk","num_activated_levels"]).bind Json.getNat?) == 0 &&
      (← (field last ["params","open_matrix","input_width"]).bind Json.getNat?) == 77 &&
      (← (field group ["profile","inner","matrix","input_width"]).bind Json.getNat?) == 256 &&
      (← (field group ["profile","outer","matrix","input_width"]).bind Json.getNat?) == 616 &&
      (← (field group ["profile","inner","digits","num_digits"]).bind Json.getNat?) == 1 &&
      (← (field group ["profile","outer","digits","num_digits"]).bind Json.getNat?) == 11 &&
      (← (field group ["profile","outer","digits","log_basis"]).bind Json.getNat?) == 6 do
    throw s!"level-six reduced matrix layout differs at {row}"
  unless AkitaTerminalPhysicalRange.normCap row == some (← integer route "response_l2_sq_cap") &&
      (← (field route ["norm_proof_shape","Direct","physical_response_len"]).bind Json.getNat?) == 16384 &&
      (← (field last ["params","payload_mode"]).bind Json.getStr?) == "Raw" &&
      (← (field group ["opening","log_basis_open"]).bind Json.getNat?) == 6 &&
      (← (field route ["table_key","ring_dimension"]).bind Json.getNat?) == 64 do
    throw s!"level-six direct physical norm route differs at {row}"
  checkRecursiveLevels row r folds
  let some (slot,_) := AkitaStageThree.schedule.lookup row | throw s!"missing ordinary setup slot at {row}"
  let #[setupGroup,witnessGroup] ← (field next ["params","groups","entries"]).bind Json.getArr?
    | throw s!"expected the setup and witness successor groups at {row}"
  unless (← integer setupGroup "setup_natural_len") == slot.naturalLength &&
      (← vars setupGroup) == slot.rounds && (← witnessGroup.getObjVal? "setup_natural_len") == Json.null do
    throw s!"setup-prefix slot differs from the registered successor at {row}"
  let some (wp,vp) := CompressedProfile.catalog.lookup row | throw s!"unregistered Akita row {row}"
  let some shape := AkitaRingSwitch.shape row | throw s!"missing ring-switch geometry at {row}"
  let ownOpening ← v.getObjVal? "opening"
  let innerRoute ← field v ["profile","inner","matrix","security_route","Linf"]
  unless (← integer ownOpening "log_basis_open") == 3 && innerRoute.getObj?.isOk &&
      shape.tau0Vars == (if row = (30,30) then 29 else 28) do
    throw s!"unexpected Stage 1 digit basis, inner security route or round count at {row}"
  let output ← (field r ["schedule","root","output_witness_len"]).bind Json.getNat?
  unless (← (root.getObjVal? "ring_relation_mode").bind Json.getStr?) == "QuotientLift" &&
      output == shape.liveCoefficients && (← integer next "input_witness_len") == output &&
      shape.relationRows == AkitaRelationClaim.start wp vp + 5 do
    throw s!"ring-switch geometry differs at {row}"
  unless (← (key.getObjVal? "profile").bind profileHeader) == CompressedProfile.header CompressedProfile.key30 do
    throw s!"key commitment profile differs at row {row}"
  for (entry,p,other) in [(w,wp,vp),(v,vp,wp)] do
    let head ← (entry.getObjVal? "profile").bind profileHeader
    unless head == CompressedProfile.header p do throw s!"commitment profile differs at row {row}"
    let bytes := head ++ List.replicate 256 0
    unless (CompressedProfile.read p bytes).isSome do throw s!"refused canonical commitment at row {row}"
    let badCoefficient := head ++ List.replicate 248 0 ++ wordBytes 8 ProtogaLattice.Params.v1Modulus
    unless (CompressedProfile.read other bytes).isNone &&
        [bytes.drop 1, bytes ++ [0], badCoefficient].all (fun bs => (CompressedProfile.read p bs).isNone) do
      throw s!"accepted a mismatched or malformed commitment at row {row}"
  return row

private def checkSetupPages : IO Unit := do
  let q := ProtogaLattice.Params.v1Modulus
  let words := [q, q - 1, q + 1, 0, 1]
  let some accepted := AkitaSetupPage.select words 2
    | throw <| IO.userError "setup sampler exhausted before two canonical words"
  unless accepted.toList.map Fin.val == [q - 1, 0] && (AkitaSetupPage.select words 4).isNone do
    throw <| IO.userError "setup sampler mishandled rejected or exhausted words"
  let seed : AkitaSetupPage.Seed := Vector.replicate 32 31
  let some a := AkitaSetupPage.page seed 0 4096 ⟨4096, by decide⟩
    | throw <| IO.userError "Akita setup reference page zero exhausted"
  let some b := AkitaSetupPage.page seed 1 1 ⟨1, by decide⟩
    | throw <| IO.userError "Akita setup reference page one exhausted"
  unless [a[0].val, a[4095].val, b[0].val] ==
      [15459661060209904737, 1106841764157043686, 11841567322073738392] do
    throw <| IO.userError "setup pages disagree with Akita's paged_derivation_golden_vector"
  let slot := AkitaStageThree.Slot.v30
  let padding := slot.naturalLength / AkitaSetupPage.pageSize
  let some words := AkitaSetupPage.page AkitaSetupPage.fixedSeed padding.toUInt64 8 ⟨3,by decide⟩
    | throw <| IO.userError "padded setup tail exhausted its sample window"
  unless padding == 3840 && padding < AkitaSetupPrefixTable.pageCount slot &&
      words.toList.map Fin.val == [10263183786815163871,18059636284853876090,15280234043891169005] do
    throw <| IO.userError "padded setup tail differs from the native field stream"
  let some all := AkitaSetupPage.deployed 4096
    | throw <| IO.userError "fixed setup exhausted a registered page"
  -- Akita d50f700, derive_public_matrix_prefix::<Prime64Offset59>(65536, &sample_akita_setup_seed()).
  let digest := AkitaCommitmentDigest.sha3_256 (all.toList.flatMap fun (x : AkitaSetupPage.Coefficient) => wordBytes 8 x.val)
  unless all.size == 65536 && digest ==
      [77,122,92,232,20,192,161,146,11,36,81,70,133,123,19,159,
       240,15,48,102,232,131,6,72,60,160,7,202,113,68,199,233] do
    throw <| IO.userError "deployed setup differs from Akita's 65,536 canonical coefficients"

open CompressedArgument AkitaRecursiveExtension in
private def checkExtensionSegment : IO Unit := do
  let bytes := (← IO.FS.readBinFile "../vectors/compressed/akita_extension_segment.bin").data.toList
  let size := wordValue (bytes.take 8)
  let raw := (bytes.drop 8).take size
  let some fields := (element.vector 53).decode (bytes.drop (8+size))
    | throw <| IO.userError "invalid native EOR fixture"
  let point : List E := (List.range 24).map fun i => ⟨Fin.ofNat _ (7+2*i),Fin.ofNat _ (3+5*i)⟩
  let session := "pgl-key30-30-level2-eor-synthetic".toUTF8.toList
  let some initial := AkitaRootSponge.squeezeState (AkitaRootSponge.sessionId ++ AkitaRootSponge.frame session)
    | throw <| IO.userError "invalid standalone EOR session"
  let w := fields 0
  let state := AkitaSumcheckWire.absorbElement initial 0 w
  let some p := AkitaRecursiveExtension.read point w state raw | throw <| IO.userError "native EOR rejected"
  let rho := p.trace.rounds.map (·.challenge)
  let some next := AkitaRingSwitch.decodePoint 1 4 (Keccak.rateBytes 32 (Keccak.keccakF p.cursor.state))
    | throw <| IO.userError "empty EOR challenge pool after the transformed point"
  unless size = raw.length && p.remaining.isEmpty && rho.length == 23 && p.cursor.lane == 16 &&
      [w,p.eta,p.input,p.output,p.weight] ++ rho ++ p.point ++ next == List.ofFn fields do
    throw <| IO.userError "EOR target, factor, points or post-point transcript differ from Akita"
  unless (AkitaRecursiveExtension.read point (w+1) state raw).isNone &&
      (AkitaRecursiveExtension.read point w state (raw.take (size-16) ++ element.encode (p.output+1))).isNone &&
      (AkitaRecursiveExtension.read point w state raw.dropLast).isNone do
    throw <| IO.userError "EOR accepted a changed parent claim, changed output or truncated proof"

private def checkFrequencyTable : IO Unit := do
  let freq := AkitaRecursiveNorm.table 64
  let words := freq.roots.toList.map Prod.fst ++ freq.roots.toList.map Prod.snd
  let raw := words.flatMap fun x => wordBytes 8 (x % 2^64).toNat
  -- Akita d50f700, `akita-challenges/src/sampler/op_norm/static_base.rs`, cos then sin as little-endian i64.
  unless freq.error == 1 && AkitaCommitmentDigest.sha3_256 raw ==
      [206,241,230,20,166,183,145,132,49,225,241,10,94,145,61,244,
       116,224,39,173,243,248,216,185,125,61,51,204,191,121,15,127] do
    throw <| IO.userError "the D64 frequency table differs from Akita’s native constants"

private def parseMsisMatrix (m : Json) : Except String AkitaKey30Instances.Instance := do
  let rank ← integer m "output_rank"
  let width ← integer m "input_width"
  match m.getObjVal? "security_route" with
  | .ok sr =>
    match sr.getObjVal? "Linf" with
    | .ok k =>
      return ⟨← integer k "ring_dimension", rank, width, false, ← integer k "coeff_linf_bound"⟩
    | .error _ =>
      let tk ← field sr ["L2","table_key"]
      return ⟨← integer tk "ring_dimension", rank, width, true, ← integer tk "collision_l2_sq"⟩
  | .error _ =>
    let k ← m.getObjVal? "sis_table_key"
    return ⟨← integer k "ring_dimension", rank, width, false, ← integer k "coeff_linf_bound"⟩

private def rowMsisInstances (r : Json) : Except String (List AkitaKey30Instances.Instance) := do
  let mut acc : List AkitaKey30Instances.Instance := []
  let root ← field r ["schedule","root","params"]
  acc := (← parseMsisMatrix (← root.getObjVal? "open_matrix")) :: acc
  for e in ← (field root ["groups","entries"]).bind Json.getArr? do
    acc := (← parseMsisMatrix (← field e ["profile","inner","matrix"])) :: acc
    acc := (← parseMsisMatrix (← field e ["profile","outer","matrix"])) :: acc
  for f in ← (field r ["schedule","recursive_folds"]).bind Json.getArr? do
    let fp ← f.getObjVal? "params"
    acc := (← parseMsisMatrix (← fp.getObjVal? "open_matrix")) :: acc
    for e in ← (field fp ["groups","entries"]).bind Json.getArr? do
      acc := (← parseMsisMatrix (← field e ["profile","inner","matrix"])) :: acc
      acc := (← parseMsisMatrix (← field e ["profile","outer","matrix"])) :: acc
  acc := (← parseMsisMatrix (← field r ["schedule","terminal","inner","matrix"])) :: acc
  return acc

def main : IO Unit := do
  checkFrequencyTable
  checkExtensionSegment
  checkSetupPages
  let mut rows := []
  let mut msis : List AkitaKey30Instances.Instance := []
  for v in [27,28,29,30] do
    let name := s!"../crates/protogalattice/artifacts/key30_v{v}.aks"
    let doc ← IO.ofExcept <| Json.parse (← IO.FS.readFile name)
    let entries ← IO.ofExcept <| (doc.getObjVal? "rows").bind Json.getArr?
    rows := rows ++ (← IO.ofExcept <| entries.toList.mapM checkRow)
    for entry in entries.toList do
      msis := msis ++ (← IO.ofExcept <| rowMsisInstances entry)
  unless rows.Perm CompressedSchedule.rows do
    throw <| IO.userError "the four pinned files and Lean enumerate different schedule rows"
  unless msis.eraseDups.Perm AkitaKey30Instances.allInstances do
    throw <| IO.userError "the four pinned files and Lean enumerate different Akita MSIS instances"
