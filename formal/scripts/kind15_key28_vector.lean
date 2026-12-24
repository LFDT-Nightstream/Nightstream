import ProtogaLattice.Implementation.Folding.Lane.Computation.Key28Checks
import ProtogaLattice.Proofs.IVC.Key28EndToEnd
import Lean.Data.Json.Parser

/-!
# Replay the two-step Rust key28 kind-15 vector on row `(26, 27)`

Lean checks the pinned VK2, state transitions, canonical proof bytes, Poseidon2 replay and session.
It verifies the 24 fresh, 26 main and 24 key sum-check rounds and both aggregate terminal equalities.

The executable equations of `Compress.Lane.ClaimCheck` for U₂ (claim 0) and `Compress.Lane.FreshCheck` for u₂ (claim 1) use the assembled key28 F' and `chainApp` rows.
As in `Key28File.Replay.statement`, the commitments and points come from the decoded run and fresh replay.
Each check must reject its own altered named value with the original draws and fresh final value held fixed.

Lean recomputes `matrix_part` from the private terms of those rows and uses it in the main terminal equality.
It compares the round results, claimed sum, row scale, key weight, closed part, matrix part and three opening requests with Rust.
Rust's `verify_lane_ivc_compressed_key28` verifies the Akita opening proof.
-/

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open CompressedArgument CompressionKey Key28File Key28Transcript Key28Checks
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance high] Circuit.neZero_64

private def failureMessage : Failure → String
  | .lookup => "lookup challenge lies in the histogram table"
  | .blockPoint => "expected a shared 18-coordinate block point"
  | .runningClaim => "ClaimCheck rejected U_2"
  | .freshClaim => "FreshCheck rejected u_2"

private def tamperNamed (named : Named) : Named := fun m h =>
  if m == 0 && h == 0 then named m h + 1 else named m h

private def nibble (c : Char) : Option ℕ :=
  "0123456789abcdef".toList.findIdx? (· == c)

private def hexBytes : List Char → Option Bytes
  | [] => some []
  | x :: y :: xs => do return UInt8.ofNat (16 * (← nibble x) + (← nibble y)) :: (← hexBytes xs)
  | [_] => none

private def elemOf (j : Lean.Json) : Except String E := do
  let a ← j.getArr?
  let #[x, y] := a | throw "expected two extension coordinates"
  let re ← x.getNat?
  let im ← y.getNat?
  if hr : re < ProtogaLattice.Params.v1Modulus then
    if hi : im < ProtogaLattice.Params.v1Modulus then
      return ⟨⟨re, hr⟩, ⟨im, hi⟩⟩
    else throw "noncanonical imaginary coordinate"
  else throw "noncanonical real coordinate"

private def fieldOf (j : Lean.Json) : Except String CompressedPrefix.Field := do
  let n ← j.getNat?
  if h : n < ProtogaLattice.Params.v1Modulus then return ⟨n, h⟩
  else throw "noncanonical field word"

private def stateOf (states : Lean.Json) (i : ℕ) : Except String CompressedPrefix.State := do
  let raw ← (← states.getArrVal? i).getArr?
  let xs ← raw.mapM fun j => do
    let some n := (← j.getStr?).toNat? | throw "invalid state word"
    if h : n < ProtogaLattice.Params.v1Modulus then return (⟨n, h⟩ : CompressedPrefix.Field)
    else throw "noncanonical state word"
  if h : xs.size = 4 then return fun j => xs[j.val]'(h.symm ▸ j.isLt)
  else throw "expected four state words"

private def checkOpening (idx : ℕ) (req : OpeningRequest) (expectedCm : Bytes) (entry : Lean.Json) :
    Except String Unit := do
  let expectedPoint ← (← (← entry.getObjVal? "point").getArr?).toList.mapM elemOf
  let expectedValue ← (entry.getObjVal? "value").bind elemOf
  unless req.commitment == expectedCm do
    throw s!"opening {idx} commitment mismatch"
  unless req.point == expectedPoint do
    throw s!"opening {idx} point mismatch (got len {req.point.length}, expected {expectedPoint.length})"
  unless req.value == expectedValue do
    throw s!"opening {idx} value mismatch"

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/compression_v2_binding"
  let fixture ← IO.ofExcept <| Lean.Json.parse (← IO.FS.readFile (dir / "kind15_key28_real.json"))
  let schema ← IO.ofExcept <| (fixture.getObjVal? "schema").bind Lean.Json.getStr?
  unless schema == "pgl-vectors/compression_v2_binding/kind15_key28_real/v1" do
    throw <| IO.userError s!"unexpected schema {schema}"

  let vkBytes := (← IO.FS.readBinFile "../crates/protogalattice/artifacts/key28.vk").data.toList
  unless vkBytes == key28Bytes do
    throw <| IO.userError "key28.vk differs from Key28Transcript.key28Bytes"
  let some rec := decodeVK2 vkBytes
    | throw <| IO.userError "decodeVK2 rejected key28.vk"
  unless rec.blocks == 2^18 && rec.kappa == 16 && rec.mode == .recursive do
    throw <| IO.userError "key28.vk header fields differ from recursive key28 profile"

  let fileName ← IO.ofExcept <| (fixture.getObjVal? "file").bind Lean.Json.getStr?
  unless fileName == "kind15_key28_real.bin" do throw <| IO.userError "unexpected key28 proof file"
  let original := (← IO.FS.readBinFile (dir / fileName)).data.toList
  let expectedLen ← IO.ofExcept <| (fixture.getObjVal? "final_bytes").bind Lean.Json.getNat?
  unless expectedLen == 116532 do throw <| IO.userError "expected a 116532-byte key28 proof"
  unless original.length == expectedLen do
    throw <| IO.userError s!"proof length {original.length} != {expectedLen}"

  let count ← IO.ofExcept <| (fixture.getObjVal? "steps").bind Lean.Json.getNat?
  unless count == 2 do throw <| IO.userError "expected a two-step run"
  let states ← IO.ofExcept <| fixture.getObjVal? "states"
  let statesArr ← IO.ofExcept <| states.getArr?
  unless statesArr.size == count + 1 do
    throw <| IO.userError s!"expected {count + 1} states, got {statesArr.size}"
  for i in List.range count do
    let z ← IO.ofExcept <| stateOf states i
    let zNext ← IO.ofExcept <| stateOf states (i + 1)
    unless decide (Circuit.chainF z = zNext) do
      throw <| IO.userError s!"reference chainF disagrees at step {i + 1}"
  let z0 ← IO.ofExcept <| stateOf states 0
  let zn ← IO.ofExcept <| stateOf states count

  let leanPkg ← IO.ofExcept <| Lean.Json.parse (← IO.FS.readFile "../vectors/lane_package_key28/fprime_key28.json")
  let leanPpHex ← IO.ofExcept <| ((leanPkg.getObjVal? "golden").bind (·.getObjVal? "pp")).bind Lean.Json.getStr?
  let some leanPp := (hexBytes leanPpHex.toList).bind (word.vector 4).decode
    | throw <| IO.userError "invalid golden.pp in fprime_key28.json"
  let ppArr ← IO.ofExcept <| (← IO.ofExcept <| fixture.getObjVal? "pp").getArr?
  let ppWords ← IO.ofExcept <| ppArr.mapM fieldOf
  let pp : CompressedPrefix.State ←
    if h : ppWords.size = 4 then pure (fun j => ppWords[j.val]'(h.symm ▸ j.isLt))
    else throw <| IO.userError "expected four pp words"
  unless List.ofFn pp == List.ofFn leanPp do
    throw <| IO.userError "fixture pp differs from Lean-emitted lane_package_key28/fprime_key28.json golden.pp"

  let st := twoStep z0 zn
  let key : Key := ⟨rec.commitment, rec.setupPrefixes, rec.commitment.length, 26⟩
  unless key.commitmentBytes == 471 do throw <| IO.userError "expected a 471-byte commitment"
  let ranks : Fin 1 → ℕ := fun _ => 16
  let pps : Fin 1 → CompressedPrefix.State := fun _ => pp

  let some rf := replayRead st key vkBytes ranks pps original
    | throw <| IO.userError "Key28File.replayRead rejected the real Rust key28 kind-15 proof"
  unless Key28File.encode rf.file == original do
    throw <| IO.userError "Key28File.encode changed the real Rust proof bytes"
  unless rf.row == (26, 27) do
    throw <| IO.userError s!"unexpected stock row {rf.row}"

  let sessionArr ← IO.ofExcept <| (← IO.ofExcept <| fixture.getObjVal? "session_words").getArr?
  let sessionWords ← IO.ofExcept <| sessionArr.mapM fieldOf
  unless sessionWords.size == 4 do
    throw <| IO.userError s!"expected four canonical session words, got {sessionWords.size}"
  let nativeSession := "ProtogaLattice/v1/compress/akita".toUTF8.data.toList ++
    sessionWords.toList.flatMap (fun w => wordBytes 8 w.val)
  unless rf.draws.sessionBytes == nativeSession do
    throw <| IO.userError "Lean replayed Akita session differs from Rust"

  let rustFreshFinal ← IO.ofExcept <| (fixture.getObjVal? "fresh_final").bind elemOf
  let some leanFreshFinal := freshRounds rf
    | throw <| IO.userError "Fresh 24-round sum-check rejected"
  unless leanFreshFinal == rustFreshFinal do
    throw <| IO.userError "Fresh sum-check final value differs from Rust"

  let rustClaimedSum ← IO.ofExcept <| (fixture.getObjVal? "claimed_sum").bind elemOf
  let leanClaimedSum := claimedSum rf.file rf.draws
  unless leanClaimedSum == rustClaimedSum do
    throw <| IO.userError "claimedSum differs from Rust"

  let rustMainFinal ← IO.ofExcept <| (fixture.getObjVal? "main_final").bind elemOf
  let some leanMainFinal := mainRounds rf leanClaimedSum
    | throw <| IO.userError "Main 26-round sum-check rejected"
  unless leanMainFinal == rustMainFinal do
    throw <| IO.userError "Main sum-check final value differs from Rust"

  let rustKeyFinal ← IO.ofExcept <| (fixture.getObjVal? "key_final").bind elemOf
  let some leanKeyFinal := keyRounds rf
    | throw <| IO.userError "Key 24-round sum-check rejected"
  unless leanKeyFinal == rustKeyFinal do
    throw <| IO.userError "Key sum-check final value differs from Rust"

  let rustRowScale ← IO.ofExcept <| (fixture.getObjVal? "row_scale").bind elemOf
  let rustKeyWeight ← IO.ofExcept <| (fixture.getObjVal? "key_weight").bind elemOf
  let leanRowScale := rowScale rf
  unless leanRowScale != 0 && leanRowScale == rustRowScale do
    throw <| IO.userError "rowScale 4 omega is zero or differs from Rust"
  let leanKeyWeight := keyWeight rf
  unless leanKeyWeight == rustKeyWeight do
    throw <| IO.userError "key_weight differs from Rust"
  unless leanKeyFinal == keyExpected rf leanRowScale leanKeyWeight do
    throw <| IO.userError "Key terminal equality failed"

  let leanClosed ← IO.ofExcept <| (closedPart rf).mapError failureMessage
  let rustClosed ← IO.ofExcept <| (fixture.getObjVal? "closed_part").bind elemOf
  unless leanClosed == rustClosed do
    throw <| IO.userError "closed_part differs from Rust"

  let rustMatrix ← IO.ofExcept <| (fixture.getObjVal? "matrix_part").bind elemOf
  let (checks, leanMatrix) ← IO.ofExcept <|
    (checkClaimsAndComputeMatrix rf pp leanFreshFinal).mapError failureMessage
  if checks.running (tamperNamed (rf.file.named running)) then
    throw <| IO.userError "ClaimCheck accepted altered named[0]"
  if checks.fresh (tamperNamed (rf.file.named fresh)) then
    throw <| IO.userError "FreshCheck accepted altered named[1]"
  unless leanMatrix == rustMatrix do throw <| IO.userError "matrix_part differs from Rust"
  unless leanMainFinal == mainExpected rf leanMatrix leanClosed do
    throw <| IO.userError "Main terminal equality failed"
  unless passingExec rf pp do
    throw <| IO.userError "Key28Checks.passingExec rejected the real Rust key28 proof"

  let acceptOpening : VerifyOpening := fun _ _ _ _ _ => true
  let some rfExec := ProtogaLattice.Exec.IVC.Key28EndToEnd.verifyTwoStepChainExec
      ProtogaLattice.Exec.CompressedLifecycleGate.EntryPoint.optInKey28
      z0 zn key vkBytes ranks pp acceptOpening original
    | throw <| IO.userError "Key28EndToEnd.verifyTwoStepChainExec (optInKey28) rejected the real Rust key28 proof"
  unless Key28File.encode rfExec.file == original && rfExec.row == (26, 27) do
    throw <| IO.userError "Key28EndToEnd.verifyTwoStepChainExec decoded a different file or row"
  unless (ProtogaLattice.Exec.IVC.Key28EndToEnd.verifyTwoStepChainExec
      ProtogaLattice.Exec.CompressedLifecycleGate.EntryPoint.defaultV1
      z0 zn key vkBytes ranks pp acceptOpening original).isNone do
    throw <| IO.userError "Key28EndToEnd.verifyTwoStepChainExec (defaultV1) accepted a key28 proof"
  let retiredKind16 := original.take 3 ++ [16] ++ original.drop 4
  unless (ProtogaLattice.Exec.IVC.Key28EndToEnd.verifyTwoStepChainExec
      ProtogaLattice.Exec.CompressedLifecycleGate.EntryPoint.optInKey28
      z0 zn key vkBytes ranks pp acceptOpening retiredKind16).isNone do
    throw <| IO.userError "Key28EndToEnd.verifyTwoStepChainExec accepted retired kind 16"
  let rejectOpening : VerifyOpening := fun _ _ _ _ _ => false
  unless (ProtogaLattice.Exec.IVC.Key28EndToEnd.verifyTwoStepChainExec
      ProtogaLattice.Exec.CompressedLifecycleGate.EntryPoint.optInKey28
      z0 zn key vkBytes ranks pp rejectOpening original).isNone do
    throw <| IO.userError "Key28EndToEnd.verifyTwoStepChainExec ignored a failing opening callback"

  let blockPoint : Fin 18 → E := fun i => if i = 0 then 2 else if i = 1 then 1 else 0
  let form : ℕ → E := fun h => if h = 0 ∨ h = 8 then 1 else 0
  let digits := digitWeights blockPoint form
  unless digits.size == 98077 && digits[8]? == some 0 &&
      digits[9]? == some (1 + 2 * 7 ^ 8) && digits[10]? == some 0 do
    throw <| IO.userError "Key28Checks.digitWeights regression failed"
  let sampleRow : Circuit.Row ProtogaLattice.Params.v1Modulus := ⟨0, .var 0, 0, 0⟩
  unless matrixPart [sampleRow] blockPoint form 2 (fun y => if y = 8 then 3 else 0) ==
      2 ^ 18 * 3 * (1 + 2 * 7 ^ 8) do
    throw <| IO.userError "Key28Checks.matrixPart regression failed"

  let reqs := openingRequests rf key.commitment
  let openingsArr ← IO.ofExcept <| (← IO.ofExcept <| fixture.getObjVal? "openings").getArr?
  unless openingsArr.size == 3 do
    throw <| IO.userError "expected three opening entries"
  IO.ofExcept <| checkOpening 0 (reqs 0) key.commitment openingsArr[0]!
  IO.ofExcept <| checkOpening 1 (reqs 1) rf.file.witness.2.val openingsArr[1]!
  IO.ofExcept <| checkOpening 2 (reqs 2) rf.file.inverse.2.val openingsArr[2]!

  let badKind := original.take 3 ++ [14] ++ original.drop 4
  unless (replayRead st key vkBytes ranks pps badKind).isNone do
    throw <| IO.userError "replayRead accepted mutated kind byte"
  unless (replayRead st key vkBytes ranks pps original.dropLast).isNone do
    throw <| IO.userError "replayRead accepted truncated proof"
  let badVk := (vkBytes.headD 0 + 1) :: vkBytes.tail
  unless (replayRead st key badVk ranks pps original).isNone do
    throw <| IO.userError "replayRead accepted mutated VK2 bytes"
  unless (replayRead st key vkBytes (fun _ => 17) pps original).isNone do
    throw <| IO.userError "replayRead accepted wrong rank 17"

  let wrongPp : Fin 1 → CompressedPrefix.State := fun _ j =>
    if j.val == 0 then Fin.ofNat ProtogaLattice.Params.v1Modulus ((pp j).val + 1) else pp j
  let some wrongPpRf := replayRead st key vkBytes ranks wrongPp original
    | throw <| IO.userError "replayRead with altered pp unexpectedly failed syntax"
  unless wrongPpRf.draws.sessionBytes != nativeSession &&
      (checkRounds (wrongPpRf.file.fresh 0) (wrongPpRf.draws.fresh 0).rho 0).isNone &&
      !passingExec wrongPpRf (wrongPp 0) do
    throw <| IO.userError "altered pp failed to invalidate session and fresh sum-check"

  let mutFresh := { rf.file with fresh := fun c i j =>
    if c.val == 0 && i.val == 0 && j.val == 1 then rf.file.fresh c i j + 1 else rf.file.fresh c i j }
  let some mutFreshRf := replayRead st key vkBytes ranks pps (Key28File.encode mutFresh)
    | throw <| IO.userError "mutated fresh proof failed syntax"
  unless mutFreshRf.draws.sessionBytes != nativeSession &&
      (checkRounds (mutFreshRf.file.fresh 0) (mutFreshRf.draws.fresh 0).rho 0).isNone &&
      !passingExec mutFreshRf pp do
    throw <| IO.userError "mutated fresh round failed to invalidate fresh sum-check"

  let mutNamed := { rf.file with named := fun i =>
    if i == running then tamperNamed (rf.file.named i) else rf.file.named i }
  let some mutNamedRf := replayRead st key vkBytes ranks pps (Key28File.encode mutNamed)
    | throw <| IO.userError "mutated named proof failed syntax"
  unless mutNamedRf.draws.sessionBytes != nativeSession &&
      (checkRounds mutNamedRf.file.main.2 mutNamedRf.draws.rho (claimedSum mutNamedRf.file mutNamedRf.draws)).isNone &&
      !passingExec mutNamedRf pp do
    throw <| IO.userError "mutated named value failed to invalidate main sum-check"

  let mutMain := { rf.file with main := ⟨rf.file.main.1, fun i j =>
    if i.val == 0 && j.val == 0 then rf.file.main.2 i j + 1 else rf.file.main.2 i j⟩ }
  let some mutMainRf := replayRead st key vkBytes ranks pps (Key28File.encode mutMain)
    | throw <| IO.userError "mutated main proof failed syntax"
  unless mutMainRf.draws.sessionBytes != nativeSession &&
      (checkRounds mutMainRf.file.main.2 mutMainRf.draws.rho (claimedSum mutMainRf.file mutMainRf.draws)).isNone &&
      !passingExec mutMainRf pp do
    throw <| IO.userError "mutated main round failed to invalidate main sum-check"

  let mutKey := { rf.file with keyRounds := ⟨rf.file.keyRounds.1, fun i j =>
    if i.val == 0 && j.val == 0 then rf.file.keyRounds.2 i j + 1 else rf.file.keyRounds.2 i j⟩ }
  let some mutKeyRf := replayRead st key vkBytes ranks pps (Key28File.encode mutKey)
    | throw <| IO.userError "mutated key proof failed syntax"
  unless mutKeyRf.draws.sessionBytes != nativeSession &&
      (checkRounds mutKeyRf.file.keyRounds.2 mutKeyRf.draws.zeta mutKeyRf.file.keyPart).isNone &&
      !passingExec mutKeyRf pp do
    throw <| IO.userError "mutated key round failed to invalidate key sum-check"

  let mutKeyVal := { rf.file with keyValue := rf.file.keyValue + 1 }
  let some mutKeyValRf := replayRead st key vkBytes ranks pps (Key28File.encode mutKeyVal)
    | throw <| IO.userError "mutated key value failed syntax"
  let some keyFinal := keyRounds mutKeyValRf
    | throw <| IO.userError "mutated key value invalidated key rounds"
  unless mutKeyValRf.draws.sessionBytes != nativeSession && (freshRounds mutKeyValRf).isSome &&
      (mainRounds mutKeyValRf (claimedSum mutKeyValRf.file mutKeyValRf.draws)).isSome &&
      keyFinal != keyExpected mutKeyValRf (rowScale mutKeyValRf) (keyWeight mutKeyValRf) &&
      !passingExec mutKeyValRf pp do
    throw <| IO.userError "mutated key value failed to isolate the key terminal equality"

  let changedWitness := { rf.file with witnessValue := rf.file.witnessValue + 1 }
  let some staleKeyRf := replayRead st key vkBytes ranks pps (Key28File.encode changedWitness)
    | throw <| IO.userError "mutated witness value failed syntax"
  unless staleKeyRf.draws.sessionBytes != nativeSession && (keyRounds staleKeyRf).isNone &&
      !passingExec staleKeyRf pp do
    throw <| IO.userError "mutated witness value failed to invalidate the original key rounds"

  let constantRounds := { changedWitness with keyRounds := ⟨24, fun i =>
    ![rf.file.keyPart / 2 ^ (i.val + 1), 0, 0]⟩ }
  let some constantRf := replayRead st key vkBytes ranks pps (Key28File.encode constantRounds)
    | throw <| IO.userError "constant key rounds failed syntax"
  let some constantFinal := keyRounds constantRf
    | throw <| IO.userError "constant key rounds failed to preserve keyPart"
  let mutWitVal := { constantRounds with
    keyValue := constantFinal / (rowScale constantRf * keyWeight constantRf) }
  let some mutWitValRf := replayRead st key vkBytes ranks pps (Key28File.encode mutWitVal)
    | throw <| IO.userError "mutated witness value failed syntax"
  let some freshFinal := freshRounds mutWitValRf
    | throw <| IO.userError "mutated witness value invalidated fresh rounds"
  let some mainFinal := mainRounds mutWitValRf (claimedSum mutWitValRf.file mutWitValRf.draws)
    | throw <| IO.userError "mutated witness value invalidated main rounds"
  let some keyFinal := keyRounds mutWitValRf
    | throw <| IO.userError "mutated witness value invalidated key rounds"
  let closed ← IO.ofExcept <| (closedPart mutWitValRf).mapError failureMessage
  let (_, matrix) ← IO.ofExcept <|
    (checkClaimsAndComputeMatrix mutWitValRf pp freshFinal).mapError failureMessage
  unless mutWitValRf.draws.sessionBytes != nativeSession && rowScale mutWitValRf != 0 &&
      mainFinal == leanMainFinal && matrix == leanMatrix && closed == leanClosed &&
      keyFinal == keyExpected mutWitValRf (rowScale mutWitValRf) (keyWeight mutWitValRf) &&
      mainFinal != mainExpected mutWitValRf matrix closed && !passingExec mutWitValRf pp do
    throw <| IO.userError "mutated witness value failed to isolate the main terminal equality"

  IO.println "kind15 key28 real vector: key28.vk, 116532-byte Rust proof, Poseidon2 replay, session, \
    24 fresh + 26 main + 24 key sum-check rounds, ClaimCheck, FreshCheck, key_weight, closed_part, \
    matrix_part, passingExec, verifyTwoStepChainExec, 3 opening requests, and 17 rejections passed"
