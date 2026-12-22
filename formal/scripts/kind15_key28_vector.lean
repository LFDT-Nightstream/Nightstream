import ProtogaLattice.Implementation.Compression.Files.Key28VerifiedFile
import ProtogaLattice.Implementation.Compression.Key.Key28Bytes
import Lean.Data.Json.Parser

/-!
# Replay the two-step Rust key28 kind-15 vector on row `(26, 27)`

Lean checks the pinned VK2, state transitions, canonical proof bytes, Poseidon2 replay and session.
It checks the 24 fresh, 26 main and 24 key sum-check rounds and recomputes the claimed sum, row scale,
key weight, both Eval_K terms and the running histogram contribution to the closed part.
Lean compares the round results, claimed sum, row scale, key weight, total closed part and three opening requests with the Rust vector.
It also tests isolated mutations.
The main terminal equality uses `matrix_part` from Rust's JSON. Lean checks the key terminal equality from the proof and replayed draws.
Rust's `verify_lane_ivc_compressed` checks `FreshCheck`, `ClaimCheck` and the Akita opening proof.
-/

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open ProtogaLattice.Compression
open CompressedArgument CompressionKey Key28File Key28Transcript
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance high] Circuit.neZero_64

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

private def evalKTerm (form : ℕ → E) (omega : E) (claim : Algebra.Use E) (point : List E) : E :=
  let conjugate := Algebra.conjugate 64 (Lib.eqAt (point.take 6))
  let row := ∑ h ∈ Finset.range 64, form h * (omega ^ 16 * conjugate h)
  claim.coefficient * row * Algebra.prefixEquality claim.point claim.blocks (point.drop 6)

private def histogramTerm (counts : Verifier.Slice) (bound : ℕ) (rho : List E)
    (lambda : E) (psi tau : Fin 4 → E) : Except String E := do
  let mut total : E := 0
  for v in [0:2 * bound + 1] do
    let value : E := Verifier.tableValue bound v
    if (List.ofFn tau).contains value then throw "lookup challenge lies in the histogram table"
    let weight := -(lambda * ∑ i, psi i / (tau i - value))
    total := total + Lib.eqAt (rho.take counts.vars) v * weight
  return counts.selector rho * total

/-- Rust `compress::claimed_sum` for key28 (`κ = 16`, 5 named families). -/
private def claimedSum {k span : ℕ} {st : Fin k → Statement}
    (f : File st)
    (d : Draws k (claimCount (CompressedPrefix.Statement.steps ∘ st)) span f.main.1.val f.keyRounds.1.val) : E :=
  let ns := CompressedPrefix.Statement.steps ∘ st
  let target := fun (i : Fin (claimCount ns)) =>
    let (c, running) := claimAt ns i
    let cm := if running then (f.parts c).running.cm else (f.parts c).commitment
    let rows := List.ofFn fun row : Fin 16 =>
      roundValue (fun j : Fin 64 => ⟨(cm row).coeff j, 0⟩) d.delta
    let named := List.ofFn fun family : Fin 5 => roundValue (f.named i family) d.delta
    UPoly.eval d.omega ⟨rows ++ named⟩
  UPoly.eval d.mu ⟨List.ofFn target⟩ + (List.ofFn d.psi).sum *
    (List.ofFn fun i => if (claimAt ns i).2 then d.xi i else 0).sum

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
  let original := (← IO.FS.readBinFile (dir / fileName)).data.toList
  let expectedLen ← IO.ofExcept <| (fixture.getObjVal? "final_bytes").bind Lean.Json.getNat?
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

  let ns : Fin 1 → ℕ := fun _ => 2
  let st : Fin 1 → Statement := fun i => ⟨ns i, z0, zn⟩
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
  let some leanFreshFinal := checkRounds (rf.file.fresh 0) (rf.draws.fresh 0).rho 0
    | throw <| IO.userError "Fresh 24-round sum-check rejected"
  unless leanFreshFinal == rustFreshFinal do
    throw <| IO.userError "Fresh sum-check final value differs from Rust"

  let rustClaimedSum ← IO.ofExcept <| (fixture.getObjVal? "claimed_sum").bind elemOf
  let leanClaimedSum := claimedSum rf.file rf.draws
  unless leanClaimedSum == rustClaimedSum do
    throw <| IO.userError "claimedSum differs from Rust"

  let rustMainFinal ← IO.ofExcept <| (fixture.getObjVal? "main_final").bind elemOf
  let some leanMainFinal := checkRounds rf.file.main.2 rf.draws.rho leanClaimedSum
    | throw <| IO.userError "Main 26-round sum-check rejected"
  unless leanMainFinal == rustMainFinal do
    throw <| IO.userError "Main sum-check final value differs from Rust"

  let rustKeyFinal ← IO.ofExcept <| (fixture.getObjVal? "key_final").bind elemOf
  let some leanKeyFinal := checkRounds rf.file.keyRounds.2 rf.draws.zeta rf.file.keyPart
    | throw <| IO.userError "Key 24-round sum-check rejected"
  unless leanKeyFinal == rustKeyFinal do
    throw <| IO.userError "Key sum-check final value differs from Rust"

  let layout := Key28Schedule.placedLayout rf.row ns
  let rhoList := List.ofFn rf.draws.rho
  let zetaList := List.ofFn rf.draws.zeta
  let form := Algebra.lanes 64 rf.draws.delta (Lib.eqAt (rhoList.take 6))
  let uses := fun i : Fin (claimCount ns) =>
    let w := layout.witness i
    { coefficient := rf.draws.mu ^ i.val * w.selector rhoList
      point := (rhoList.take w.vars).drop 6
      blocks := 2 ^ layout.keyBlockVars : Algebra.Use E }

  let rustRowScale ← IO.ofExcept <| (fixture.getObjVal? "row_scale").bind elemOf
  let rustKeyWeight ← IO.ofExcept <| (fixture.getObjVal? "key_weight").bind elemOf
  let leanRowScale := Algebra.rowScale 4 rf.draws.omega
  unless leanRowScale != 0 && leanRowScale == rustRowScale do
    throw <| IO.userError "rowScale 4 omega is zero or differs from Rust"
  let leanKeyWeight := Algebra.weightAt 64 6 form uses zetaList
  unless leanKeyWeight == rustKeyWeight do
    throw <| IO.userError "key_weight differs from Rust"
  unless leanKeyFinal == leanRowScale * rf.file.keyValue * leanKeyWeight do
    throw <| IO.userError "Key terminal equality failed"

  let running : Fin (claimCount ns) := ⟨0, by decide⟩
  let fresh : Fin (claimCount ns) := ⟨1, by decide⟩
  let runningRow := evalKTerm form rf.draws.omega (uses running) (List.ofFn (rf.file.parts 0).running.r)
  let freshRow := evalKTerm form rf.draws.omega (uses fresh) (List.ofFn (rf.draws.fresh 0).rho)
  let tauE : Fin 4 → E := fun i => ⟨rf.draws.tau i, 0⟩
  let bound := (ns 0 - 1) * 384
  let counts := layout.counts running
  unless counts.vars == 10 do throw <| IO.userError "expected a 10-variable histogram"
  let histogram ← IO.ofExcept <| histogramTerm counts bound rhoList (rf.draws.lambda running) rf.draws.psi tauE
  let leanClosed := runningRow + freshRow + histogram
  let rustClosed ← IO.ofExcept <| (fixture.getObjVal? "closed_part").bind elemOf
  unless leanClosed == rustClosed do
    throw <| IO.userError "closed_part differs from Rust"

  let rustMatrix ← IO.ofExcept <| (fixture.getObjVal? "matrix_part").bind elemOf
  let low := (rhoList.drop layout.spanVars).foldl (fun acc coord => acc * (1 - coord)) 1
  let w0 := layout.witness running
  let sel0 := w0.selector rhoList
  let eq0 := Lib.eqEval ((List.ofFn rf.draws.beta).take w0.vars) (rhoList.take w0.vars)
  let checkTerm := rf.draws.xi running * eq0 * sel0
  let sumTerm := rf.draws.lambda running * sel0
  let mainExpected := rf.file.mainFinal rf.draws.psi tauE low checkTerm sumTerm rustMatrix leanClosed
  unless leanMainFinal == mainExpected do
    throw <| IO.userError "Main terminal equality failed"

  let span := Key28Schedule.tableSpan (List.ofFn ns)
  let zeros := rf.row.2 - span - 2
  let reqs := rf.file.openings key.commitment (Algebra.rowPoint 4 rf.draws.omega) rhoList
    zetaList rf.draws.column span zeros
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
      (checkRounds (wrongPpRf.file.fresh 0) (wrongPpRf.draws.fresh 0).rho 0).isNone do
    throw <| IO.userError "altered pp failed to invalidate session and fresh sum-check"

  let mutFresh := { rf.file with fresh := fun c i j =>
    if c.val == 0 && i.val == 0 && j.val == 1 then rf.file.fresh c i j + 1 else rf.file.fresh c i j }
  let some mutFreshRf := replayRead st key vkBytes ranks pps (Key28File.encode mutFresh)
    | throw <| IO.userError "mutated fresh proof failed syntax"
  unless mutFreshRf.draws.sessionBytes != nativeSession &&
      (checkRounds (mutFreshRf.file.fresh 0) (mutFreshRf.draws.fresh 0).rho 0).isNone do
    throw <| IO.userError "mutated fresh round failed to invalidate fresh sum-check"

  let mutNamed := { rf.file with named := fun i fam lane =>
    if i.val == 0 && fam.val == 0 && lane.val == 0 then rf.file.named i fam lane + 1 else rf.file.named i fam lane }
  let some mutNamedRf := replayRead st key vkBytes ranks pps (Key28File.encode mutNamed)
    | throw <| IO.userError "mutated named proof failed syntax"
  unless mutNamedRf.draws.sessionBytes != nativeSession &&
      (checkRounds mutNamedRf.file.main.2 mutNamedRf.draws.rho (claimedSum mutNamedRf.file mutNamedRf.draws)).isNone do
    throw <| IO.userError "mutated named value failed to invalidate main sum-check"

  let mutMain := { rf.file with main := ⟨rf.file.main.1, fun i j =>
    if i.val == 0 && j.val == 0 then rf.file.main.2 i j + 1 else rf.file.main.2 i j⟩ }
  let some mutMainRf := replayRead st key vkBytes ranks pps (Key28File.encode mutMain)
    | throw <| IO.userError "mutated main proof failed syntax"
  unless mutMainRf.draws.sessionBytes != nativeSession &&
      (checkRounds mutMainRf.file.main.2 mutMainRf.draws.rho (claimedSum mutMainRf.file mutMainRf.draws)).isNone do
    throw <| IO.userError "mutated main round failed to invalidate main sum-check"

  let mutKey := { rf.file with keyRounds := ⟨rf.file.keyRounds.1, fun i j =>
    if i.val == 0 && j.val == 0 then rf.file.keyRounds.2 i j + 1 else rf.file.keyRounds.2 i j⟩ }
  let some mutKeyRf := replayRead st key vkBytes ranks pps (Key28File.encode mutKey)
    | throw <| IO.userError "mutated key proof failed syntax"
  unless mutKeyRf.draws.sessionBytes != nativeSession &&
      (checkRounds mutKeyRf.file.keyRounds.2 mutKeyRf.draws.zeta mutKeyRf.file.keyPart).isNone do
    throw <| IO.userError "mutated key round failed to invalidate key sum-check"

  IO.println "kind15 key28 real vector: key28.vk, 116532-byte Rust proof, Poseidon2 replay, session, 24 fresh + 26 main + 24 key sum-check rounds, key_weight, closed_part, 3 opening requests, and 9 isolated rejections passed"
