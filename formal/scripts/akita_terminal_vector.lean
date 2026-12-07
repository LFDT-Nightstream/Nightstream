import ProtogaLattice.Implementation.Compression.Akita.Cubic.FifthCubic
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Handoff.SwitchBinding
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Nonce.Support
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Pool.ChallengeLaw
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Pool.Replay
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Fork.Replay
import Lean.Data.Json

/-! # Native kind-15 terminal checkpoint regression

The checkpoint was captured before `OpeningClaimsLayout::new` in Akita d50f700
`fold/terminal.rs::verify_terminal_suffix`. The duplex snapshot supplies the permutation
state in little-endian words and the absorb position in words. `terminal_v1.json` indexes
the existing honest 64-step `final_v1.bin`; it starts at this supplied checkpoint.
-/

open Lean ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open AkitaTerminalCheck AkitaTerminalReplay CompressedArgument CompressedPrefix

private def elementOf (j : Json) : Except String E := do
  let a ← j.getArr?
  let #[x,y] := a | throw "expected two extension coefficients"
  let re ← x.getNat?
  let im ← y.getNat?
  if hr : re < Params.v1Modulus then
    if hi : im < Params.v1Modulus then return ⟨⟨re,hr⟩,⟨im,hi⟩⟩
    else throw "noncanonical imaginary coefficient"
  else throw "noncanonical real coefficient"

private def encodedState (s : Array UInt64) : AkitaTerminalPoolOrbit.State :=
  let bytes := (Keccak.rateBytes 200 s).toArray
  (fun i => bytes[i.val]!,fun i => bytes[136+i.val]!)

private def cacheState (s : AkitaTerminalPoolOrbit.State) : AkitaTerminalPoolOrbit.State :=
  let rate := Vector.ofFn s.1
  let capacity := Vector.ofFn s.2
  (rate.get,capacity.get)

private def checkOracle (entry : Entrance) (plan : List Run) (budget : ℕ) (input : AkitaTerminalPoolOrbit.State)
    (states : Vector AkitaTerminalPoolOrbit.State 38) (expected : Option (Vector Ring 5)) : Except String Unit := do
  let pairs := (input :: states.toList).zip states.toList
  let answer : RoK.PermQuery AkitaTerminalPoolOrbit.State → AkitaTerminalPoolOrbit.State
    | .inl src => (pairs.find? fun pair => pair.1 == src).map Prod.snd |>.getD input
    | .inr dst => (pairs.find? fun pair => pair.2 == dst).map Prod.fst |>.getD input
  let (result,calls) := (AkitaTerminalSuffixOracle.oracleVerify entry plan 0 budget).runCount answer
  unless calls == 38 && (result.map (fun v => Vector.ofFn v.2.challenges)) == expected do
    throw "terminal oracle verifier returned a different receipt or query count"

private def checkPermutation (entry : Entrance) (plan : List Run) (budget : ℕ) (states : List (Array UInt64)) (input : Array UInt64) (a b : AkitaTerminalPoolGrinding.Tuple)
    (expected : AkitaTerminalPool.Raw) : Except String Unit := do
  let rows := (states.map encodedState).toArray
  if len : rows.size=38 then
    let trajectory : Vector AkitaTerminalPoolOrbit.State 38 := ⟨rows,len⟩
    let some e := AkitaTerminalPoolSimulation.changeRates a b trajectory | throw "could not retarget terminal permutation"
    let changed := trajectory.map (cacheState ∘ e)
    let v := AkitaTerminalPoolSimulation.pack changed
    unless AkitaTerminalPoolFields.message v == expected &&
        AkitaTerminalPoolFields.work v == AkitaTerminalPoolFields.work (AkitaTerminalPoolSimulation.pack trajectory) &&
        AkitaTerminalPoolFields.unused v == AkitaTerminalPoolFields.unused (AkitaTerminalPoolSimulation.pack trajectory) do
      throw "permutation relabeling changed work, unread bytes, or the prescribed raw message"
    unless trajectory.map Prod.snd == changed.map Prod.snd && changed.map e.symm == trajectory &&
        e (encodedState input) == encodedState input do
      throw "permutation relabeling changed capacities, its starting input, or failed its inverse"
    checkOracle entry plan budget (encodedState input) trajectory (some (a.map AkitaTerminalPool.ring))
    checkOracle entry plan budget (encodedState input) changed none
    let some back := AkitaTerminalObservedFork.reroute a b a changed | throw "could not rewind from the observed permutation"
    unless changed.map back == trajectory do
      throw "observed-world rewind failed to recover the recorded squeeze trajectory"
  else throw "wrong number of terminal squeeze states"

private def checkAbsorption (entry : Entrance) (row : Nat × Nat) (p : Prepared) (r : Response)
    (input : Array UInt64) : Except String Unit := do
  let some ext := readExtension entry | throw "terminal scalar extension rejected"
  let some h := AkitaTerminalSuffixOracle.head row p | throw "terminal header rejected"
  let record : AkitaTerminalAbsorption.Record := ⟨⟨ext.recv,ext.rho⟩,h,p⟩
  let t := record.trace
  unless ext.rho.length == 16 && record.words.length == 296 && t.inputs.length == 17 &&
      t.cursor.lane == 9 && t.cursor.state == input && r.eDigest == h.digest do
    throw "terminal absorption trace differs from the native pool input or E digest"
  unless (AkitaTerminalFileEvidence.findCapacity t t).isNone do
    throw "distinct inputs on the terminal absorption trace have a repeated output capacity"
  let changed := record.words.modify 34 (· ^^^ 1)
  unless (AkitaAbsorbedWords.absorb ext.recv changed).cursor.state != input do
    throw "changing the first E coefficient preserved the recorded terminal input"

private def checkPool (entry : Entrance) (plan : List Run) (budget : ℕ) (row : Nat × Nat) (p : Prepared) (r : Response) : Except String Unit := do
  let some start := AkitaTerminalNonceSupport.cursor p | throw "missing terminal group cursor"
  let some fold := AkitaRecursiveFold.readAt row 7 start (p.remaining.drop (8*eFieldElems+32))
    | throw "missing terminal nonces"
  let stream : AkitaFoldResponse.Stream := ⟨AkitaRecursiveFold.afterWork start fold.responseNonce fold.workNonce,8⟩
  let raw := (stream.take (AkitaTerminalPool.group.messageBytes AkitaTerminalPool.count)).1.toArray
  let input := ((start.word fold.responseNonce.val.toUInt64).word fold.workNonce.toUInt64).state
  checkAbsorption entry row p r input
  unless AkitaTerminalPoolReplay.reader Keccak.keccakF (Keccak.rateBytes 136) input ==
      some (Vector.ofFn r.challenges) do
    throw "permutation-parameterized reader differs from the recorded terminal challenges"
  let states := RoK.PermutationWalk.walk Keccak.keccakF input 38
  let rateBytes := states.flatMap (Keccak.rateBytes 136)
  let capacities := states.map fun s => (Keccak.rateBytes 200 s).drop 136
  unless ((rateBytes.drop 8).take 5112).toArray == raw &&
      (rateBytes.drop 5120).length == 48 && (stream.take 5112).2.offset.val == 88 do
    throw "terminal pool window differs from the 38 native permutation outputs"
  unless capacities.Nodup && !capacities.contains ((Keccak.rateBytes 200 input).drop 136) do
    throw "recorded terminal squeeze revisits a capacity"
  if size : raw.size = AkitaTerminalPool.group.messageBytes AkitaTerminalPool.count then
    let msg : AkitaTerminalPool.Raw := ⟨raw,size⟩
    if pass : (AkitaTerminalPool.group.decodePool AkitaTerminalPool.count msg.toList).isSome then
      let good : AkitaTerminalPool.Good := ⟨msg,pass⟩
      let old := AkitaSharedPool.symbols _ _ good
      let boundary : AkitaTerminalFileFork.Boundary := ⟨entry,plan,0,budget⟩
      let rejected := AkitaTerminalFileEvidence.recover boundary (.pure []) old 0 Fin.elim0
      let (receipt,calls) := rejected.runCount (fun _ => encodedState input)
      unless receipt.isNone && calls == 0 do throw "empty suffix produced terminal evidence or queried the permutation"
      unless old.map AkitaTerminalPool.ring == Vector.ofFn r.challenges do
        throw "terminal pool differs from the accepted native challenges"
      unless old[0].val != old[1].val do throw "terminal fixture has equal first two challenges"
      let target := old.set 0 old[1]
      let changed := AkitaTerminalPool.conditionRing target good
      unless AkitaTerminalPool.decodeRing changed.val == some (target.map AkitaTerminalPool.ring) do
        throw "conditioned terminal pool differs from its requested five challenges"
      checkPermutation entry plan budget states input old target changed.val
      let restored := (AkitaSharedPool.reprogram _ _ old target).symm ((AkitaTerminalPool.ringFiberEquiv target).symm changed)
      unless restored.val.toArray == raw do throw "inverse conditioning changed original message bytes"
    else throw "terminal challenge message rejected"
  else throw "terminal challenge message width differs"

private def stateAt (j : Json) (name : String) : Except String (Array UInt64) := do
  let state ← j.getObjValAs? Json name >>= Json.getArr? >>= (·.mapM Json.getNat?)
  return state.map Nat.toUInt64

private def carriedT (j : Json) (proof : Bytes) (row : Nat × Nat) : Except String AkitaTerminalWitness.Checkpoint := do
  let signedAt ← j.getObjValAs? Nat "signed_offset"
  let start ← stateAt j "signed_state"
  let lane ← j.getObjValAs? Nat "signed_lane"
  let some r := AkitaRecursiveFold.readAt row 6 ⟨start,lane⟩ (proof.drop signedAt) | throw "level-six signed groups rejected"
  let atT ← j.getObjValAs? Nat "t_offset"
  unless r.remaining == proof.drop atT && r.continuation.state == (← stateAt j "t_before") &&
      (← j.getObjValAs? Nat "t_before_lane") == 0 do throw "level-six T entrance differs from native"
  let g := AkitaTerminalWitness.lastSwitch
  unless AkitaRecursiveSwitch.Shape.forLevel row 6 == some g do throw "unexpected level-six switch layout"
  let some sw := AkitaRecursiveSwitch.read g r | throw "level-six terminal T or ring switch rejected"
  let after := AkitaRecursiveSwitch.absorb r.continuation.state .terminalT sw.payload
  unless after.state == (← stateAt j "t_after") && after.lane == (← j.getObjValAs? Nat "t_after_lane") do
    throw "terminal T absorption differs from native"
  let replay := AkitaTerminalSwitchBinding.replay r.continuation.state sw
  unless replay.inputs.length == 125 && replay.cursor.state == sw.tau1.continuation.state do
    throw "level-six T replay differs from the five ring-switch permutations after absorption"
  let endAt ← j.getObjValAs? Nat "switch_offset"
  unless sw.tau1.remaining == proof.drop endAt && sw.tau1.continuation.state == (← stateAt j "switch_state") do
    throw "terminal T ring switch differs from native"
  let bad := {r with remaining := List.replicate 8 (255 : UInt8) ++ r.remaining.drop 8}
  if (AkitaRecursiveSwitch.read g bad).isSome then throw "terminal T accepted a noncanonical field"
  return sw

private def fourthFold (j : Json) (proof : Bytes) (row : Nat × Nat) :
    Except String (AkitaRecursiveFold.Checkpoint × AkitaStageTwoReplay.Checkpoint) := do
  let start ← stateAt j "four_signed_state"
  let signedAt ← j.getObjValAs? Nat "four_signed_offset"
  let lane ← j.getObjValAs? Nat "four_signed_lane"
  let some signed := AkitaRecursiveFold.readAt row 4 ⟨start,lane⟩ (proof.drop signedAt)
    | throw "level-four signed fold rejected"
  let cubicAt ← j.getObjValAs? Nat "four_cubic_offset"
  let initial ← stateAt j "four_cubic_state"
  let claim ← j.getObjValAs? Json "four_cubic_input" >>= elementOf
  let some previous := AkitaStageTwoReplay.readClaim 18 (AkitaSumcheckWire.absorbElement initial 0 claim)
    (proof.drop cubicAt) claim | throw "level-four cubic rejected"
  return (signed,previous)

private def previousFold (j : Json) (proof : Bytes) (row : Nat × Nat) :
    Except String (AkitaRecursiveFold.Checkpoint × AkitaStageTwoReplay.Checkpoint × AkitaTerminalRawRelation.Prepared) := do
  let priorAt ← j.getObjValAs? Nat "prior_signed_offset"
  let start ← stateAt j "prior_signed_state"
  let lane ← j.getObjValAs? Nat "prior_signed_lane"
  let some signed := AkitaRecursiveFold.readAt row 5 ⟨start,lane⟩ (proof.drop priorAt) | throw "level-five signed fold rejected"
  let some prior := AkitaRecursiveSwitch.read AkitaTerminalRawRelation.priorShape signed | throw "level-five ring switch rejected"
  let cubicAt ← j.getObjValAs? Nat "prior_cubic_offset"
  let initial ← stateAt j "prior_cubic_state"
  let claim ← j.getObjValAs? Json "prior_cubic_input" >>= elementOf
  let some previous := AkitaStageTwoReplay.readClaim 17 (AkitaSumcheckWire.absorbElement initial 0 claim)
    (proof.drop cubicAt) claim | throw "level-five cubic rejected"
  let point ← j.getObjValAs? Json "level_six_point" >>= Json.getArr? >>= (·.mapM elementOf)
  unless previous.point == point.toList && previous.witness == (← j.getObjValAs? Json "level_six_opening" >>= elementOf) &&
      previous.state == (← stateAt j "level_six_state") &&
      previous.remaining == proof.drop (← j.getObjValAs? Nat "level_six_offset") do
    throw "level-five cubic differs from the native level-six entrance"
  let some p := AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining
    | throw "level-six extension reduction or opening payload rejected"
  unless p.remaining == proof.drop (← j.getObjValAs? Nat "signed_offset") &&
      p.cursor.state == (← stateAt j "signed_state") && p.cursor.lane == (← j.getObjValAs? Nat "signed_lane") do
    throw "level-six opening payload cursor differs from native"
  return (signed,previous,p)

private def checkPhysicalCap (row : Nat × Nat) (sw : AkitaTerminalWitness.Checkpoint) : Except String Unit := do
  let some cap := AkitaTerminalPhysicalRange.normCap row | throw "unregistered physical L2 cap"
  let some p := AkitaRecursiveStageOne.readProduct (AkitaTerminalPhysicalRange.equality sw.tau0.point)
    sw.tau1.continuation.state sw.tau1.remaining | throw "physical L2 product prefix rejected"
  let some leaf := AkitaTerminalPhysicalRange.readQuartic p | throw "physical L2 quartic prefix rejected"
  let norm := wordValue (leaf.remaining.take 16)
  unless 0 < norm && norm ≤ cap do throw "physical L2 fixture norm outside test interval"
  if (AkitaTerminalPhysicalRange.readDirect leaf (norm-1)).isSome then
    throw "accepted the native transcript with a physical L2 cap below its encoded norm"

private def check (j : Json) (proof : Bytes) (steps : Nat) : Except String Unit := do
  let suffixOff ← j.getObjValAs? Nat "suffix_offset"
  let riceOff ← j.getObjValAs? Nat "rice_offset"
  let lane ← j.getObjValAs? Nat "lane"
  let state ← j.getObjValAs? Json "state" >>= Json.getArr? >>= (·.mapM Json.getNat?)
  let opening ← j.getObjValAs? Json "opening" >>= elementOf
  let point ← j.getObjValAs? Json "point" >>= Json.getArr? >>= (·.mapM elementOf)
  let expected ← j.getObjValAs? Json "source" >>= elementOf
  let norm ← j.getObjValAs? Nat "norm"
  let some row := CompressedSchedule.pick [steps] | throw "unsupported kind-15 schedule"
  let sw ← carriedT j proof row
  let cubicAt ← j.getObjValAs? Nat "cubic_offset"
  let initial ← stateAt j "cubic_state"
  let input ← j.getObjValAs? Json "cubic_input" >>= elementOf
  let physical ← j.getObjValAs? Json "physical_l2" >>= elementOf
  let (signed,previous,prepared) ← previousFold j proof row
  let relation := prepared.fields.relation sw.alpha sw.tau1.point
  let openingClaim := prepared.fields.openingClaim sw.tau1.point
  unless relation == (← j.getObjValAs? Json "cubic_relation" >>= elementOf) &&
      openingClaim == (← j.getObjValAs? Json "cubic_opening" >>= elementOf) do
    throw "derived raw relation or evaluation-trace claim differs from native"
  checkPhysicalCap row sw
  let some range := AkitaTerminalPhysicalRange.read row sw | throw "level-six physical L2 replay rejected"
  unless (← j.getObjValAs? Nat "cubic_lane") == 0 && range.physical == physical &&
      range.claim relation openingClaim == input && range.batch.state == initial &&
      range.batch.remaining == proof.drop cubicAt do throw "level-six cubic input differs from native"
  let some cubic := AkitaTerminalHandoff.read range.batch.state range.batch.remaining (range.claim relation openingClaim)
    | throw "level-six cubic replay rejected"
  let entry := AkitaTerminalHandoff.entry row sw cubic false
  let pre := entry.predecessor
  let output ← j.getObjValAs? Json "cubic_output" >>= elementOf
  unless cubic.outputClaim == output &&
      pre.openingPoint == point.toList && entry.opening == opening && entry.remaining == proof.drop suffixOff &&
      entry.cursor.state == state.map Nat.toUInt64 && entry.cursor.lane == lane do
    throw "level-six cubic handoff differs from the native terminal entrance"
  let plan := terminalPlan (openingArity-1)
  let budget := AkitaSetupPage.pageSize
  let some p := eor entry | throw "native terminal EOR rejected"
  unless p.target == expected do throw "terminal target differs from native"
  let matrix ← j.getObjValAs? Json "cubic_matrix_weight" >>= elementOf
  unless cubic.witness * AkitaTerminalCubicOutput.traceWeight prepared sw cubic.point ==
      (← j.getObjValAs? Json "cubic_trace_term" >>= elementOf) &&
      cubic.witness * AkitaTerminalCubicOutput.physicalWeight range cubic.point ==
      (← j.getObjValAs? Json "cubic_physical_term" >>= elementOf) do
    throw "derived trace or physical contribution differs from native"
  let some A := loadMatrix budget | throw "missing terminal matrix"
  let some response := AkitaRecursiveFold.readAt row 6 prepared.cursor prepared.remaining
    | throw "level-six signed response rejected"
  let [g] := response.draws | throw "unexpected signed group count"
  let weights := AkitaTerminalRawMatrix.weights sw.alpha sw.tau1.point cubic.point
  let structured := weights.structured prepared.reduction.point g.supports.toList
  let setup := weights.setup A
  unless structured == (← j.getObjValAs? Json "cubic_matrix_structured" >>= elementOf) &&
      setup == (← j.getObjValAs? Json "cubic_matrix_setup" >>= elementOf) && structured+setup == matrix do
    throw "derived reduced relation-matrix terms differ from native"
  let (fourth,previousFour) ← fourthFold j proof row
  let some (signedFive,cubicFive) := AkitaFifthCubic.read row fourth previousFour budget | throw "level-five cubic rejected"
  unless signedFive.remaining == signed.remaining && signedFive.continuation.state == signed.continuation.state &&
      cubicFive.remaining == previous.remaining && cubicFive.state == previous.state &&
      cubicFive.point == previous.point && cubicFive.witness == previous.witness && cubicFive.outputClaim == previous.outputClaim do
    throw "linked fifth-level signed fold or cubic differs from the native checkpoints"
  let some r := AkitaFifthCubic.verify row fourth previousFour false plan 0 budget
    | throw "linked level-five cubic and terminal suffix rejected"
  let witnessOffset := previousFour.remaining.length - cubicFive.remaining.length - 16
  unless (previousFour.remaining.drop witnessOffset).take 16 == element.encode cubicFive.witness do
    throw "fifth cubic witness offset differs"
  let changedWitness := previousFour.remaining.take witnessOffset ++ element.encode (cubicFive.witness+1) ++ cubicFive.remaining
  if (AkitaFifthCubic.read row fourth {previousFour with remaining := changedWitness} budget).isSome then
    throw "fifth cubic accepted altered final witness bytes"
  let altered := {previousFour with witness := previousFour.witness+1}
  if (AkitaFifthCubic.read row fourth altered budget).isSome then throw "level-five accepted altered predecessor witness"
  if (AkitaTerminalCubicOutput.verify row signed previous (fun _ _ => some (matrix+1)) false plan 0 budget).isSome then
    throw "terminal cubic accepted a changed matrix evaluation"
  checkPool entry plan budget row p r
  unless r.zPayload == proof.drop riceOff do throw "Rice response differs from native"
  let some zs := payload r.zPayload | throw "native terminal Rice response rejected"
  unless normSq zs == norm do throw "terminal squared norm differs from native"
  let response := ringZ zs
  let c : AkitaTerminalFileComparison.Column := ⟨pre,r,1,response,response⟩
  match AkitaTerminalFileComparison.compare A c c with
  | .kernel diff =>
    unless diff 0 == 0 && diff 255 == 0 do throw "equal terminal responses produced different boundary coefficients"
  | .digest _ _ => throw "equal terminal responses produced a digest collision report"
  if (verify {entry with remaining := entry.remaining ++ [0]} plan 0 budget).isSome then
    throw "terminal verifier accepted a trailing proof byte"
  if (verify {entry with opening := opening+1} plan 0 budget).isSome then
    throw "terminal verifier accepted a changed predecessor opening"
  let short := {entry with predecessor := {pre with openingPoint := point.toList.dropLast}}
  if (verify short (terminalPlan (openingArity-2)) 0 budget).isSome then
    throw "terminal verifier accepted an unregistered shorter point and plan"
  if (verify entry plan.dropLast 0 budget).isSome ||
      (verify entry plan 1 budget).isSome ||
      (verify {entry with invalid := true} plan 0 budget).isSome then
    throw "terminal verifier accepted invalid grinding completion"
  let flipFirst (bs : Bytes) : Bytes := match bs with | b :: rest => (b ^^^ 1) :: rest | [] => [1]
  let bumpRing (x : Ring) : Ring := RqC.ofFn fun i => if i.val = 0 then x.coeff i + 1 else x.coeff i
  if (verify {entry with predecessor := {pre with tDigest := flipFirst pre.tDigest}} plan 0 budget).isSome then
    throw "terminal verifier accepted an altered predecessor T digest"
  let badTPrefix : Fin 4 → Rows := fun b i => if b.val = 0 && i.val = 0 then bumpRing (pre.tPrefix b i) else pre.tPrefix b i
  if (verify {entry with predecessor := {pre with tPrefix := badTPrefix}} plan 0 budget).isSome then
    throw "terminal verifier accepted an altered predecessor T prefix"
  let eOff := entry.remaining.length - p.remaining.length
  let eDigestOff := eOff + eFieldElems * 8
  unless (entry.remaining.drop eDigestOff).take 32 == r.eDigest do
    throw "terminal eDigest offset differs from native"
  let badEDigestBytes := entry.remaining.take eDigestOff ++ flipFirst r.eDigest ++ entry.remaining.drop (eDigestOff + 32)
  if (verify {entry with remaining := badEDigestBytes} plan 0 budget).isSome then
    throw "terminal verifier accepted an altered eDigest"
  let newEWord := wordBytes 8 ((r.ePrefix 0 |>.coeff 0) + 1).val
  let badEPrefix : Prefix := fun b => if b.val = 0 then bumpRing (r.ePrefix b) else r.ePrefix b
  let recomputedEDigest := digest (bytes (eLast p {r with ePrefix := badEPrefix} response))
  let badEWithRecomputedDigest := entry.remaining.take eOff ++ newEWord ++
    (entry.remaining.drop (eOff + 8)).take (eFieldElems * 8 - 8) ++ recomputedEDigest ++
    entry.remaining.drop (eDigestOff + 32)
  if (verify {entry with remaining := badEWithRecomputedDigest} plan 0 budget).isSome then
    throw "terminal verifier accepted an altered ePrefix even after recomputing eDigest"
  let zOff := riceOff - suffixOff
  unless entry.remaining.drop zOff == r.zPayload do
    throw "terminal zPayload offset differs from native"
  let badZBytes := entry.remaining.take zOff ++ flipFirst r.zPayload
  if (verify {entry with remaining := badZBytes} plan 0 budget).isSome then
    throw "terminal verifier accepted an altered Rice zPayload"
  let tOff := (← j.getObjValAs? Nat "t_offset") - (proof.length - previousFour.remaining.length)
  let tDigestOff := tOff + tFieldElems * 8
  unless (previousFour.remaining.drop tDigestOff).take 32 == pre.tDigest do
    throw "level-six tDigest offset differs from native"
  let newTWord := wordBytes 8 ((pre.tPrefix 0 0 |>.coeff 0) + 1).val
  let recomputedTDigest := digest ((List.ofFn (tLast {pre with tPrefix := badTPrefix} A r response)).flatMap bytes)
  let badTWithRecomputedDigest := previousFour.remaining.take tOff ++ newTWord ++
    (previousFour.remaining.drop (tOff + 8)).take (tFieldElems * 8 - 8) ++ recomputedTDigest ++
    previousFour.remaining.drop (tDigestOff + 32)
  if (AkitaFifthCubic.verify row fourth {previousFour with remaining := badTWithRecomputedDigest} false plan 0 budget).isSome then
    throw "linked verifier accepted an altered T prefix even after recomputing tDigest"

def main : IO Unit := do
  let dir : System.FilePath := "../vectors/compressed"
  let fixture ← IO.ofExcept <| Json.parse (← IO.FS.readFile (dir / "compressed_v1.json"))
  let steps ← IO.ofExcept <| fixture.getObjValAs? Nat "steps"
  let name ← IO.ofExcept <| fixture.getObjValAs? Json "files" >>= (·.getObjValAs? String "final")
  let proof ← IO.FS.readBinFile (dir / name)
  let checkpoint ← IO.ofExcept <| Json.parse (← IO.FS.readFile (dir / "terminal_v1.json"))
  IO.ofExcept (check checkpoint proof.data.toList steps)
  IO.println "Native 64-step Akita terminal suffix and rejection cases passed"
