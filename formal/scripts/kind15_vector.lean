import ProtogaLattice.Implementation.Export.Circuits.RegisteredLane
import ProtogaLattice.Implementation.Compression.Akita.Registered.Main
import ProtogaLattice.Implementation.Compression.Akita.Recursive.SecondStage.Switch
import ProtogaLattice.Implementation.Compression.Akita.Recursive.Extension
import ProtogaLattice.Implementation.Compression.Akita.RingSwitch.Verifier
import ProtogaLattice.Proofs.Compression.Akita.Recursive.Handoff
import Lean.Data.Json.Parser

/-!
# Read and re-encode the committed Rust kind-15 proof with the v1 Lean codecs

The signed support digests use block and ascending position order from Akita d50f700
`akita_types::draw_group_fold_challenges`. The terminal
weights come from `AkitaStage2Verifier::expected_output_claim` on the same proof.
The native values are read from `vectors/compressed/kind15_native_v1.json`, which
`vectors/akita_terminal_emit.py` writes from that verifier's run on the same proof.
Rust's `the_compressed_vectors_have_their_reasons` exercises the full verifier.
-/

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

private structure Native where
  json : Lean.Json

private def elementOf (j : Lean.Json) : Except String E := do
  let a ← j.getArr?
  let #[x,y] := a | throw "expected two extension coefficients"
  let re ← x.getNat?
  let im ← y.getNat?
  if hr : re < ProtogaLattice.Params.v1Modulus then
    if hi : im < ProtogaLattice.Params.v1Modulus then return ⟨⟨re,hr⟩,⟨im,hi⟩⟩
    else throw "noncanonical imaginary coefficient"
  else throw "noncanonical real coefficient"

private def Native.list {α : Type} (native : Native) (item : Lean.Json → Except String α) (key : String) :
    Except String (List α) := do
  (← (← native.json.getObjVal? key).getArr?).toList.mapM item

private def Native.nat (native : Native) (key : String) : Except String ℕ :=
  (native.json.getObjVal? key).bind Lean.Json.getNat?

private def Native.nats (native : Native) : String → Except String (List ℕ) := native.list Lean.Json.getNat?

private def Native.bytes (native : Native) (key : String) : Except String Bytes := do
  let values ← native.nats key
  unless values.all (· < 256) do throw s!"{key} is not a byte list"
  return values.map UInt8.ofNat

private def Native.ext (native : Native) (key : String) : Except String E :=
  (native.json.getObjVal? key).bind elementOf

private def Native.exts (native : Native) : String → Except String (List E) := native.list elementOf

private def Native.hex (native : Native) (key : String) : Except String String :=
  (native.json.getObjVal? key).bind Lean.Json.getStr?

private def Native.hexes (native : Native) : String → Except String (List String) := native.list Lean.Json.getStr?

private def nonMinimalNonce (wire : Bytes) : Bytes :=
  wire.dropLast ++ (wire.drop (wire.length-1)).map (· + 128) ++ [0]

private def nibble (c : Char) : Option Nat :=
  "0123456789abcdef".toList.findIdx? (· == c)

private def hexBytes : List Char → Option (List UInt8)
  | [] => some []
  | x::y::xs => do return UInt8.ofNat (16 * (← nibble x) + (← nibble y)) :: (← hexBytes xs)
  | [_] => none

private def endpoint (states : Lean.Json) (i : ℕ) : Except String CompressedPrefix.State := do
  let raw ← (← states.getArrVal? i).getArr?
  let xs ← raw.mapM fun j => do
    let some n := (← j.getStr?).toNat? | throw "invalid endpoint word"
    if h : n < ProtogaLattice.Params.v1Modulus then return (⟨n,h⟩ : CompressedPrefix.Field)
    else throw "noncanonical endpoint word"
  if h : xs.size = 4 then return fun j => xs[j.val]'(h.symm ▸ j.isLt)
  else throw "expected four endpoint words"

/-- Rust `compress::claimed_sum` batches the public commitments and named evaluations,
then adds the lookup term for each running claim. -/
private def claimedSum {k span : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
    (arg : Argument steps valid) (parts : Fin k → CompressedPrefix.Part)
    (d : CompressedTranscript.Draws k (claimCount steps) span arg.rounds.1.val arg.keyRounds.1.val) : E :=
  let target := fun (i : Fin (claimCount steps)) =>
    let (c,running) := claimAt steps i
    let cm := if running then (parts c).running.cm else (parts c).commitment
    let rows := List.ofFn fun row : Fin 17 =>
      roundValue (fun j : Fin 64 => ⟨(cm row).coeff j,0⟩) d.delta
    let named := List.ofFn fun family : Fin 5 => roundValue (arg.named i family) d.delta
    UPoly.eval d.omega ⟨rows ++ named⟩
  UPoly.eval d.mu ⟨List.ofFn target⟩ + (List.ofFn d.psi).sum *
    (List.ofFn fun i => if (claimAt steps i).2 then d.xi i else 0).sum

private def rootOf (native : Native) (row : ℕ × ℕ) (req : Fin 3 → OpeningRequest)
    (proof : Bytes) : Except String AkitaRootVerifier.Root := do
  let some root := AkitaRootVerifier.read row req proof | throw "invalid Akita root groups or proof prefix"
  unless (List.ofFn fun i : Fin 3 => (req i).point.length) == [30,27,28] &&
      (List.ofFn fun i : Fin 3 => (req i).value) == (← native.exts "root_openings") do
    throw "Akita root differs from its native statement"
  unless (root.payload 0).val == (← native.nat "root_payload_first") &&
      (root.payload 31).val == (← native.nat "root_payload_last") &&
      root.tail == proof.drop 256 && root.tail.length == (← native.nat "root_tail_remaining") &&
      root.absorbed.length == 1760 do
    throw "native Akita root payload or transcript extent differs"
  unless (AkitaRootPayload.read (proof.take 255)).isNone &&
      (AkitaRootPayload.read (wordBytes 8 ProtogaLattice.Params.v1Modulus ++ proof.drop 8)).isNone do
    throw "noncanonical or truncated Akita root payload"
  return root

private def supportBytes (support : List (ℕ × Int)) : Bytes :=
  UInt8.ofNat support.length :: support.flatMap fun (j,c) => wordBytes 2 j ++ [(Int8.ofInt c).toUInt8]

private def checkHash (name : String) (bytes : Bytes) (expected : String) : Except String Unit := do
  unless some (AkitaCommitmentDigest.sha3_256 bytes) == hexBytes expected.toList do
    throw s!"{name} differs from the native Akita verifier"

/-- Akita d50f700 `NegativeBinarySupport::evaluate_restricted_equality_at_point` on all six key30 artifacts. -/
private def checkBinaryWeights : Except String Unit := do
  let expected : List ((ℕ × ℕ) × E × E) := [
    ((26,27),⟨4771053378445092408,12491505824409330894⟩,⟨487681601503749853,839179843472661516⟩),
    ((27,28),⟨11117166256413219582,8117248297319515428⟩,⟨6081721411912642737,16907513845645124179⟩),
    ((28,29),⟨12226671344810001864,11562429000333220721⟩,⟨11554980004909714924,8806442853806198038⟩),
    ((29,29),⟨16783001144328525767,9094920998331194625⟩,⟨2516546344674532399,13125751587213879928⟩),
    ((29,30),⟨973739670082195701,9037461619329059178⟩,⟨12825265614806115981,681007023556840015⟩),
    ((30,30),⟨3747579829273320831,12528979622857311876⟩,⟨3301767337121130637,15470686997654313150⟩)]
  let check (row : ℕ × ℕ) (level dimensions : ℕ) (weight : (ℕ × ℕ) → E → List E → List E → Option E) (value : E) : Except String Unit := do
    let word := Fin.ofNat ProtogaLattice.Params.v1Modulus
    let x := (List.range dimensions).map fun i => (⟨word (i+2),word (i+4)⟩ : E)
    let y := (List.range dimensions).map fun i => (⟨word (2*i+3),word (i+5)⟩ : E)
    unless weight row (1 : E) x y == some value do
      throw s!"negative-binary support differs at {row}, level {level}"
  for (row,root,child) in expected do
    let g ← (AkitaRingSwitch.shape row).getDM <| throw "missing root geometry"
    let r ← (AkitaRecursiveStageOne.route row).getDM <| throw "missing first-child geometry"
    check row (0 : Nat) g.tau0Vars AkitaBinaryWeight.weight root
    check row (1 : Nat) r.variables AkitaRecursiveCubic.binary child

private def checkChildSwitch (native : Native) (response : AkitaRecursiveFold.Checkpoint)
    (out : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) : Except String Unit := do
  let ⟨g,sw⟩ := out
  let payload := (AkitaRecursiveSwitch.payloadCodec g.successor).encode sw.payload
  checkHash "child successor outer commitment" payload
    (← native.hex "ring1_commitment")
  checkHash "child alpha, tau0 and tau1" ((sw.alpha :: sw.tau0.point ++ sw.tau1.point).flatMap element.encode)
    (← native.hex "ring1_points")
  checkHash "child ring-switch state" (Keccak.rateBytes 200 sw.tau1.continuation.state)
    (← native.hex "ring1_state")
  let nonces := [sw.alphaNonce.val,sw.tau0.nonce.val,sw.tau1.nonce.val]
  unless nonces == (← native.nats "ring1_nonces") && sw.tau0.point.length == 24 && sw.tau1.point.length == 5 &&
      sw.tau1.continuation.offset.val == 104 && sw.tau1.remaining.length == (← native.nat "ring1_remaining") &&
      sw.tau1.remaining == response.remaining.drop (← native.nat "ring1_bytes") &&
      response.remaining == payload ++ nonces.flatMap (AkitaFoldResponseNonce.leb 3) ++ sw.tau1.remaining do
    throw "child ring-switch nonce framing, point arities or remaining proof differ from native"

private def checkChildStages (native : Native) (response : AkitaRecursiveFold.Checkpoint)
    (out : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (c : AkitaRecursiveStageOne.Checkpoint)
    (base : AkitaRecursiveRelation.Base) (input : AkitaRecursiveStageTwo.Checkpoint) : Except String Unit := do
  checkChildSwitch native response out
  let sw := out.2
  let .batched p := c.start | throw "first recursive Stage 1 omitted its product check"
  checkHash "recursive product-round challenges" (p.trace.rounds.flatMap fun r => element.encode r.challenge)
    (← native.hex "stage1_1_product_challenges")
  checkHash "recursive leaf-round challenges" (c.point.flatMap element.encode)
    (← native.hex "stage1_1_challenges")
  checkHash "recursive range-image state" (Keccak.rateBytes 200 c.state)
    (← native.hex "stage1_1_state")
  unless p.nonce.val == (← native.nat "stage1_1_product_nonce") &&
      p.remaining.length == (← native.nat "stage1_1_product_remaining") &&
      c.remaining.length == (← native.nat "stage1_1_remaining") &&
      [p.children 0,p.children 1] == (← native.exts "stage1_1_children") &&
      p.gamma == (← native.ext "stage1_1_gamma") &&
      c.start.claim == (← native.ext "stage1_1_claim") &&
      c.rangeImage == (← native.ext "stage1_1_range_image") &&
      c.start.terminal c.rangeImage == (← native.ext "stage1_1_terminal") &&
      c.remaining == sw.tau1.remaining.drop (← native.nat "stage1_1_bytes") do
    throw "recursive Stage 1 differs from native"
  let pos := c.start.remaining.length - c.remaining.length - 16
  let wrongLeaf := c.start.remaining.take pos ++ element.encode (c.rangeImage+1) ++ c.remaining
  unless (AkitaRecursiveStageOne.readLeaf (.batched {p with remaining := wrongLeaf})).isNone do
    throw "recursive Stage 1 accepted an altered range image"
  let prefixBytes := sw.tau1.remaining.length - p.trace.remaining.length
  let wrongPair := element.encode (p.children 0+1) ++ element.encode (p.children 1)
  let wrongProduct := sw.tau1.remaining.take prefixBytes ++ wrongPair ++ p.trace.remaining.drop 32
  unless (AkitaRecursiveStageOne.prepare .basis16 sw.tau0.point sw.tau1.continuation.state wrongProduct).isNone do
    throw "recursive Stage 1 accepted an altered product claim"
  let relationClaim ← native.ext "stage2_1_relation_claim"
  let openingClaim ← native.ext "stage2_1_opening"
  unless base.relation == relationClaim && base.opening == openingClaim &&
      base.total == relationClaim + openingClaim do
    throw "recursive relation and opening differ from native"
  let mixWire ← native.bytes "stage2_1_mix_wire"
  let binaryWire ← native.bytes "stage2_1_binary_wire"
  unless input.binary.nonce.val == (← native.nat "stage2_1_binary_nonce") &&
      input.batch.nonce.val == (← native.nat "stage2_1_batch_nonce") &&
      input.remaining.length == (← native.nat "stage2_1_remaining") &&
      c.remaining == mixWire ++ input.remaining && mixWire.take binaryWire.length == binaryWire &&
      input.binary.challenge == (← native.ext "stage2_1_binary") &&
      input.batch.challenge == (← native.ext "stage2_1_batch") &&
      input.inputClaim == (← native.ext "stage2_1_input") do
    throw "recursive cubic input or work nonces differ from native"
  checkHash "recursive Stage 2 binary state" (Keccak.rateBytes 200 input.binary.state)
    (← native.hex "stage2_1_binary_state")
  checkHash "recursive Stage 2 beta state" (Keccak.rateBytes 200 input.batch.state)
    (← native.hex "stage2_1_batch_state")
  checkHash "recursive Stage 2 input state" (Keccak.rateBytes 200 input.state)
    (← native.hex "stage2_1_input_state")
  let badNonce := nonMinimalNonce binaryWire ++ mixWire.drop binaryWire.length ++ input.remaining
  unless (AkitaRecursiveStageTwo.read base { c with remaining := badNonce }).isNone do
    throw "recursive cubic input accepted a noncanonical work nonce"

/-- Akita d50f700 `build_compression_relation_weights` and `evaluate_at_point` at level one of each registration. -/
private def checkChildCompression (matrix : Array CompressedPrefix.Field) : Except String Unit := do
  let expected : List ((ℕ × ℕ) × E) := [
    ((26,27),⟨9597654502050826822,16579812757595563787⟩),
    ((27,28),⟨18284259562416799536,5224596175336633992⟩),
    ((28,29),⟨11313369110400484646,4201549312246751210⟩),
    ((29,29),⟨3222397027368123916,16208438964854238675⟩),
    ((29,30),⟨18372268043280572531,3595104029863246140⟩),
    ((30,30),⟨88351918135898248,4108121899715233980⟩)]
  let word := Fin.ofNat ProtogaLattice.Params.v1Modulus
  for (row,value) in expected do
    let some g := AkitaRecursiveSwitch.Shape.forLevel row 1 | throw "missing recursive shape"
    let tau := (List.range g.tau1Vars).map fun i => (⟨word (i+2),word (i+4)⟩ : E)
    let point := (List.range g.tau0Vars).map fun i => (⟨word (2*i+3),word (i+5)⟩ : E)
    unless AkitaRecursiveCompression.weight row matrix ⟨31,37⟩ tau point == some value do
      throw s!"quotient-lift compression weight differs at {row}"

private def checkChildScan (matrix : Array CompressedPrefix.Field) : Except String Unit := do
  let values : List ((ℕ × ℕ) × E) := [((26,27),⟨16845928065454703108,11317701998636320334⟩),
    ((27,28),⟨4514678413707169481,14556886922813696162⟩),
    ((28,29),⟨12895763742627524034,15994828785269709586⟩),
    ((29,29),⟨2959300912837408869,16379245432727567796⟩),
    ((29,30),⟨857030793021398527,11396219221363901335⟩),
    ((30,30),⟨10847015060629628524,5096283752207326406⟩)]
  let alpha : E := ⟨31,37⟩
  let word := Fin.ofNat ProtogaLattice.Params.v1Modulus
  let some base := AkitaRecursiveScan.baseColumns matrix alpha | throw "invalid recursive setup width"
  for (row,expected) in values do
    let some g := AkitaRecursiveSwitch.Shape.forLevel row 1 | throw "missing recursive shape"
    let tau := (List.range g.tau1Vars).map fun i => (⟨word (i+2),word (i+4)⟩ : E)
    let point := (List.range g.tau0Vars).map fun i => (⟨word (2*i+3),word (i+5)⟩ : E)
    unless AkitaRecursiveScan.fromColumns row base alpha tau point == some expected do
      throw s!"direct public setup scan differs at {row}"

private def checkChildCubic (native : Native) (matrix : Array CompressedPrefix.Field) (row : ℕ × ℕ)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (input : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) : Except String Unit := do
  let some terms := AkitaRecursiveMatrix.terms row response sw.alpha sw.tau1.point c.point
    | throw "unable to decode the child relation rows"
  let some scan := AkitaRecursiveScan.scan row matrix sw.alpha sw.tau1.point c.point
    | throw "missing child setup scan"
  let relation := terms.structured + terms.quotient + terms.common*scan
  let nativeRelation ← native.ext "stage2_1_relation"
  unless terms.structured == (← native.ext "stage2_1_structured") &&
      terms.quotient == (← native.ext "stage2_1_quotient") &&
      terms.common == (← native.ext "stage2_1_common") &&
      scan == (← native.ext "stage2_1_scan") &&
      relation == nativeRelation do
    throw "first child ordinary relation matrix differs from native"
  let some packing := AkitaRecursivePacking.weight row batch response sw c | throw "missing recursive coefficient-packing weight"
  let nativePacking ← native.ext "stage2_1_packing"
  unless packing == nativePacking do throw "recursive coefficient-packing weight differs from native"
  let some compression := AkitaRecursiveCompression.weight row matrix sw.alpha sw.tau1.point c.point
    | throw "missing registered recursive quotient-lift weight"
  let linear := relation + packing + compression
  let some binary := AkitaRecursiveCubic.binary row input.binary.challenge one.point c.point
    | throw "missing recursive binary support"
  let nativeCompression ← native.ext "stage2_1_compression"
  unless compression == nativeCompression &&
      linear == nativeRelation + nativePacking + nativeCompression &&
      binary == (← native.ext "stage2_1_binary_weight") &&
      c.witness == (← native.ext "stage2_1_witness") &&
      c.outputClaim == (← native.ext "stage2_1_output") &&
      c.rounds.length == 24 && c.remaining.length == (← native.nat "stage2_1_end_remaining") &&
      input.remaining.drop (← native.nat "stage2_1_bytes") == c.remaining do
    throw "first child's cubic output or terminal frame differs from native"
  checkHash "recursive cubic challenges" (c.point.flatMap element.encode)
    (← native.hex "stage2_1_challenges")
  checkHash "recursive cubic state before witness" (Keccak.rateBytes 200 c.trace.state)
    (← native.hex "stage2_1_trace_state")
  checkHash "recursive cubic state after witness" (Keccak.rateBytes 200 c.state)
    (← native.hex "stage2_1_state")
  let pos := input.remaining.length - c.remaining.length - 16
  let bytes := input.remaining.take pos ++ element.encode (c.witness+1) ++ c.remaining
  let modified := {input with batch := {input.batch with remaining := bytes}}
  let some altered := AkitaRecursiveCubic.read row modified | throw "altered canonical witness failed to decode"
  unless altered.witness == c.witness+1 && !AkitaRecursiveCubic.checkOutput one input altered linear binary &&
      !AkitaRecursiveCubic.checkOutput one input c (linear+1) binary do
    throw "recursive cubic terminal check passed an altered witness or linear weight"

private def checkPackedHandoff (native : Native) (m : AkitaRecursiveHandoff.Batch) (signed : AkitaRecursiveFold.Checkpoint) : Except String Unit := do
  checkHash "level-two inherited point" (m.group.point.flatMap element.encode)
    (← native.hex "level2_point")
  checkHash "level-two inherited commitment" (CompressedProfile.coefficients.encode m.group.commitment)
    (← native.hex "level2_commitment")
  checkHash "level-two received opening payload" (CompressedProfile.coefficients.encode m.openingPayload)
    (← native.hex "level2_payload")
  checkHash "level-two response entry" (Keccak.rateBytes 200 m.cursor.state)
    (← native.hex "fold2_entry_state")
  checkHash "level-two response exit" (Keccak.rateBytes 200 signed.continuation.state)
    (← native.hex "fold2_exit_state")
  let [g] := signed.draws | throw "second fold must have one group"
  checkHash "level-two signed group" (g.supports.toArray.toList.flatMap supportBytes)
    (← native.hex "fold2_signed_supports")
  unless m.group.claim == (← native.ext "level2_claim") &&
      m.cursor.lane == 16 && m.remaining.length == (← native.nat "fold2_entry_remaining") &&
      m.remaining == (← native.bytes "fold2_wire") ++ signed.remaining &&
      signed.responseNonce.val == (← native.nat "fold2_response_nonce") &&
      signed.workNonce == (← native.nat "fold2_work_nonce") && signed.continuation.offset.val == 32 &&
      signed.remaining.length == (← native.nat "fold2_remaining") && g.group.count == 44 do
    throw "second-fold framing or singleton claim differs"

private def checkSecondSwitch (native : Native) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSecondSwitch.Switch) : Except String Unit := do
  checkHash "level-two alpha, tau0 and tau1" ((sw.2.alpha :: sw.2.tau0.point ++ sw.2.tau1.point).flatMap element.encode)
    (← native.hex "ring2_points")
  checkHash "level-two ring-switch state" (Keccak.rateBytes 200 sw.2.tau1.continuation.state)
    (← native.hex "ring2_state")
  let alphaWire ← native.bytes "ring2_alpha_wire"
  unless [sw.2.alphaNonce.val, sw.2.tau0.nonce.val, sw.2.tau1.nonce.val] == (← native.nats "ring2_nonces") &&
      (signed.remaining.drop 256).take alphaWire.length == alphaWire &&
      sw.2.tau0.point.length == 21 && sw.2.tau1.point.length == 4 &&
      sw.2.tau1.remaining.length == (← native.nat "ring2_remaining") &&
      sw.2.tau1.remaining == signed.remaining.drop (← native.nat "ring2_bytes") &&
      sw.2.tau1.continuation.offset.val == 88 do
    throw "second-fold ring-switch framing differs from native"
  let malformed := wordBytes 8 ProtogaLattice.Params.v1Modulus ++ signed.remaining.drop 8
  let nonMinimal := signed.remaining.take 256 ++ nonMinimalNonce alphaWire ++ signed.remaining.drop (256 + alphaWire.length)
  unless (AkitaRecursiveSecondSwitch.read (27,28) {signed with remaining := []}).isNone &&
      (AkitaRecursiveSecondSwitch.read (27,28) {signed with remaining := malformed}).isNone &&
      (AkitaRecursiveSecondSwitch.read (27,28) {signed with remaining := nonMinimal}).isNone do
    throw "second-fold ring switch accepted a truncated, noncanonical or nonminimal encoding"

private def checkSecondRange (native : Native) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws) : Except String Unit := do
  let .batched product := range.start | throw "second-fold fixture did not select the binary product"
  unless product.trace.rounds.length == 21 && range.trace.rounds.length == 21 &&
      product.nonce.val == (← native.nat "stage1_2_product_nonce") &&
      range.rangeImage == (← native.ext "stage1_2_range_image") &&
      range.remaining.length == (← native.nat "stage1_2_remaining") &&
      range.remaining == sw.2.tau1.remaining.drop (← native.nat "stage1_2_bytes") &&
      draws.binary.nonce.val == (← native.nat "stage2_2_binary_nonce") &&
      draws.batch.nonce.val == (← native.nat "stage2_2_batch_nonce") &&
      draws.binary.challenge == (← native.ext "stage2_2_binary") &&
      draws.batch.challenge == (← native.ext "stage2_2_batch") &&
      draws.batch.remaining.length == (← native.nat "stage2_2_remaining") &&
      draws.batch.remaining == range.remaining.drop (← native.nat "stage2_2_mix_bytes") do
    throw "second-fold range replay differs from the committed proof"
  let offset := range.trace.remaining.length
  let raw := sw.2.tau1.remaining.take (sw.2.tau1.remaining.length-offset) ++
    element.encode (range.rangeImage+1) ++ range.remaining
  let altered : AkitaRecursiveSecondSwitch.Switch := ⟨sw.1,{sw.2 with tau1 := {sw.2.tau1 with remaining := raw}}⟩
  unless (AkitaRecursiveSecondRange.read (27,28) altered).isNone do
    throw "second-fold range replay accepted an altered range image"

private def changedCubicWitness (raw : Bytes) (c : AkitaStageTwoReplay.Checkpoint) : Except String Bytes := do
  let offset := raw.length - c.remaining.length - 16
  unless raw.drop offset == element.encode c.witness ++ c.remaining do throw "middle cubic witness offset differs"
  return raw.take offset ++ element.encode (c.witness+1) ++ c.remaining

private def checkMiddleCubics (matrix : Array CompressedPrefix.Field) (row : ℕ × ℕ)
    (next : AkitaRecursiveHandoff.Batch) (response : AkitaRecursiveFold.Checkpoint) : Except String Unit := do
  let some (cm,third) := AkitaMiddleCubic.readThird row matrix next response | throw "third cubic rejected"
  let changed ← changedCubicWitness response.remaining third
  if (AkitaMiddleCubic.readThird row matrix next {response with remaining := changed}).isSome then
    throw "third cubic accepted altered witness bytes"
  let some (_,fourth) := AkitaMiddleCubic.readFourth row matrix cm third | throw "fourth cubic rejected"
  let changed ← changedCubicWitness third.remaining fourth
  if (AkitaMiddleCubic.readFourth row matrix cm {third with remaining := changed}).isSome then
    throw "fourth cubic accepted altered witness bytes"

private def checkSecondCubic (native : Native) (matrix : Array (Fin ProtogaLattice.Params.v1Modulus)) (row : ℕ × ℕ) (batch : AkitaRecursiveHandoff.Batch)
    (signed : AkitaRecursiveFold.Checkpoint) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws) : Except String Unit := do
  let some (input,c,weights) := AkitaRecursiveSecondCubic.checkedPacked matrix row batch signed sw range draws
    | throw "second-fold cubic replay rejected the native fixture"
  unless weights.matrix == (← native.ext "stage2_2_relation") &&
      weights.compression == (← native.ext "stage2_2_compression") &&
      weights.opening == (← native.ext "stage2_2_packing") &&
      AkitaRecursiveSecondCubic.binary row draws.binary.challenge range.point c.point ==
        some (← native.ext "stage2_2_binary_weight") &&
      c.rounds.length == 21 && c.remaining == input.remaining.drop (← native.nat "stage2_2_bytes") &&
      !AkitaRecursiveSecondCubic.checkTerminal row weights range draws {c with witness := c.witness+1} do
    throw "second-fold cubic endpoint differs from the native fixture"
  let some next := AkitaRecursiveSecondCubic.preparePackedNext row sw c | throw "missing third-fold payload"
  let some response := AkitaRecursiveFold.readAt row 3 next.cursor next.remaining | throw "missing third-fold response"
  unless next.cursor.lane == 10 && next.remaining == c.remaining.drop 256 &&
      next.remaining.length == (← native.nat "fold3_entry_remaining") &&
      response.remaining == next.remaining.drop (← native.nat "fold3_nonce_bytes") &&
      response.continuation.offset.val == 104 do
    throw "third-fold response framing differs from native"
  checkMiddleCubics matrix row next response
  checkHash "third signed response entry" (Keccak.rateBytes 200 next.cursor.state)
    (← native.hex "fold3_entry_state")
  checkHash "third signed response exit" (Keccak.rateBytes 200 response.continuation.state)
    (← native.hex "fold3_exit_state")

/-- Akita d50f700 `DirectScan`, `build_reduced_compression_relation_weights`
and `embed_ring_subfield_vector` on the level-two (30,30) geometry. -/
private def checkSecondTraceWeights : Except String Unit := do
  let opening : List E := (List.range 24).map fun i =>
    if i = 6 then 0 else ⟨Fin.ofNat _ (i+2), Fin.ofNat _ (i+4)⟩
  let point : List E := (List.range 21).map fun i => ⟨Fin.ofNat _ (2*i+3), Fin.ofNat _ (i+5)⟩
  let tau : List E := (List.range 4).map fun i => ⟨Fin.ofNat _ (i+2), Fin.ofNat _ (i+4)⟩
  let alpha : E := ⟨23,29⟩
  let matrix := Array.ofFn fun i : Fin 1310720 => Fin.ofNat ProtogaLattice.Params.v1Modulus (31+i.val)
  let supports : List AkitaRecursiveGroups.Support := (List.range 61).map fun i =>
    [(127-i%5,if i%2 = 0 then 1 else -1)]
  unless AkitaRecursiveSecondCubic.Trace.compression matrix alpha tau point == ⟨7193731418761303417,17038567711941569431⟩ &&
      AkitaRecursiveSecondCubic.Trace.matrixEval matrix alpha tau point opening supports == ⟨8586350534655070389,4819219308746967122⟩ &&
      AkitaRecursiveSecondCubic.Trace.unscaled opening point == ⟨8212035507088381724,17828645598584302934⟩ do
    throw "level-two (30,30) trace weights differ from the pinned native calculations"

private def checkStageTwoRounds (native : Native) (key : CompressedTranscript.Key) (session : Bytes) (row : ℕ × ℕ) (root : AkitaRootVerifier.Root) (draw : AkitaRootSponge.Draw)
    (decoded : AkitaFoldChallengeVerifier.Decoded root) (succ : AkitaSuccessor.Checkpoint)
    (points : AkitaRingSwitch.Checkpoint) (one : AkitaStageOne.Checkpoint)
    (input : AkitaStageTwoInput.Checkpoint) : Except String Unit := do
  let some c := AkitaStageTwoReplay.read row input | throw "Akita Stage 2 cubic replay failed"
  let nonces ← native.nats "stage2_0_nonces"
  unless c.rounds.map (fun r => r.nonce.val) == nonces &&
      c.remaining.length == (← native.nat "stage2_0_remaining") &&
      c.remaining == input.remaining.drop (← native.nat "stage2_0_bytes") do
    throw "Akita Stage 2 cubic nonces or witness cursor differ"
  let claims := c.steps.scanl (fun value (b,x) => AkitaStageTwoRounds.advance value b x) input.inputClaim
  checkHash "Stage 2 cubic bodies" (c.rounds.flatMap fun r => (element.vector 3).encode r.body)
    (← native.hex "stage2_0_bodies")
  checkHash "Stage 2 cubic challenges" (c.point.flatMap element.encode)
    (← native.hex "stage2_0_challenges")
  checkHash "Stage 2 intermediate claims" (claims.tail.flatMap element.encode)
    (← native.hex "stage2_0_claims")
  unless c.outputClaim == (← native.ext "stage2_0_output") &&
      c.witness == (← native.ext "stage2_0_witness") do
    throw "Akita Stage 2 output or witness differs"
  let some matrix := AkitaRecursiveMatrixSetup.derive 4096 | throw "failed to derive the two-million-word public matrix"
  let some three := AkitaStageThree.read key row c | throw "ordinary Akita Stage 3 replay failed"
  let expected3 ← native.nats "stage3_0_nonces"
  unless three.trace.rounds.map (fun r => r.nonce.val) == expected3 &&
      three.selected.slot == .v28 && three.selected.ringDimension == 128 &&
      three.remaining.length == (← native.nat "stage3_0_remaining") &&
      three.remaining == c.remaining.drop (← native.nat "stage3_0_bytes") &&
      three.setupClaim == (← native.ext "stage3_0_setup_claim") &&
      three.outputClaim == (← native.ext "stage3_0_output") &&
      three.prefixEval == (← native.ext "stage3_0_prefix") do
    throw "ordinary Stage 3 slot, claims, nonce order or remainder differ"
  checkHash "Stage 3 selected slot" three.selected.slot.bytes (← native.hex "stage3_0_slot")
  checkHash "Stage 3 setup-prefix commitment" (CompressedProfile.coefficients.encode three.selected.commitment)
    (← native.hex "stage3_0_slot_commitment")
  checkHash "Stage 3 slot state" (Keccak.rateBytes 200 (AkitaStageThree.slotState c.state three.selected.slot))
    (← native.hex "stage3_0_slot_state")
  checkHash "Stage 3 round bodies" (three.trace.rounds.flatMap fun r => (element.vector 2).encode r.body)
    (← native.hex "stage3_0_bodies")
  checkHash "Stage 3 challenges" (three.point.flatMap element.encode)
    (← native.hex "stage3_0_challenges")
  checkHash "Stage 3 round state" (Keccak.rateBytes 200 three.trace.state)
    (← native.hex "stage3_0_trace_state")
  checkHash "Stage 3 endpoint state" (Keccak.rateBytes 200 three.state)
    (← native.hex "stage3_0_state")
  let some child := AkitaOrdinaryChild.read row succ c three | throw "child handoff"
  let publicCursor := AkitaOrdinaryChild.publicState three.state child.groups
  let afterPayload := AkitaOrdinaryChild.payloadState publicCursor child.payload
  let (first,second) := child.groups.relationCommitments
  checkHash "relation commitment 0" (CompressedProfile.coefficients.encode first) (← native.hex "child_relation_commitment_0")
  checkHash "relation commitment 1" (CompressedProfile.coefficients.encode second) (← native.hex "child_relation_commitment_1")
  checkHash "ordered two child points and claims" (Keccak.rateBytes 200 publicCursor.state) (← native.hex "child_public_state")
  checkHash "child opening payload" (CompressedProfile.coefficients.encode child.payload) (← native.hex "child_payload")
  checkHash "child opening payload state" (Keccak.rateBytes 200 afterPayload.state) (← native.hex "child_payload_state")
  checkHash "child weighted draw" (Keccak.rateBytes 200 child.state) (← native.hex "child_state")
  unless publicCursor.lane == 6 && afterPayload.lane == 4 && child.nonce.val == (← native.nat "child_nonce") &&
      child.remaining.length == (← native.nat "child_remaining") &&
      child.remaining == three.remaining.drop (← native.nat "child_bytes") &&
      [child.weights.1,child.weights.2] == (← native.exts "child_weights") &&
      child.target == (← native.ext "child_target") do throw "child input mismatch"
  let some response := AkitaRecursiveFold.child row child | throw "rejected the first child fold response"
  unless response.responseNonce.val == (← native.nat "fold1_response_nonce") &&
      response.workNonce == (← native.nat "fold1_work_nonce") && response.continuation.offset.val == 8 &&
      response.remaining == child.remaining.drop (← native.nat "fold1_nonce_bytes") do
    throw "recursive response nonce or cursor differs from native"
  checkHash "child fold challenges state" (Keccak.rateBytes 200 response.continuation.state)
    (← native.hex "fold1_groups_state")
  let expected := (← native.hexes "fold1_signed_supports").zip (← native.hexes "fold1_ambient_supports")
  unless response.draws.length == expected.length do throw "unexpected recursive challenge group count"
  for (group,hashes) in response.draws.zip expected do
    let supports := group.supports.toList
    checkHash "child signed support" (supports.flatMap supportBytes) hashes.1
    checkHash "child ambient support" (supports.flatMap fun u => supportBytes (group.group.ambient u)) hashes.2
  let suffix := AkitaOrdinarySetup.suffix (fun _ _ _ => true) key row succ points c
  let some queryWeight := suffix.queryWeight three.point | throw "failed to evaluate the registered singleton setup query"
  unless queryWeight == (← native.ext "stage3_0_query_weight") do
    throw "registered singleton setup query differs from native Akita"
  let some relation := AkitaRelationMatrix.weight row decoded succ.alpha points.tau1 c.point three.setupClaim
    | throw "failed to evaluate the ordinary relation matrix"
  let nativeRelation ← native.ext "stage2_0_relation"
  unless relation == nativeRelation do
    throw "Stage 3 input gives a different Stage 2 relation weight"
  let brokenChild : AkitaOrdinaryRoot.Suffix := ⟨fun _ => some queryWeight,fun _ => false⟩
  let shiftedQuery := { suffix with queryWeight := fun _ => some (queryWeight + 1) }
  let matrixCheck := fun suffix => AkitaOrdinaryRoot.matrix suffix key row decoded succ points c
  unless (matrixCheck brokenChild).isNone && (matrixCheck shiftedQuery).isNone do
    throw "ordinary root accepted a rejected child or a changed setup weight"
  let some pack := AkitaRegisteredWeights.packing row root draw decoded succ points c | throw "missing packing layout"
  let some compression := AkitaCompressionLinear.weight row matrix succ.alpha points.tau1 c.point | throw "invalid compression layout"
  let some binary := AkitaBinaryWeight.weight row input.binary.challenge one.point c.point | throw "invalid binary support"
  let nativePacking ← native.ext "stage2_0_packing"
  let nativeCompression ← native.ext "stage2_0_compression"
  unless pack == nativePacking && compression == nativeCompression &&
      binary == (← native.ext "stage2_0_binary_weight") do
    throw "registered Stage 2 weights differ from native Akita"
  checkChildCompression matrix
  checkChildScan matrix
  let childLinear : AkitaRecursiveCubic.Resolve := fun key childRow group actual sw stage base mixed cubic => do
    guard (checkChildStages native actual sw stage base mixed).isOk
    guard (checkChildCubic native matrix childRow group actual sw.2 stage mixed cubic).isOk
    AkitaRecursiveLinear.linear matrix key childRow group actual sw stage base mixed cubic
  let inspectSecond := fun (childRow : ℕ × ℕ) (batch : AkitaRecursiveHandoff.Batch)
      (signed : AkitaRecursiveFold.Checkpoint) => do
    checkPackedHandoff native batch signed
    let some sw := AkitaRecursiveSecondSwitch.read childRow signed | throw "second ring switch failed"
    checkSecondSwitch native signed sw
    let some (range,draws) := AkitaRecursiveSecondRange.readThrough childRow sw | throw "second range failed"
    checkSecondRange native sw range draws
    checkSecondCubic native matrix childRow batch signed sw range draws
  let handoff := AkitaRecursiveHandoff.resolve childLinear fun _ childRow batch signed =>
    (inspectSecond childRow batch signed).isOk
  let childInput := AkitaRecursiveStageTwo.afterStageOne (AkitaRecursiveCubic.afterInput handoff)
  let continuation := AkitaRecursiveSwitch.afterResponse (AkitaRecursiveStageOne.afterSwitch childInput)
  let ordinary := AkitaOrdinaryRoot.relation (AkitaOrdinarySetup.prepare (AkitaRecursiveOpening.afterBatch continuation))
  let resolve := AkitaBinaryWeight.resolve (AkitaRegisteredWeights.linear matrix ordinary)
  let some weights := resolve key row session root draw decoded succ points
      (AkitaRingSwitchVerifier.publicClaim root succ points) one input c | throw "failed to resolve registered Stage 2 weights"
  unless weights == (nativeRelation + nativePacking + nativeCompression,binary) do
    throw "combined Stage 2 linear weight differs from native Akita"
  let accepts := AkitaStageTwoValidator.acceptsWeights one input
  unless accepts c weights do throw "native Stage 2 terminal weights failed the verifier equality"
  unless !accepts c (weights.1 + 1, weights.2) && !accepts c (weights.1, weights.2 + 1) &&
      !accepts {c with witness := c.witness + 1} weights do
    throw "the Stage 2 terminal equality accepted a changed weight or witness"
  checkHash "pre-Stage 2 witness state" (Keccak.rateBytes 200 c.trace.state)
    (← native.hex "stage2_0_trace_state")
  checkHash "post-Stage 2 witness state" (Keccak.rateBytes 200 c.state)
    (← native.hex "stage2_0_state")

private def checkStageTwoInput (native : Native) (root : AkitaRootVerifier.Root) (d : AkitaRootSponge.Draw)
    (t : AkitaRingSwitch.Checkpoint) (scalar : E) (stage : AkitaStageOne.Checkpoint) :
    Except String AkitaStageTwoInput.Checkpoint := do
  let some input := AkitaStageTwoInput.read root d t scalar stage | throw "Akita Stage 2 input replay failed"
  unless input.binary.nonce.val == (← native.nat "stage2_0_binary_nonce") &&
      input.batch.nonce.val == (← native.nat "stage2_0_batch_nonce") &&
      input.binary.challenge == (← native.ext "stage2_0_binary") &&
      input.batch.challenge == (← native.ext "stage2_0_batch") &&
      input.remaining == stage.remaining.drop (← native.nat "stage2_0_mix_bytes") do
    throw "Akita Stage 2 mix challenges or cursor differ"
  checkHash "post-compression binary state" (Keccak.rateBytes 200 input.binary.state)
    (← native.hex "stage2_0_binary_state")
  checkHash "post-Stage 2 batch state" (Keccak.rateBytes 200 input.batch.state)
    (← native.hex "stage2_0_batch_state")
  let rowWeight := ProtogaLattice.Compression.Lib.eqAt t.tau1 (AkitaStageTwoInput.scalarRow root)
  unless rowWeight == (← native.ext "stage2_0_row_weight") &&
      input.openingClaim == (← native.ext "stage2_0_opening") &&
      input.inputClaim == (← native.ext "stage2_0_input") do
    throw "Akita Stage 2 packing weight, opening or initial claim differs"
  checkHash "post-Stage 2 input state" (Keccak.rateBytes 200 input.state)
    (← native.hex "stage2_0_input_state")
  return input

private def checkStageOne (native : Native) (row : ℕ × ℕ) (points : AkitaRingSwitch.Checkpoint) : Except String AkitaStageOne.Checkpoint := do
  let some stage := AkitaStageOne.read row points | throw "Akita Stage 1 replay failed"
  let nonces ← native.nats "stage1_0_nonces"
  let bytes ← native.nat "stage1_0_bytes"
  unless stage.rounds.map (fun r => r.nonce.val) == nonces &&
      stage.remaining == points.remaining.drop bytes &&
      stage.remaining.length == (← native.nat "stage1_0_remaining") do
    throw "Akita Stage 1 round nonces or proof cursor differ"
  checkHash "Stage 1 quartic bodies" (stage.rounds.flatMap fun r => (element.vector 4).encode r.body)
    (← native.hex "stage1_0_bodies")
  checkHash "Stage 1 challenges" (stage.point.flatMap element.encode)
    (← native.hex "stage1_0_challenges")
  checkHash "pre-range-image state" (Keccak.rateBytes 200 stage.trace.state)
    (← native.hex "stage1_0_trace_state")
  checkHash "post-range-image state" (Keccak.rateBytes 200 stage.state)
    (← native.hex "stage1_0_state")
  unless stage.outputClaim == (← native.ext "stage1_0_output") &&
      stage.rangeImage == (← native.ext "stage1_0_range_image") do
    throw "Akita Stage 1 output or range image differs"
  let wrongImage := points.remaining.take (bytes - 16) ++ element.encode (stage.rangeImage + 1) ++ stage.remaining
  let changed := {points with second := {points.second with remaining := wrongImage}}
  unless (AkitaStageOne.read row changed).isNone do throw "accepted a different canonical Stage 1 range image"
  return stage

private def checkSuccessor (native : Native) (key : CompressedTranscript.Key) (session : Bytes) (row : ℕ × ℕ) (root : AkitaRootVerifier.Root) (draw : AkitaRootSponge.Draw)
    (c : AkitaFoldChallengeVerifier.Decoded root) : Except String Unit := do
  let some s := AkitaSuccessor.read c | throw "Akita ring-switch challenge verification failed"
  let alpha ← native.ext "ring0_alpha"
  unless s.nonce.val == (← native.nat "ring0_alpha_nonce") && s.alpha.re.val == alpha.re.val &&
      s.alpha.im.val == alpha.im.val &&
      s.remaining == c.response.remaining.drop (← native.nat "ring0_alpha_bytes") &&
      s.remaining.length == (← native.nat "ring0_alpha_remaining") do
    throw "Akita ring-switch nonce, challenge or proof position differs"
  let rhs := (AkitaRelationImages.images root).rhs (AkitaRelationImages.zeroCount root.profiles.1 root.profiles.2)
  checkHash "relation right-hand side" (rhs.flatMap fun x => wordBytes 8 x.val) (← native.hex "relation0_rhs")
  checkHash "successor outer commitment" (CompressedProfile.coefficients.encode s.payload) (← native.hex "successor0_commitment")
  checkHash "post-ring-switch state" (Keccak.rateBytes 200 s.state) (← native.hex "ring0_alpha_state")
  let some points := AkitaRingSwitch.read row s | throw "Akita ring-switch point replay failed"
  unless points.first.nonce.val == (← native.nat "ring0_tau0_nonce") &&
      points.second.nonce.val == (← native.nat "ring0_tau1_nonce") &&
      points.tau0.length == 28 && points.tau1.length == 6 && points.first.continuation.offset.val == 72 &&
      points.continuation.offset.val == 120 &&
      points.remaining == s.remaining.drop (← native.nat "ring0_tau_bytes") do
    throw "Akita ring-switch points or cursor differ"
  checkHash "tau0" (points.tau0.flatMap element.encode) (← native.hex "ring0_tau0")
  checkHash "tau1" (points.tau1.flatMap element.encode) (← native.hex "ring0_tau1")
  checkHash "post-tau1 state" (Keccak.rateBytes 200 points.continuation.state)
    (← native.hex "ring0_tau1_state")
  let value := AkitaRingSwitchVerifier.publicClaim root s points
  let claim ← native.ext "relation0_claim"
  unless value.re.val == claim.re.val && value.im.val == claim.im.val do
    throw "Akita public relation scalar differs"
  let stage ← checkStageOne native row points
  let input ← checkStageTwoInput native root draw points value stage
  checkStageTwoRounds native key session row root draw c s points stage input

private def checkFoldResponse (native : Native) (key : CompressedTranscript.Key) (session : Bytes) (row : ℕ × ℕ) (root : AkitaRootVerifier.Root) (d : AkitaRootSponge.Draw) : Except String Unit := do
  let some decoded := AkitaFoldChallengeVerifier.decode root d | throw "Akita fold challenge verification failed"
  let r := decoded.response
  let wire ← native.bytes "fold0_wire"
  unless r.responseNonce.val == (← native.nat "fold0_response_nonce") &&
      r.workNonce.val == (← native.nat "fold0_work_nonce") &&
      d.remaining.take wire.length == wire && r.remaining == d.remaining.drop wire.length &&
      r.remaining.length == (← native.nat "fold0_remaining") do
    throw "Akita fold nonces or proof cursor differ"
  let stateBytes := fun (s : Array UInt64) => s.toList.flatMap fun x => wordBytes 8 x.toNat
  checkHash "post-work Keccak state" (stateBytes r.state)
    (← native.hex "fold0_work_state")
  for malformed in [[128,0,50], [0,178,0], [0,128], [0,128,128,8], [128,32,50]] do
    unless (AkitaFoldResponse.replay {d with remaining := malformed}).isNone do
      throw "accepted a noncanonical, out-of-range or truncated fold nonce"
  let groups := decoded.groups
  unless groups.continuation.offset.val == 112 do throw "unexpected post-group sponge cursor"
  checkHash "post-group Keccak state" (stateBytes groups.continuation.state)
    (← native.hex "fold0_groups_state")
  let canonical ← native.hexes "fold0_signed_supports"
  let ambient ← native.hexes "fold0_ambient_supports"
  for i in List.finRange 3 do
    let profile := ![CompressedProfile.key30,root.profiles.1,root.profiles.2] i
    let blocks := ![List.ofFn decoded.key,List.ofFn decoded.witness,List.ofFn decoded.inverse] i
    checkHash s!"group {i} signed support" (blocks.flatMap fun c => supportBytes c.signed) (canonical.getD i.val "")
    checkHash s!"group {i} ambient support"
      (blocks.flatMap fun c => supportBytes (c.ambient profile.inner.dimension)) (ambient.getD i.val "")
  checkSuccessor native key session row root d decoded

set_option compiler.extract_closed false in
def main : IO Unit := do
  IO.ofExcept checkBinaryWeights
  let dir : System.FilePath := "../vectors/compressed"
  let fixture ← IO.ofExcept <| Lean.Json.parse (← IO.FS.readFile (dir / "compressed_v1.json"))
  let native : Native := ⟨← IO.ofExcept <| Lean.Json.parse (← IO.FS.readFile (dir / "kind15_native_v1.json"))⟩
  let count ← IO.ofExcept <| (fixture.getObjVal? "steps").bind Lean.Json.getNat?
  let name ← IO.ofExcept <| do (← (← fixture.getObjVal? "files").getObjVal? "final").getStr?
  let original := (← IO.FS.readBinFile (dir / name)).data.toList
  let size ← IO.ofExcept ((fixture.getObjVal? "final_bytes").bind Lean.Json.getNat?)
  unless count == 64 && size == 118123 && original.length == size do
    throw <| IO.userError "Expected a 64-step kind-15 proof of 118123 bytes"
  let some key := CompressedTranscript.Key.read (← IO.FS.readBinFile "../crates/protogalattice/artifacts/key30.vk").data.toList
    | throw <| IO.userError "Invalid pinned key30 verification key"
  unless key.bytes == CompressedTranscript.key30Bytes do
    throw <| IO.userError "The parsed Rust v1 verification key differs from the registered Lean key bytes"
  let digest ← IO.ofExcept ((fixture.getObjVal? "pp").bind Lean.Json.getStr?)
  let seed ← IO.ofExcept ((fixture.getObjVal? "seed").bind Lean.Json.getStr?)
  let lane ← IO.ofExcept <| Lean.Json.parse (← IO.FS.readFile "../vectors/lane_package/fprime_v1.json")
  let golden ← IO.ofExcept (lane.getObjVal? "golden")
  unless digest == (← IO.ofExcept ((golden.getObjVal? "pp").bind Lean.Json.getStr?)) &&
      seed == (← IO.ofExcept ((golden.getObjVal? "seed").bind Lean.Json.getStr?)) &&
      hexBytes seed.toList == some ScheduledFile.pinnedSeed do
    throw <| IO.userError "The kind-15 parameter digest or seed differs from the registered lane"
  let some digestBytes := hexBytes digest.toList
    | throw <| IO.userError "Invalid parameter digest encoding"
  let some pp := (CompressedArgument.word.vector 4).decode digestBytes
    | throw <| IO.userError "Invalid registered parameter digest"
  unless digestBytes.length == 32 &&
      Duplex.elemsOfBytes (q := ProtogaLattice.Params.v1Modulus) digestBytes == List.ofFn pp do
    throw <| IO.userError "Registered parameter words disagree with the lane digest"
  let states ← IO.ofExcept (fixture.getObjVal? "states")
  for i in List.range count do
    let z ← IO.ofExcept (endpoint states i)
    let successor ← IO.ofExcept (endpoint states (i+1))
    unless decide (Circuit.chainF z = successor) do
      throw <| IO.userError s!"Reference application disagrees with the registered trace at step {i+1}"
  let st : CompressedPrefix.Statement := ⟨count,← IO.ofExcept (endpoint states 0),← IO.ofExcept (endpoint states count)⟩
  let statements := fun _ : Fin 1 => st
  let registered := ProtogaLattice.Export.LanePackage.registeredLane
    ProtogaLattice.Export.LanePackage.lane_h8 Circuit.chainApp.block Circuit.chainApp.block.fields
  unless List.ofFn registered.pp == List.ofFn pp do
    throw <| IO.userError "The assembled reference circuit disagrees with the recorded parameter digest"
  let data := fun _ : Fin 1 => registered
  let verify := RegisteredReplay.verify statements data key AkitaSetupPage.pageSize
  let some file := verify original
    | throw <| IO.userError "Registered kind-15 verification failed on the assembled circuit"
  let steps := fun _ : Fin 1 => count
  let parts := file.parts
  let arg := file.arg
  let row := file.row
  let draws := file.draws
  if RegisteredReplay.mainWith file (RegisteredReplay.matrixValue data file + 1) then
    throw <| IO.userError "An altered matrix contribution passed the final main equation"
  for running in [true,false] do
    let altered : Argument steps (fun _ => true) := { arg with named := fun i m h =>
      if (claimAt steps i).2 == running && m == 0 && h == 0 then arg.named i m h + 1 else arg.named i m h }
    if RegisteredReplay.namedChecks (st := statements) data { file with arg := altered } then
      throw <| IO.userError s!"The altered named claim passed with running={running}"
  let wrongKey := { file with arg := { arg with keyValue := arg.keyValue + 1 } }
  let tableHit := { file with draws := { draws with tau := fun _ => 0 } }
  let zeroRow := { file with draws := { draws with omega := -1 } }
  if RegisteredReplay.keyChecks wrongKey || RegisteredReplay.denominators tableHit ||
      RegisteredReplay.denominators zeroRow then
    throw <| IO.userError "An altered key evaluation or zero denominator passed"
  unless CompressedSchedule.pick [count] == some row do
    throw <| IO.userError "The replayed row differs from the key30 schedule"
  let codec := CompressedArgument.argumentCodec steps (fun _ => true)
  unless arg.rounds.1.val == row.1 && arg.keyRounds.1.val == 25 do
    throw <| IO.userError "The sum-check round counts disagree with the key30 verifier"
  unless CompressedProfile.check row arg do
    throw <| IO.userError "The commitments do not have the selected witness and inverse profiles"
  let offsets ← IO.ofExcept (fixture.getObjVal? "offsets")
  let fields := [("fresh_rounds", CompressedArgument.element.encode (arg.fresh 0 0 0)),
    ("witness_value", CompressedArgument.element.encode arg.witnessValue),
    ("inverse_values", (CompressedArgument.element.vector 4).encode arg.inverseValues),
    ("key_part", CompressedArgument.element.encode arg.keyPart),
    ("key_value", CompressedArgument.element.encode arg.keyValue),
    ("witness_commitment", CompressedArgument.blob.encode arg.witnessCommitment.val),
    ("inverse_commitment", CompressedArgument.blob.encode arg.inverseCommitment.val),
    ("opening", CompressedArgument.blob.encode arg.opening)]
  for (field, encoded) in fields do
    let offset ← IO.ofExcept ((offsets.getObjVal? field).bind Lean.Json.getNat?)
    unless ((original.drop offset).take encoded.length) == encoded do
      throw <| IO.userError s!"Lean decoded {field} at a different offset from the production fixture"
  unless (CompressedPrefix.header ++ CompressedPrefix.bytes 1 steps parts ++ codec.encode arg) == original do
    throw <| IO.userError "The kind-15 codecs changed the production proof bytes"
  let knownDigests := [
    (AkitaCommitmentDigest.sha3_256 [], "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"),
    (AkitaCommitmentDigest.digest key.commitment.2.val, ← IO.ofExcept (native.hex "key_commitment_digest")),
    (AkitaCommitmentDigest.digest arg.witnessCommitment.val.2.val, ← IO.ofExcept (native.hex "witness_commitment_digest")),
    (AkitaCommitmentDigest.digest arg.inverseCommitment.val.2.val, ← IO.ofExcept (native.hex "inverse_commitment_digest"))]
  for (actual, expected) in knownDigests do
    unless some actual == hexBytes expected.toList do
      throw <| IO.userError "SHA3-256 disagrees with the expected commitment digest"
  let nativeSession := "ProtogaLattice/v1/compress/akita".toUTF8.data.toList ++
    (← IO.ofExcept (native.nats "session_words")).flatMap (wordBytes 8)
  let requests := RegisteredReplay.requests key file
  let root ← IO.ofExcept (rootOf native row requests arg.opening.2.val)
  let some d := AkitaReplayedRoot.draw row draws.sessionBytes root | throw <| IO.userError "Akita evaluation batch failed"
  let expected ← IO.ofExcept (native.exts "root_weights")
  unless List.ofFn d.weights == expected && d.nonce.val == (← IO.ofExcept (native.nat "root_batch_nonce")) &&
      d.remaining == root.tail.drop (← IO.ofExcept (native.nat "root_batch_bytes")) do
    throw <| IO.userError "Akita root weights or proof cursor differ from the native verifier"
  IO.ofExcept (checkFoldResponse native key draws.sessionBytes row root d)
  IO.ofExcept checkSecondTraceWeights
  for malformed in [[128,0], [128,4], [255]] do
    unless (AkitaRootSponge.readNonce malformed).isNone do throw <| IO.userError "accepted malformed Akita nonce"
  let q := ProtogaLattice.Params.v1Modulus
  let pool := fun xs : List ℕ => AkitaRootSponge.pool (xs.flatMap (wordBytes 8))
  unless (pool [q,1,2,3,4,5,6,q]).map List.ofFn == some ([⟨1,2⟩,⟨3,4⟩,⟨5,6⟩] : List E) &&
      (pool [q,q,1,2,3,4,5,q]).isNone do throw <| IO.userError "incorrect Akita challenge pool acceptance"
  unless draws.sessionBytes == nativeSession do throw <| IO.userError "Akita session differs from Rust"
  unless RegisteredReplay.target file == claimedSum arg parts draws do
    throw <| IO.userError "Main sum-check starts from a different public claim"
  let changed := { arg with fresh := fun c i j =>
    if i.val == 0 && j.val == 1 then arg.fresh c i j + 1 else arg.fresh c i j }
  let runWords := fun c => CompressedTranscriptStatement.registeredParts pp st (parts c)
  let some changedDraws := CompressedTranscript.replay key runWords row changed
    | throw <| IO.userError "Changed field element broke the transcript schedule"
  unless changedDraws.sessionBytes != nativeSession &&
      (checkRounds (changed.fresh 0) (changedDraws.fresh 0).rho 0).isNone do
    throw <| IO.userError "Changed fresh coefficient failed to change the session and invalidate the sum-check"
  let changedOpening := original.modify (size - 1) (· ^^^ 1)
  unless (verify changedOpening).isNone do
    throw <| IO.userError "Registered replay accepted the flipped final opening byte"
