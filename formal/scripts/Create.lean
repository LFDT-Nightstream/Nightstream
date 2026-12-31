import Batteries.Tactic.OpenPrivate
import scripts.Create.Main
import scripts.Create.Fresh
import scripts.Create.Weights
import scripts.Create.AkitaSetup
import scripts.Create.AkitaOpening
import ProtogaLattice.Implementation.Compression.Akita.Registered.Cubic
import ProtogaLattice.Implementation.Compression.Transcript.Replay
import ProtogaLattice.Implementation.Compression.Argument.Final

namespace CreateHistory.Compress

open ProtogaLattice ProtogaLattice.Exec IVC.Lane CompressedPrefix CompressedTranscript
open CompressedArgument (Argument Chunk Blob Rounds)
open Prover
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Sponge := Duplex.State Params.v1Modulus
abbrev steps : Fin 3 → Nat := fun _ => 3
abbrev Proof := Argument steps (fun _ => true)

structure FinalLane where
  pp : State
  output : State
  part : CompressedPrefix.Part
  assembly : Assembly
  running : Array Nat
  fresh : ByteArray

def blobOf (bytes : List UInt8) : IO Blob := do
  if h : bytes.length < Params.v1Modulus then
    return ⟨⟨bytes.length, h⟩, ⟨bytes, rfl⟩⟩
  throw (IO.userError "oversized opening")

private def chunk (n : Nat) (t : Table) : Chunk n := fun i => ofWord t[i.val]!

private def rounds (n : Nat) (ts : Array Table) : IO (Rounds n) := do
  unless ts.all (·.size == n) do throw (IO.userError "wrong round width")
  if h : ts.size < Params.v1Modulus then
    return ⟨⟨ts.size,h⟩, fun i => chunk n ts[i.val]!⟩
  throw (IO.userError "too many rounds")

private def draw (message challenge : String) (s : Sponge) (coeffs : Table) : E × Sponge :=
  let words := coeffs.toList.flatMap fun x => Circuit.eElems (ofWord x)
  letI : Inhabited Sponge := ⟨s⟩
  match runFrom s [.absorb message words, .squeezeE challenge 1] with
  | ([ [re,im] ], next) => (toWord ⟨re,im⟩, next)
  | _ => panic! "expected one extension challenge"

/-- `CompressedTranscript.tag_eq_of_sizes` fixes the domain from the public schedule.
The first five operations absorb the key, three run statements and the witness commitment. -/
private def start (key : Key) (runs : Fin 3 → List Word) (cm : Blob) : Sponge :=
  let blank : Proof := {
    fresh := 0, named := 0, witnessCommitment := ⟨cm,rfl⟩, inverseCommitment := ⟨cm,rfl⟩
    rounds := ⟨28,0⟩, witnessValue := 0, inverseValues := 0, keyPart := 0
    keyRounds := ⟨25,0⟩, keyValue := 0, opening := cm }
  let ops := operations key.bytes runs 27 blank
  (runFrom (Duplex.init (tag (counts steps 27 28) ops)) (ops.take 5)).2

private def weights (s : Sponge) (v : Blob) (taus : Array UInt64) :
    IO (Challenges × Sponge) := do
  let (draws, next) := runFrom s (.absorb "compress/V" (byteWords v.2.val) :: weightDraws 6 27)
  let some [[omega],[delta],[mu],psi,xi,lam,beta] := draws.mapM extensionValues
    | throw (IO.userError "invalid compression challenges")
  return (⟨taus, toWord omega, toWord delta, toWord mu, psi.toArray.map toWord,
    xi.toArray.map toWord, lam.toArray.map toWord, beta.toArray.map toWord⟩, next)

open private prepareWith from scripts.Create.Weights
open private WeightQuad WeightQuad.mk Weights Weights.quads proveWithWeights from scripts.Create.Main

private def prepareQuads (claims : Array Claim) (ch : Challenges) : IO (Array Weights × PreparedKey) := do
  let push := fun (xs : Array WeightQuad) (a b c d : E) =>
    xs.push (WeightQuad.mk a.re a.im b.re b.im c.re c.im d.re d.im)
  let (quads, key) ← prepareWith (2^23) push claims ch
  return (quads.map Weights.quads, key)

private def prepareOpening (plan : List AkitaTerminalReplay.Run) :
    BaseIO { check : CompressedVerifiedFile.VerifyOpening //
      check = AkitaRegisteredCubic.verify false plan 0 AkitaSetupPage.pageSize } := do
  let matrix := AkitaRecursiveMatrixSetup.derive 4096
  have shared : AkitaRecursiveMatrixSetup.derive 4096 = matrix := rfl
  return ⟨_, by
    unfold AkitaRegisteredCubic.verify AkitaRecursiveSecondCubic.verify
      AkitaRecursiveSecondCubic.ordinary AkitaRecursiveSecondCubic.extension
      AkitaRecursiveSecondRange.verify AkitaRecursiveSecondSwitch.verify
      AkitaRecursiveExtension.verify AkitaRecursiveExtension.dispatch AkitaRecursiveLinear.fixed
    simp only [shared]
    rfl⟩

private def compressWithKey (original : Akita.Committed) (key : Key)
    (lanes : Fin 3 → FinalLane) (history : Fin 3 → State) : IO (Proof × List Nat) := do
  let runs := withTab (fun i => CompressedTranscriptStatement.registeredParts (lanes i).pp
    ⟨3, 0, history i⟩ (lanes i).part) id
  let ws ← witnesses (Array.ofFn (fun i => (lanes i).running)) (Array.ofFn (fun i => (lanes i).fresh))
  let w ← Akita.commit 1 ws.source
  let wc ← blobOf w.bytes
  let mut s := start key runs wc
  let mut fresh := #[]
  let mut claims := #[]
  let mut last := #[]
  for i in List.finRange 3 do
    let l := lanes i
    let f ← proveFresh l.assembly l.part.running l.running l.fresh l.part.input l.output s
    claims := claims.push (⟨(Array.ofFn l.part.running.r).map toWord, l.assembly⟩ : Claim)
    last := last.push (⟨(Array.ofFn f.rho).map toWord, l.assembly⟩ : Claim)
    fresh := fresh.push f
    s := f.sponge
  let #[a,b,c] := fresh | throw (IO.userError "missing fresh lane")
  let fs := ![a,b,c]
  let named : Fin (claimCount steps) → Fin 5 → Chunk 64 :=
    ![a.running,b.running,c.running,a.fresh,b.fresh,c.fresh]
  let ([ts], t) := runFrom s ((List.ofFn fun i =>
    Operation.absorb "compress/claim" (namedWords (named i))) ++ [.squeezeF "compress/tau" 4])
    | throw (IO.userError "missing lookup challenges")
  let taus := ts.toArray.map (·.val.toUInt64)
  let inv ← lookupTable taus
  let v ← Akita.commit 2 (inverseSource ws inv)
  let vc ← blobOf v.bytes
  let (ch, u) ← weights t vc taus
  let (tables, prep) ← prepareQuads (claims ++ last) ch
  let (main, m) ← proveWithWeights ws inv tables taus ch.psi ch.xi ch.lambda ch.beta
    (draw "compress/round" "compress/rho") u
  let k ← keyFactors ch main.point prep.folded
  let ([_], a) := runFrom m [
    .absorb "compress/value" (Circuit.eElems (ofWord main.value)),
    .absorb "compress/inverses" (chunkWords (chunk 4 main.inverses)),
    .absorb "compress/key_part" (Circuit.eElems (ofWord k.keyPart)), .squeezeE "compress/column" 2]
    | throw (IO.userError "missing inverse column")
  let (product, b) ← keyProduct (draw "compress/key_round" "compress/zeta") a prep k
  let ([session], _) := runFrom b [.absorb "compress/key_value" (Circuit.eElems (ofWord product.value)),
    .squeezeF "compress/session" 4] | throw (IO.userError "missing opening session")
  let arg : Proof := {
    fresh := fun i => (fs i).rounds
    named
    witnessCommitment := ⟨wc,rfl⟩
    inverseCommitment := ⟨vc,rfl⟩
    rounds := ← rounds 4 main.rounds
    witnessValue := ofWord main.value
    inverseValues := chunk 4 main.inverses
    keyPart := ofWord k.keyPart
    keyRounds := ← rounds 3 product.rounds
    keyValue := ofWord product.value
    opening := ← blobOf [] }
  let some replayed := CompressedTranscript.replay key runs Akita.row arg
    | throw (IO.userError "generated transcript did not replay")
  unless session == List.ofFn replayed.session do throw (IO.userError "wrong session")
  let requests := arg.openings key.commitment.2.val (prep.rowPoint.toList.map ofWord)
    (List.ofFn replayed.rho) (List.ofFn replayed.zeta) replayed.column 27 0
  let plan := AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1)
  let setup ← BaseIO.asTask (prepareOpening plan)
  let result ← (Akita.opening ![original,w,v] requests replayed.sessionBytes).toBaseIO
  let verify ← IO.wait setup
  let opening ← EIO.ofExcept result
  unless verify.val key Akita.row replayed.sessionBytes requests opening do
    throw (IO.userError "Lean rejected the generated Akita opening")
  return ({arg with opening := ← blobOf opening}, session.map Fin.val)

private def prepareCompression :
    IO ((Fin 3 → FinalLane) → (Fin 3 → State) → IO (Proof × List Nat)) := do
  let original ← Akita.commit 0 Akita.keySource
  let key ← Akita.setup original
  return compressWithKey original key

def compress (lanes : Fin 3 → FinalLane) (history : Fin 3 → State) :
    IO (Proof × List Nat) := do
  (← prepareCompression) lanes history

end CreateHistory.Compress
