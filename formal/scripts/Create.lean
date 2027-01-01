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
open private witnessSource inverseSourceWith inverseAtWith from scripts.Create.Lookup
open private MainInputs.mk Rows.codes packCodes codeAt from scripts.Create.Main
open private WeightOctet WeightOctet.mk WeightOctet.pair Weights Weights.octets proveWithWeights
  from scripts.Create.Main

private def extractOctets (xs : Array WeightOctet) (start stop : Nat) : Table := Id.run do
  let mut result := Array.emptyWithCapacity (stop - start)
  for p in xs[start/8:stop/8] do
    for i in [:4] do
      let (a,b) := WeightOctet.pair p i
      result := (result.push a).push b
  return result

private def prepareOctets (claims : Array Claim) (ch : Challenges) :
    IO (Array Weights × Thunk PreparedKey) := do
  let push := fun (xs : Array WeightOctet) (a b c d e f g h : E) =>
    xs.push (WeightOctet.mk a.re a.im b.re b.im c.re c.im d.re d.im
      e.re e.im f.re f.im g.re g.im h.re h.im)
  let (octets, folded, rowPoint, scale) ← prepareWith (2^22) push extractOctets claims ch
  let key := Thunk.mk fun _ => (⟨extractOctets folded 0 (2^25), rowPoint, scale⟩ : PreparedKey)
  return (octets.map Weights.octets, key)

@[noinline] private def overlap {α β : Type} (child : Task α) (work : Unit → β) : β × α :=
  (work (), child.get)

private def parallelRoot (matrix : Array (Fin Params.v1Modulus))
    (relation : AkitaBinaryWeight.ResolveLinear) : AkitaBinaryWeight.ResolveLinear :=
  fun key row session r d c s t scalar one mix two => do
    let child := Task.spawn fun _ => relation key row session r d c s t scalar one mix two
    let ((packing, compression), result) := overlap child fun _ =>
      overlap (Task.spawn fun _ => AkitaCompressionLinear.weight row matrix s.alpha t.tau1 two.point)
        fun _ => AkitaRegisteredWeights.packing row r d c s t two
    let pack ← packing
    let value ← compression
    let other ← result
    return other + pack + value

private theorem parallelRoot_eq : AkitaRegisteredWeights.linear = parallelRoot := rfl

private def parallelHandoff (linear : AkitaRecursiveCubic.Resolve)
    (next : AkitaRecursiveHandoff.Next) : AkitaRecursiveCubic.Resolve :=
  fun key row first response sw one p input c => do
    let child := Task.spawn fun _ => do
      let m ← AkitaRecursiveHandoff.prepare row sw.2 c
      let signed ← AkitaRecursiveFold.readAt row 2 m.cursor m.remaining
      guard (next key row m signed)
    let (parent, result) := overlap child fun _ => linear key row first response sw one p input c
    let v ← parent
    result
    return v

private theorem parallelHandoff_eq : AkitaRecursiveHandoff.resolve = parallelHandoff := by
  funext linear next key row first response sw one p input c
  simp only [AkitaRecursiveHandoff.resolve, parallelHandoff, overlap, Task.spawn, bind_assoc]

private def parallelRelation (prepare : AkitaOrdinaryRoot.Prepare) : AkitaBinaryWeight.ResolveLinear :=
  fun key row session r d c s t scalar one mix two => do
    let suffix := prepare key row session r d c s t scalar one mix two
    let three ← AkitaStageThree.read key row two
    let child := Task.spawn fun _ => suffix.verifyChild three
    let (weight, checked) := overlap child fun _ => suffix.queryWeight three.point
    let w ← weight
    guard (three.outputClaim = three.prefixEval*w)
    guard checked
    AkitaRelationMatrix.weight row c s.alpha t.tau1 two.point three.setupClaim

private theorem parallelRelation_eq : AkitaOrdinaryRoot.relation = parallelRelation := by
  funext prepare key row session r d c s t scalar one mix two
  simp only [AkitaOrdinaryRoot.relation, AkitaOrdinaryRoot.matrix, AkitaStageThree.checked,
    parallelRelation, overlap, Task.spawn, bind_assoc, pure_bind]
  rfl

open AkitaRecursiveSecondCubic in
private def parallelSecond (matrix : Option (Array CompressedPrefix.Field)) (next : PackedNext) : OrdinaryNext :=
  fun key row batch signed sw r d =>
    (matrix.bind fun m => (replay row (.packed batch) sw r d).bind fun (_,c) =>
      let child := Task.spawn fun _ => next key row sw c
      let (weights, checked) := overlap child fun _ => packedWeights row m batch signed sw c
      weights.bind fun w => do
        guard (checkTerminal row w r d c)
        return checked).getD false

private theorem parallelSecond_eq : AkitaRecursiveSecondCubic.ordinary =
    parallelSecond (AkitaRecursiveMatrixSetup.derive 4096) := by
  funext next key row batch signed sw r d
  simp only [AkitaRecursiveSecondCubic.ordinary, AkitaRecursiveSecondCubic.checkedPacked,
    AkitaRecursiveSecondCubic.check, parallelSecond, overlap, Task.spawn, Function.comp_def,
    Option.map_bind, Option.map_some, Option.bind_eq_bind, Option.pure_def]

open AkitaTerminalCheck in
private def tabulatedEquations (pre : Predecessor) (p : Prepared) (a : Matrix) (r : Response) (zs : List Int) :
    Decidable (equations pre p a r zs) := by
  let z := withTab (ringZ zs) id
  have tabulated : ringZ zs = z := rfl
  unfold equations
  rw [tabulated]
  infer_instance

open AkitaTerminalCheck in
private def checkRows (pre : Predecessor) (p : Prepared) (a : Matrix) (r : Response) (zs : List Int) :
    Option Unit :=
  letI := tabulatedEquations pre p a r zs
  guard (equations pre p a r zs)

open AkitaTerminalCheck in
private theorem tabulatedEquations_eq (pre : Predecessor) (p : Prepared) (a : Matrix)
    (r : Response) (zs : List Int) :
    guard (equations pre p a r zs) = checkRows pre p a r zs := by
  unfold checkRows
  rw [show decidableEquations pre p a r zs = tabulatedEquations pre p a r zs from Subsingleton.elim _ _]

private def prepareOpening (plan : List AkitaTerminalReplay.Run) :
    BaseIO { check : CompressedVerifiedFile.VerifyOpening //
      check = AkitaRegisteredCubic.verify false plan 0 AkitaSetupPage.pageSize } := do
  let matrix := AkitaRecursiveMatrixSetup.derive 4096
  let middle := AkitaMiddleCubic.setupPages 128 AkitaSetupPage.pageSize
  let fifth := AkitaTerminalCheck.loadMatrixPages 8 AkitaSetupPage.pageSize
  let final := AkitaTerminalCheck.loadMatrix AkitaSetupPage.pageSize
  have middleEq : AkitaMiddleCubic.setupPages 128 AkitaSetupPage.pageSize = middle := rfl
  have fifthEq : AkitaTerminalCheck.loadMatrixPages 8 AkitaSetupPage.pageSize = fifth := rfl
  have finalEq : AkitaTerminalCheck.loadMatrix AkitaSetupPage.pageSize = final := rfl
  have shared : AkitaRecursiveMatrixSetup.derive 4096 = matrix := rfl
  return ⟨_, by
    unfold AkitaRegisteredCubic.verify AkitaRecursiveSecondCubic.verify
      AkitaRecursiveSecondCubic.extension
      AkitaRecursiveSecondRange.verify AkitaRecursiveSecondSwitch.verify
      AkitaRecursiveExtension.verify AkitaRecursiveExtension.dispatch AkitaRecursiveLinear.fixed
      AkitaRecursiveCubic.verify AkitaRecursiveStageTwo.verify AkitaRecursiveStageOne.verify
      AkitaRecursiveSwitch.verify AkitaRecursiveOpening.verify AkitaOrdinarySetup.verify
      AkitaOrdinaryRoot.verify AkitaRegisteredWeights.fixed AkitaRegisteredWeights.verify
      AkitaRegisteredCubic.afterSecond AkitaRegisteredCubic.terminal AkitaV29MiddleCubic.terminal
      AkitaFifthCubic.verify AkitaFifthCubic.read AkitaTerminalRawMatrix.fixed
      AkitaTerminalCubicOutput.verify AkitaTerminalRawRelation.verifyUsing
      AkitaTerminalPhysicalRange.verify AkitaTerminalHandoff.verifyFrom AkitaTerminalReplay.verify
    simp only [tabulatedEquations_eq, shared, middleEq, fifthEq, finalEq, parallelRoot_eq,
      parallelHandoff_eq, parallelRelation_eq, parallelSecond_eq]
    rfl⟩

private def compressWithKey (original : Akita.Committed) (key : Key)
    (lanes : Fin 3 → FinalLane) (history : Fin 3 → State) : IO (Proof × List Nat) := do
  let runs := withTab (fun i => CompressedTranscriptStatement.registeredParts (lanes i).pp
    ⟨3, 0, history i⟩ (lanes i).part) id
  let ws ← witnesses (Array.ofFn (fun i => (lanes i).running)) (Array.ofFn (fun i => (lanes i).fresh))
  let packed := (ws.running.map fun xs => Task.spawn fun _ => packCodes xs).map (·.get)
  let inputs := MainInputs.mk (packed.map Rows.codes) ws.fresh ws.counts (inverseAtWith packed codeAt)
  let digits := Prover.arrayOf entries fun i => Native.submod i.toUInt64 bound.toUInt64
  let w ← Akita.commit 1 (witnessSource packed ws.fresh ws.counts fun xs i => digits[codeAt xs i]!)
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
  let v ← Akita.commit 2 (inverseSourceWith packed codeAt inv)
  let vc ← blobOf v.bytes
  let (ch, u) ← weights t vc taus
  let (tables, prep) ← prepareOctets (claims ++ last) ch
  let (main, m) ← proveWithWeights inputs inv tables taus ch.psi ch.xi ch.lambda ch.beta
    (draw "compress/round" "compress/rho") u
  let prep := prep.get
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
