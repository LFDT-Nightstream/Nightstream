import ProtogaLattice.Implementation.Compression.Transcript.Key28Replay

/-! # Rank-16 sum-checks and openings in `compress/verifier.rs::checks` -/

namespace ProtogaLattice.Exec.IVC

namespace Key28

abbrev Shape (n : ℕ) := LaneIVC Params.v1Modulus 2 (2 ^ 6) (2 ^ 6) 16 6 18 n 4 3 1

abbrev lanes {n : ℕ} (X : Shape n) (count : ℕ) := fun _ : Fin count => X

end Key28

namespace Lane.Key28File

open Circuit Compression Compression.Game Compression.Verifier Compression.Lib Compression.Algebra
open Compress Compress.Lane CompressSetup Key28Transcript
open CompressedArgument (Bytes E Base Table openingTable OpeningRequest RoundAvoids PublicClaim
  checkRounds)
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

variable {k : ℕ} {st : Fin k → Key28File.Statement}
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)

def File.values (a : File st) : Values E :=
  (a.witnessValue, fun i => if h : i < 4 then a.inverseValues ⟨i,h⟩ else 0, a.keyPart)

def File.inverseValue (a : File st) (col : Fin 2 → E) : E :=
  let x := col 0
  let y := col 1
  (1-x)*(1-y)*a.inverseValues 0 + x*(1-y)*a.inverseValues 1 +
    (1-x)*y*a.inverseValues 2 + x*y*a.inverseValues 3

def File.openings (a : File st) (key : Bytes) (rowPoint ρ ζ : List E)
    (col : Fin 2 → E) (span zeros : ℕ) : Fin 3 → OpeningRequest :=
  ![⟨key, ζ ++ rowPoint, a.keyValue⟩,
    ⟨a.witness.2.val, ρ, a.witnessValue⟩,
    ⟨a.inverse.2.val, ρ.take span ++ List.ofFn col ++ List.replicate zeros 0, a.inverseValue col⟩]

def File.mainFinal (a : File st) (ψ τ : Fin 4 → E)
    (low check sum matrices closed : E) : E :=
  let inverse := low * ∑ i, ψ i * a.inverseValues i
  let scaled := low * ∑ i, ψ i * τ i * a.inverseValues i
  a.witnessValue * (a.keyPart + matrices + closed - check * inverse) + check * scaled + sum * inverse

variable {P : Compression.Verifier.Params Base E}

section
variable (vf : VerifierData P)

def ScalarChecks (a : File st) (four : P.lookups = 4) (st : Verifier.Statement P)
    (τ : Fin P.lookups → Base) (ch : Challenges P) (ρ ζ : List E) (main keyFinal : E) : Prop :=
  Shaped P st ∧
  (∀ c, (P.shape c).lookup = true → ∀ i, ∀ v < 2 * (P.shape c).bound + 1, τ i ≠ tableValue (P.shape c).bound v) ∧
  (∀ i < P.rowVars, 1 + ch.omega ^ 2 ^ i ≠ 0) ∧
  keyFinal = rowScale P.rowVars ch.omega * a.keyValue * weightAt P.lanes P.laneVars (laneForm P ch ρ) (uses P ch ρ) ζ ∧
  main = a.mainFinal (fun i => ch.psi (Fin.cast four.symm i)) (fun i => algebraMap Base E (τ (Fin.cast four.symm i)))
    (lowAt P ρ) (checkAt P ch ρ) (sumAt P ch ρ) (vf.matrixPart st ch ρ) (closedPart P st τ ch ρ)

end

section

def File.statement (a : File st) (count : P.claims = claimCount ns)
    (pub : Fin P.claims → PublicClaim) : Verifier.Statement P := fun c =>
  let named := a.named (Fin.cast count c)
  ⟨(pub c).commitment, (pub c).publicInput, (pub c).point,
    fun j => if h : j < 64 then named 0 ⟨j,h⟩ else 0,
    fun m j => if h : m < 4 ∧ j < 64 then named ⟨m+1,by omega⟩ ⟨j,h.2⟩ else 0⟩

structure AggregateDraws (a : File st) (P : Verifier.Params Base E) where
  tau : Fin P.lookups → Base
  challenges : Challenges P
  rho : Fin a.main.1.val → E
  column : Fin 2 → E
  zeta : Fin a.keyRounds.1.val → E

variable (a : File st) (d : AggregateDraws a P) (vf : VerifierData P)

local notation "ρ" => List.ofFn d.rho
local notation "ζ" => List.ofFn d.zeta

structure AvoidsBadDraws (two : vf.columnVars = 2) (st : Verifier.Statement P) (W V : Table) : Prop where
  lookup : d.tau ∉ tauBad P W
  batching : d.challenges ∉ challengeBad P st W V d.tau
  witnessRounds : RoundAvoids a.main.2 d.rho
    (combRound P.witnessVars (mainTables P st W V d.tau d.challenges) mainComb)
  columns : (fun i => d.column (Fin.cast two i)) ∉ columnBad vf.columnVars a.values.2.1 (columnAt P V ρ)
  keyRounds : RoundAvoids a.keyRounds.2 d.zeta
    (combRound (P.laneVars + P.keyBlockVars) (keyTables d.challenges ρ) productComb)

structure CheckedAggregate (four : P.lookups = 4) (st : Verifier.Statement P) (main keyFinal : E) : Prop where
  witnessCount : a.main.1.val = P.witnessVars
  keyCount : a.keyRounds.1.val = P.laneVars + P.keyBlockVars
  witnessRounds : checkRounds a.main.2 d.rho (claimedSum P st d.challenges) = some main
  keyRounds : checkRounds a.keyRounds.2 d.zeta a.keyPart = some keyFinal
  terminal : ScalarChecks vf a four st d.tau d.challenges ρ ζ main keyFinal

def OpenedAt (key : Bytes) (W V : Table) : Prop :=
  ∀ i, let o := a.openings key (rowPoint P.rowVars d.challenges.omega) ρ ζ d.column P.spanVars vf.zeros i
       o.value = mle o.point (openingTable (P := P) W V i)

end

variable {e : ℕ} (h8 : 4+4 < 2^e) (seed : Bytes) (B : Block ProtogaLattice.Params.v1Modulus 4) (spans : List Span)
local notation "X" => v2Key28LaneIVC h8 seed B spans
local notation "batch" => Key28.lanes X k

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

noncomputable def File.runs (a : File st) : Runs batch := fun c =>
  let p := a.parts c
  let s := st c
  ⟨s.steps, s.z0, s.zn, p.running, (p.commitment, Fin.append p.input
    (key28StateHash (X).ppElems s.steps s.z0 s.zn p.running))⟩

variable (S : RadixCompressSetup 7 (Key28.lanes (v2Key28LaneIVC h8 seed B spans) k)) (a : File st)
local notation "runs" => a.runs h8 seed B spans

section

variable (W : Table) (c : Fin k) (d : FreshDraws24)
local notation "w" => S.freshSlice (stepsOf runs) W c
local notation "system" => DeciderKey.cs (LaneIVC.dk (X))
local notation "cs" => FqCCS.toSpec system
local notation "pub" => FqCCS.pubSet system
local notation "inputs" => FqCCS.pubVals system (Prod.snd (RunProof.fresh (runs c)))
local notation "ncTable" => freshNCTable (E := E) (LaneIVC.b (X)) w
local notation "ccsTable" => freshCCSTableBase 7 (E := E) cs pub inputs (layOf batch c) w
local notation "tables" => RadixCompressSetup.freshTablesOf 7 runs c w d.alpha
local notation "comb" => freshComb cs (LaneIVC.b (X)) d.gamma

structure FreshAvoids : Prop where
  alpha : d.alpha ∉ alphaBad 24 ncTable ccsTable
  gamma : d.gamma ∉ gammaBad ncTable ccsTable d.alpha
  rounds : RoundAvoids (a.fresh c) d.rho (combRound 24 tables comb)

end

structure Replay where
  fresh : Fin k → FreshDraws24
  freshValue : Fin k → E
  aggregate : AggregateDraws a (S.argParams (stepsOf runs))
  mainValue : E
  keyFinal : E

variable (path : Replay h8 seed B spans S a)

def Replay.freshOutput (c : Fin k) := (path.fresh c).output (path.freshValue c)

local notation "out" => path.freshOutput h8 seed B spans S a

noncomputable def Replay.statement : Verifier.Statement (S.argParams (stepsOf runs)) :=
  a.statement rfl fun i =>
    let c := claimAt (stepsOf runs) i
    ⟨fun row lane => if h : row < 16 then cells (claimCm runs c ⟨row,h⟩) lane else 0,
     fun _ => 0, List.ofFn (claimPoint runs out c)⟩

local notation "claims" => path.statement h8 seed B spans S a
local notation "vf" => S.vf (stepsOf runs)

structure Passing (four : S.lookups = 4) : Prop where
  freshRounds : ∀ c, checkRounds (a.fresh c) (path.fresh c).rho 0 = some (path.freshValue c)
  named : Checks runs out claims
  aggregate : CheckedAggregate a path.aggregate vf four claims path.mainValue path.keyFinal

structure Outside (two : (S.vf (stepsOf runs)).columnVars = 2) (W V : Table) : Prop where
  fresh : ∀ c, FreshAvoids h8 seed B spans S a W c (path.fresh c)
  aggregate : AvoidsBadDraws a path.aggregate vf two claims W V

end Lane.Key28File

end ProtogaLattice.Exec.IVC
