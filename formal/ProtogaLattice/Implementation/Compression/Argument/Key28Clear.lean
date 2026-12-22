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
  checkRounds checkRounds_avoids)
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

theorem inverseValue_mle (a : File st) (col : Fin 2 → E) :
    a.inverseValue col = mle (List.ofFn col) a.values.2.1 := by
  rw [List.ofFn_succ,List.ofFn_succ,List.ofFn_zero]
  simp only [File.inverseValue,mle,fold,bindLow,File.values,Fin.succ_zero_eq_one]
  change _ = (1-col 1)*((1-col 0)*a.inverseValues 0+col 0*a.inverseValues 1) +
    col 1*((1-col 0)*a.inverseValues 2+col 0*a.inverseValues 3)
  ring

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

theorem terminal_iff (a : File st) (four : P.lookups = 4) (two : vf.columnVars = 2)
    (key : Bytes) (st : Verifier.Statement P) (W V : Table) (τ : Fin P.lookups → Base) (ch : Challenges P)
    (ρ ζ : List E) (col : Fin 2 → E) (main keyFinal : E) :
    Accepts vf st W V τ ch ρ main a.values (fun i => col (Fin.cast two i)) ζ keyFinal a.keyValue ↔
      ScalarChecks vf a four st τ ch ρ ζ main keyFinal ∧
      ∀ i, let o := a.openings key (rowPoint P.rowVars ch.omega) ρ ζ col P.spanVars vf.zeros i
           o.value = mle o.point (openingTable (P := P) W V i) := by
  have column : List.ofFn (fun i => col (Fin.cast two i)) = List.ofFn col := (List.ofFn_congr two.symm col).symm
  have sums (f : Fin P.lookups → E) :
      (∑ i : Fin P.lookups, f i * a.values.2.1 i) =
      ∑ i : Fin 4, f (Fin.cast four.symm i) * a.inverseValues i := by
    rw [← Equiv.sum_comp (finCongr four.symm)]
    apply Finset.sum_congr rfl
    intro i _
    simp [File.values,finCongr, i.isLt]
  simp only [Accepts,ScalarChecks,column,sums,File.mainFinal]
  simp only [Fin.forall_fin_succ,Fin.forall_fin_zero, and_true,File.openings,openingTable,
    Matrix.cons_val_zero,Matrix.cons_val_succ, inverseValue_mle,Function.comp_def,and_assoc]
  rfl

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

theorem aggregate_relation (four : P.lookups = 4) (two : vf.columnVars = 2)
    (wf : WellFormed P) (counts : CountsNonzero P) (matrix : MatrixSpec vf) (rows : P.rows ≤ 2 ^ P.rowVars)
    (fits : ∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars)
    (st : Verifier.Statement P) (W V : Table) (key : Bytes) (main keyFinal : E)
    (checked : CheckedAggregate a d vf four st main keyFinal) (opened : OpenedAt a d vf key W V)
    (outside : AvoidsBadDraws a d vf two st W V) : Relation P st W := by
  classical
  have all := game_avoids vf wf counts matrix (by rw [four,two]; decide) rows fits
  have entry := all st W d.tau outside.lookup V d.challenges outside.batching
  have witnessGame := (avoids_bind ..).mp entry
  let mainRound := combRound P.witnessVars (mainTables P st W V d.tau d.challenges) mainComb
  have wm := checkRounds_avoids a.main.2 d.rho mainRound [] (claimedSum P st d.challenges) _
    (by simpa only [checked.witnessCount] using witnessGame) (by simpa only [RoundAvoids,mainRound,List.nil_append] using outside.witnessRounds)
  rw [checked.witnessRounds, Option.map_some, List.nil_append] at wm
  have keyGame := (avoids_bind ..).mp (wm a.values (fun i => d.column (Fin.cast two i)) outside.columns)
  let keyRound := combRound (P.laneVars + P.keyBlockVars) (keyTables d.challenges ρ) productComb
  have km := checkRounds_avoids a.keyRounds.2 d.zeta keyRound [] a.keyPart _
    (by simpa only [checked.keyCount,keyRound,File.values] using keyGame) (by simpa only [RoundAvoids,keyRound,List.nil_append] using outside.keyRounds)
  rw [checked.keyRounds, Option.map_some, List.nil_append] at km
  have accepts := (terminal_iff vf a four two key st W V d.tau d.challenges ρ ζ d.column main keyFinal).2
    ⟨checked.terminal,opened⟩
  apply km a.keyValue (st,W)
  change (if _ then _ else _) = _
  exact ite_eq_left accepts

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

/-- On the fixed witness slice, an accepted fresh sum-check ending at its true value forces
the norm polynomial and CCS rows to vanish everywhere on the lane cube. -/
theorem fresh_tables_zero (value : E) (checked : checkRounds (a.fresh c) d.rho 0 = some value)
    (outside : FreshAvoids h8 seed B spans S a W c d)
    (finalValue : value = combTruth 24 tables comb (List.ofFn d.rho)) :
    (∀ i < 2 ^ 24, ncTable i = 0) ∧ ∀ i < 2 ^ 24, ccsTable i = 0 := by
  have truth : FreshTruth 24 8 ncTable ccsTable (RadixCompressSetup.freshTablesOf 7 runs c w)
      (freshComb cs (LaneIVC.b (X))) := by
    have degree : freshDegree (batch c) = 8 := by
      rw [freshDegree, FqCCS.degree_toSpec]
      rfl
    rw [← degree]
    exact freshTruthBase 7 cs pub inputs (layOf batch c) (LaneIVC.b (X)) w
  have path := freshGame_avoids truth d.alpha outside.alpha d.gamma outside.gamma
  have terminal := checkRounds_avoids (a.fresh c) d.rho (combRound 24 tables comb) [] 0 _
    ((avoids_bind ..).mp path) (by simpa only [RoundAvoids, List.nil_append] using outside.rounds)
  rw [checked, Option.map_some, List.nil_append] at terminal
  exact terminal (d.output value) rfl finalValue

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

/-- The witnesses are the running and fresh slices of the same opened witness table. -/
theorem clear (four : S.lookups = 4) (two : (S.vf (stepsOf runs)).columnVars = 2)
    (wf : WellFormed (S.argParams (stepsOf runs))) (small : ∀ i, 2^((S.layout (stepsOf runs)).witness i).vars < ProtogaLattice.Params.v1Modulus)
    (rows : 16 ≤ 2^S.rowVars) (fits : ∀ i, ((S.layout (stepsOf runs)).witness i).vars - 6 ≤ (S.layout (stepsOf runs)).keyBlockVars)
    (pre : ∀ c, (runs c).Pre) (key : Bytes) (W V : Table)
    (pass : Passing h8 seed B spans S a path four)
    (opened : OpenedAt a path.aggregate vf key W V)
    (outside : Outside h8 seed B spans S a path two W V) : S.Clear ⟨runs,out,claims,W⟩ := by
  have relation := aggregate_relation a path.aggregate vf four two wf
    (countsNonzero_paramsBase 7 _ _ _ _ _ _ _ _ small) (matrixSpec_laneVerifierBase 7 _ _ _ _ _ _ _ _ _ _)
    rows fits claims W V key path.mainValue path.keyFinal pass.aggregate opened outside.aggregate
  apply RadixCompressSetup.clear_of_layout wf pre relation pass.named
  · intro c
    exact fresh_tables_zero h8 seed B spans S a W c (path.fresh c) (path.freshValue c) (pass.freshRounds c) (outside.fresh c)
  · intro c
    exact List.length_ofFn

end Lane.Key28File

end ProtogaLattice.Exec.IVC
