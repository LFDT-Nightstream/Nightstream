import ProtogaLattice.Implementation.Compression.Argument.Key28Clear

/-! # Soundness of the rank-16 sum-checks and openings -/

namespace ProtogaLattice.Exec.IVC.Lane.Key28File

open Circuit Compression Compression.Game Compression.Verifier Compression.Lib Compression.Algebra
open Compress Compress.Lane CompressSetup Key28Transcript
open CompressedArgument (Bytes E Base Table openingTable RoundAvoids
  checkRounds checkRounds_avoids)
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

variable {k : ℕ} {st : Fin k → Key28File.Statement}

theorem inverseValue_mle (a : File st) (col : Fin 2 → E) :
    a.inverseValue col = mle (List.ofFn col) a.values.2.1 := by
  rw [List.ofFn_succ,List.ofFn_succ,List.ofFn_zero]
  simp only [File.inverseValue,mle,fold,bindLow,File.values,Fin.succ_zero_eq_one]
  change _ = (1-col 1)*((1-col 0)*a.inverseValues 0+col 0*a.inverseValues 1) +
    col 1*((1-col 0)*a.inverseValues 2+col 0*a.inverseValues 3)
  ring

variable {P : Compression.Verifier.Params Base E}

section
variable (vf : VerifierData P)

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

variable (a : File st) (d : AggregateDraws a P) (vf : VerifierData P)

local notation "ρ" => List.ofFn d.rho
local notation "ζ" => List.ofFn d.zeta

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

variable (path : Replay h8 seed B spans S a)

local notation "out" => path.freshOutput h8 seed B spans S a

local notation "claims" => path.statement h8 seed B spans S a
local notation "vf" => S.vf (stepsOf runs)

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

end ProtogaLattice.Exec.IVC.Lane.Key28File
