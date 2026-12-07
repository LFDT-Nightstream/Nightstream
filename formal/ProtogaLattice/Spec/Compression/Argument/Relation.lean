import ProtogaLattice.Implementation.Compression.Argument.Final
import ProtogaLattice.Proofs.Compression.Argument.Rounds

/-!
# The aggregate relation at the challenges of a kind-15 file

`compress/verifier.rs::checks` and DR-028 §7. The transcript draws are inputs.
An accepted aggregate sum-check yields the ideal relation if its three openings
are correct and the replay avoids the verifier's specified bad sets.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Compression Compression.Game Compression.Verifier Compression.Lib Compression.Algebra
attribute [local instance] Circuit.fact_nonSquare_v1

variable {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool} {P : Verifier.Params Base E}

/-- The run supplies the commitment, public input and evaluation point. The file supplies Eval_K
and the four Eval_A vectors, in the order of `claim::named_words`. -/
structure PublicClaim where
  commitment : ℕ → ℕ → Base
  publicInput : ℕ → Base
  point : List E

def Argument.statement (a : Argument steps valid) (count : P.claims = claimCount steps)
    (pub : Fin P.claims → PublicClaim) : Statement P := fun c =>
  let named := a.named (Fin.cast count c)
  ⟨(pub c).commitment, (pub c).publicInput, (pub c).point,
    fun j => if h : j < 64 then named 0 ⟨j,h⟩ else 0,
    fun m j => if h : m < 4 ∧ j < 64 then named ⟨m+1,by omega⟩ ⟨j,h.2⟩ else 0⟩

structure AggregateDraws (a : Argument steps valid) (P : Verifier.Params Base E) where
  tau : Fin P.lookups → Base
  challenges : Challenges P
  rho : Fin a.rounds.1.val → E
  column : Fin 2 → E
  zeta : Fin a.keyRounds.1.val → E

variable (a : Argument steps valid) (d : AggregateDraws a P) (vf : VerifierData P)

local notation "ρ" => List.ofFn d.rho
local notation "ζ" => List.ofFn d.zeta

def RoundAvoids {degree n : ℕ} (messages : Fin n → Chunk (degree+1)) (draws : Fin n → E)
    (round : List E → Polynomial E) : Prop :=
  ∀ i, draws i ∉ zeros (coeffPoly (messages i) - round ((List.ofFn draws).take i.val))

structure AvoidsBadDraws (two : vf.columnVars = 2) (st : Statement P) (W V : Table) : Prop where
  lookup : d.tau ∉ tauBad P W
  batching : d.challenges ∉ challengeBad P st W V d.tau
  witnessRounds : RoundAvoids a.rounds.2 d.rho
    (combRound P.witnessVars (mainTables P st W V d.tau d.challenges) mainComb)
  columns : (fun i => d.column (Fin.cast two i)) ∉ columnBad vf.columnVars a.values.2.1 (columnAt P V ρ)
  keyRounds : RoundAvoids a.keyRounds.2 d.zeta
    (combRound (P.laneVars + P.keyBlockVars) (keyTables d.challenges ρ) productComb)

structure CheckedAggregate (four : P.lookups = 4) (st : Statement P) (main keyFinal : E) : Prop where
  witnessCount : a.rounds.1.val = P.witnessVars
  keyCount : a.keyRounds.1.val = P.laneVars + P.keyBlockVars
  witnessRounds : checkRounds a.rounds.2 d.rho (claimedSum P st d.challenges) = some main
  keyRounds : checkRounds a.keyRounds.2 d.zeta a.keyPart = some keyFinal
  terminal : ScalarChecks vf a four st d.tau d.challenges ρ ζ main keyFinal

def OpenedAt (key : Bytes) (W V : Table) : Prop :=
  ∀ i, let o := a.openings key (rowPoint P.rowVars d.challenges.omega) ρ ζ d.column P.spanVars vf.zeros i
       o.value = mle o.point (openingTable (P := P) W V i)

theorem aggregate_relation (four : P.lookups = 4) (two : vf.columnVars = 2)
    (wf : WellFormed P) (counts : CountsNonzero P) (matrix : MatrixSpec vf) (rows : P.rows ≤ 2 ^ P.rowVars)
    (fits : ∀ c, (P.shape c).witness.vars - P.laneVars ≤ P.keyBlockVars)
    (st : Statement P) (W V : Table) (key : Bytes) (main keyFinal : E)
    (checked : CheckedAggregate a d vf four st main keyFinal) (opened : OpenedAt a d vf key W V)
    (outside : AvoidsBadDraws a d vf two st W V) : Relation P st W := by
  classical
  have all := game_avoids vf wf counts matrix (by rw [four,two]; decide) rows fits
  have entry := all st W d.tau outside.lookup V d.challenges outside.batching
  have witnessGame := (avoids_bind ..).mp entry
  let mainRound := combRound P.witnessVars (mainTables P st W V d.tau d.challenges) mainComb
  have wm := checkRounds_avoids a.rounds.2 d.rho mainRound [] (claimedSum P st d.challenges) _
    (by simpa only [checked.witnessCount] using witnessGame) (by simpa only [RoundAvoids,mainRound,List.nil_append] using outside.witnessRounds)
  rw [checked.witnessRounds, Option.map_some, List.nil_append] at wm
  have keyGame := (avoids_bind ..).mp (wm a.values (fun i => d.column (Fin.cast two i)) outside.columns)
  let keyRound := combRound (P.laneVars + P.keyBlockVars) (keyTables d.challenges ρ) productComb
  have km := checkRounds_avoids a.keyRounds.2 d.zeta keyRound [] a.keyPart _
    (by simpa only [checked.keyCount,keyRound,Argument.values] using keyGame) (by simpa only [RoundAvoids,keyRound,List.nil_append] using outside.keyRounds)
  rw [checked.keyRounds, Option.map_some, List.nil_append] at km
  have accepts := (terminal_iff vf a four two key st W V d.tau d.challenges ρ ζ d.column main keyFinal).2
    ⟨checked.terminal,opened⟩
  apply km a.keyValue (st,W)
  change (if _ then _ else _) = _
  exact ite_eq_left accepts

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
