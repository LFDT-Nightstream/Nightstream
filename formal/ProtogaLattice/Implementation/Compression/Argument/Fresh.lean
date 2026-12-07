import ProtogaLattice.Spec.Compression.Argument.Relation

/-!
# Fresh kind-15 sum-checks at their replayed challenges

`compress/verifier.rs::verify` checks a fresh sum-check from zero for each run. Its last
claim uses the commitment and public input of that run and the named values at the fresh
point.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Circuit Compression Compression.Game Compression.Verifier Compression.Lib Compression.Algebra
open Compress.Lane
attribute [local instance] fact_nonSquare_v1

structure FreshDraws where
  alpha : Fin 25 → E
  gamma : E
  rho : Fin 25 → E

def FreshDraws.output (d : FreshDraws) (v : E) : FreshOut E 25 :=
  (d.alpha, d.gamma, List.ofFn d.rho, v)

variable {e k : ℕ} (h8 : 4+4<2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (S : CompressSetup (v1Runs h8 seed B spans)) (runs : Runs (v1Runs h8 seed B spans)) (W : Table)
  {valid : Bytes → Bool} (a : Argument (stepsOf runs) valid) (c : Fin k) (d : FreshDraws)
local notation "w" => S.freshSlice (stepsOf runs) W c
local notation "system" => DeciderKey.cs (LaneIVC.dk (X c))
local notation "cs" => FqCCS.toSpec system
local notation "pub" => FqCCS.pubSet system
local notation "inputs" => FqCCS.pubVals system (Prod.snd (RunProof.fresh (runs c)))
local notation "ncTable" => freshNCTable (E := E) (LaneIVC.b (X c)) w
local notation "ccsTable" => freshCCSTable (E := E) cs pub inputs (layOf X c) w
local notation "tables" => CompressSetup.freshTablesOf runs c w d.alpha
local notation "comb" => freshComb cs (LaneIVC.b (X c)) d.gamma

structure FreshAvoids : Prop where
  alpha : d.alpha ∉ alphaBad 25 ncTable ccsTable
  gamma : d.gamma ∉ gammaBad ncTable ccsTable d.alpha
  rounds : RoundAvoids (a.fresh c) d.rho (combRound 25 tables comb)

/-- On the fixed witness slice, an accepted fresh sum-check ending at its true value forces
the norm polynomial and CCS rows to vanish everywhere on the lane cube. -/
theorem fresh_tables_zero (value : E) (checked : checkRounds (a.fresh c) d.rho 0 = some value)
    (outside : FreshAvoids h8 seed B spans S runs W a c d)
    (finalValue : value = combTruth 25 tables comb (List.ofFn d.rho)) :
    (∀ i < 2 ^ 25, ncTable i = 0) ∧ ∀ i < 2 ^ 25, ccsTable i = 0 := by
  have truth : FreshTruth 25 8 ncTable ccsTable (CompressSetup.freshTablesOf runs c w)
      (freshComb cs (LaneIVC.b (X c))) := by
    rw [← freshDegree_v1 h8 seed B spans c]
    exact freshTruth cs pub inputs (layOf X c) (LaneIVC.b (X c)) w
  have path := freshGame_avoids truth d.alpha outside.alpha d.gamma outside.gamma
  have terminal := checkRounds_avoids (a.fresh c) d.rho (combRound 25 tables comb) [] 0 _
    ((avoids_bind ..).mp path) (by simpa only [RoundAvoids, List.nil_append] using outside.rounds)
  rw [checked, Option.map_some, List.nil_append] at terminal
  exact terminal (d.output value) rfl finalValue

/-- Under the aggregate relation, the fresh commitment and named values checked at this run's
index certify its scalar terminal value against the very same witness slice. -/
theorem fresh_final_value (publicClaims : Fin (claimCount (stepsOf runs)) → PublicClaim)
    (value : E)
    (holds : Relation (S.argParams (stepsOf runs)) (a.statement rfl publicClaims) W)
    (checked : FreshCheck (X c).b cs pub inputs (fun i => RqC.toRq ((runs c).fresh.1 i))
      d.alpha d.gamma d.rho value
      (a.statement (P := S.argParams (stepsOf runs)) rfl publicClaims
        (claimIndex (stepsOf runs) (c,false) (mem_fresh _ c)))) :
    value = combTruth 25 tables comb (List.ofFn d.rho) := by
  let index := claimIndex (stepsOf runs) (c,false) (mem_fresh _ c)
  have atIndex : claimAt (stepsOf runs) index = (c,false) := claimAt_claimIndex ..
  have certified := freshCheck_truth (S.A.map RqC.toRq)
    (fun i => layOf X (claimAt (stepsOf runs) i).1) (fun i => privOf X (claimAt (stepsOf runs) i).1)
    (fun i => runBound X (stepsOf runs) (claimAt (stepsOf runs) i).1)
    (fun i => (claimAt (stepsOf runs) i).2) S.lookups S.rowVars (S.layout (stepsOf runs))
    (a.statement rfl publicClaims) W holds index (X c).b cs pub inputs (layOf X c)
    (by simp only [atIndex]) (by simp only [atIndex, privOf])
    (fun i => RqC.toRq ((runs c).fresh.1 i)) d.alpha d.gamma d.rho value checked
  exact certified.2

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
