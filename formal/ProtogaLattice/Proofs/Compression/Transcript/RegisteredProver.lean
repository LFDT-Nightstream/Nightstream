import ProtogaLattice.Proofs.Compression.Argument.Registered
import ProtogaLattice.Proofs.Compression.Argument.LaneSender
import ProtogaLattice.Proofs.Compression.Transcript.SendFile

/-! # A single kind-15 producer for the running and fresh witnesses -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered

open Circuit Compression.Verifier Compression.Lib Compression.Algebra
open CompressSetup CompressedVerifiedFile CompressedTranscript Online
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey
local notation "q" => ProtogaLattice.Params.v1Modulus

section
variable (params : Compression.Verifier.Params Base E) (four : params.lookups = 4)
  (w : Weights params.claims params.spanVars)

def lookupPoint (i : Fin params.lookups) : Base :=
  (w.tau (Fin.cast four i)).val

def mainPoint : Challenges params :=
  ((w.mu,w.omega,w.delta,0), (fun i => w.psi (Fin.cast four i)), (w.xi,w.lam), w.beta)

end

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block q 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (S : CompressSetup (v1Runs h8 seed B spans)) (runs : Runs (v1Runs h8 seed B spans))
  (wr wf : Fin k → Fin (2^19) → RqC q 64) (four : S.lookups = 4)
local notation "ns" => stepsOf runs
local notation "P" => S.argParams ns
local notation "L" => S.layout ns
local notation "getBatch" => batch h8 seed B spans S runs wr wf

noncomputable def online : Prover k (claimCount ns) (L).spanVars (L).witnessVars (6 + (L).keyBlockVars) where
  perRun := LaneReuse.reference h8 seed B spans runs wf
  named := named h8 seed B spans S runs wr wf
  main f w :=
    let z := getBatch f
    let τ := lookupPoint P four w
    let tables := mainTables P z.statement z.W (MainLane.inverses P z.W τ) τ (mainPoint P four w)
    TExpr.prover (TableRounds.columns _ tables) MainRounds.expression
  values f w rho :=
    let W := (getBatch f).W
    ⟨witnessValue P W rho,inverseValues P four W (lookupPoint P four w) rho,keyPart P (mainPoint P four w) rho⟩
  key _ w rho :=
    TExpr.prover (TableRounds.columns _ (keyTables (mainPoint P four w) (List.ofFn rho))) TableRounds.product
  keyValue w zeta := keyValue P (mainPoint P four w) zeta

local notation "p" => online h8 seed B spans S runs wr wf four

variable {valid : Bytes → Bool} (b : Blobs valid) (hm : (S.layout (stepsOf runs)).witnessVars < q)
  (hl : 6 + (S.layout (stepsOf runs)).keyBlockVars < q)
  (d : Draws k (claimCount (stepsOf runs)) (S.layout (stepsOf runs)).spanVars
    (S.layout (stepsOf runs)).witnessVars (6 + (S.layout (stepsOf runs)).keyBlockVars))

noncomputable def asPath (a : Argument ns valid) (ds : Draws k (claimCount ns) (L).spanVars
    a.rounds.1.val a.keyRounds.1.val) : Replay h8 seed B spans S runs a :=
  ⟨ds.fresh, fun c => lastRound (a.fresh c) (ds.fresh c).rho, ds.aggregate a P four,
    lastRound a.rounds.2 ds.rho, lastRound a.keyRounds.2 ds.zeta⟩

def PassingAt (a : Argument ns valid) (ds : Draws k (claimCount ns) (L).spanVars
    a.rounds.1.val a.keyRounds.1.val) : Prop :=
  Passing h8 seed B spans S runs a (asPath h8 seed B spans S runs four a ds) four

local notation "arg" => Prover.argument p b hm hl d

theorem online_argument :
    (Sigma.mk arg d : Σ a : Argument ns valid, Draws k (claimCount ns) (L).spanVars
      a.rounds.1.val a.keyRounds.1.val) =
      Sigma.mk (produce h8 seed B spans S runs wr wf arg four hm hl d) d := by
  unfold produce MainLane.Batch.reference
  simp only [Prover.argument,online]
  erw [show (fun i => freshWire (LaneReuse.reference h8 seed B spans runs wf i) (d.fresh i)) =
        (fun i => laneFresh h8 seed B spans runs i (wf i) (d.fresh i)) from
          funext fun i => LaneReuse.reference_wire h8 seed B spans runs wf i (d.fresh i)]
  erw [← wire_table,← wire_table]
  rfl

theorem online_passing
    (runOK : ∀ c, laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs
      (X c).key (runBound X ns c) (runs c).running (wr c) = true)
    (freshOK : ∀ c, FreshOK (X c) (runs c).fresh (wf c))
    (packed : MainLane.Packed L 25 (fun i => runBound X ns (claimAt ns i).1)
      (fun i => (claimAt ns i).2))
    (positive : 0 < (L).witnessVars)
    (rows : 17 ≤ 2 ^ S.rowVars) (keyFits : 19 ≤ (L).keyBlockVars)
    (regular : ∀ c, ((P).shape c).lookup = true → ∀ j, ∀ v < 2 * ((P).shape c).bound + 1,
      tau P four d j ≠ tableValue ((P).shape c).bound v)
    (rowPointOK : ∀ i < S.rowVars, 1 + d.omega ^ 2 ^ i ≠ 0) :
    PassingAt h8 seed B spans S runs four arg d := by
  let ok (pair : Σ a : Argument ns valid, Draws k (claimCount ns) (L).spanVars
      a.rounds.1.val a.keyRounds.1.val) :=
    PassingAt h8 seed B spans S runs four pair.1 pair.2
  change ok ⟨arg,d⟩
  rw [online_argument]
  exact passing h8 seed B spans S runs wr wf arg four hm hl d runOK freshOK packed positive rows
    keyFits regular rowPointOK

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered
