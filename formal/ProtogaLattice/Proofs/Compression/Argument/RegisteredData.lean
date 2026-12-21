import ProtogaLattice.Proofs.Compression.Argument.FreshRounds
import ProtogaLattice.Proofs.Compression.Verifier.AggregateRounds
import ProtogaLattice.Implementation.Compression.Files.VerifiedFile

/-! # The registered kind-15 sum-check messages at supplied draws -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered

open Circuit Compression.Verifier Compression.Lib Compression.Algebra
open Compress Compress.Lane CompressSetup CompressedVerifiedFile CompressedTranscript
attribute [local instance] fact_nonSquare_v1
local notation "q" => ProtogaLattice.Params.v1Modulus

def encodeNamed (claim : ClaimValues Base E) : Fin 5 → Chunk 64 :=
  Fin.cons (fun j => claim.evalK j) (fun m j => claim.evalA m j)

section Fields
variable {k : ℕ} (P : Compression.Verifier.Params Base E) (four : P.lookups = 4)
  (d : Draws k P.claims P.spanVars P.witnessVars (P.laneVars + P.keyBlockVars))

def tau (j : Fin P.lookups) : Base := (d.tau (Fin.cast four j)).val

def challenges : Challenges P :=
  ((d.mu,d.omega,d.delta,0), (fun i => d.psi (Fin.cast four i)), (d.xi,d.lambda), d.beta)

def witnessValue (W : Table) (rho : Fin P.witnessVars → E) : E :=
  mle (List.ofFn rho) (fun x => algebraMap Base E (W x))

def inverseValues (W : Table) (τ : Fin P.lookups → Base) (rho : Fin P.witnessVars → E) : Chunk 4 :=
  fun i => columnAt P (MainLane.inverses P W τ) (List.ofFn rho) (Fin.cast four.symm i)

def keyPart (ch : Challenges P) (rho : Fin P.witnessVars → E) : E :=
  keyTrue P ch (List.ofFn rho)

def keyValue (ch : Challenges P) (zeta : Fin (P.laneVars + P.keyBlockVars) → E) : E :=
  mle (List.ofFn zeta ++ rowPoint P.rowVars ch.omega)
    (keyTable P.lanes P.keyBlockVars P.rows fun i j h => algebraMap Base E (P.key i j h))

end Fields

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block q 4)
  (spans : Fin k → List Span)
local notation "X" => v1Runs h8 seed B spans
variable (S : CompressSetup (v1Runs h8 seed B spans)) (runs : Runs (v1Runs h8 seed B spans))
  (wr wf : Fin k → Fin (2^19) → RqC q 64)
local notation "ns" => stepsOf runs
local notation "P" => S.argParams ns
local notation "L" => S.layout ns

noncomputable def freshMessages (fresh : Fin k → FreshDraws) (c : Fin k) : Fin 25 → Chunk 9 :=
  laneFresh h8 seed B spans runs c (wf c) (fresh c)

noncomputable def outputs (fresh : Fin k → FreshDraws) (c : Fin k) : FreshOut E 25 :=
  (fresh c).output (lastRound (freshMessages h8 seed B spans runs wf fresh c) (fresh c).rho)

noncomputable def batch (fresh : Fin k → FreshDraws) : MainLane.Batch 17 6 19 e 4 (claimCount ns) :=
  let f := outputs h8 seed B spans runs wf fresh
  let claim := claimAt ns
  { key := S.A.map RqC.toRq
    lanes := fun i => layOf X (claim i).1
    cs := fun i => privOf X (claim i).1
    bound := fun i => runBound X ns (claim i).1
    table := fun i => (claim i).2
    lookups := S.lookups
    rowVars := S.rowVars
    layout := L
    point := fun i => claimPoint runs f (claim i)
    slack := fun i => claimSlack runs (claim i)
    witness := fun i => claimWit wr wf (claim i) }

noncomputable def named (fresh : Fin k → FreshDraws) (i : Fin (claimCount ns)) : Fin 5 → Chunk 64 :=
  encodeNamed ((batch h8 seed B spans S runs wr wf fresh).statement i)

variable {valid : Bytes → Bool} (a : Argument (stepsOf runs) valid) (four : S.lookups = 4)
  (fits : (S.layout (stepsOf runs)).witnessVars < q) (width : 6 + (S.layout (stepsOf runs)).keyBlockVars < q)
  (d : Draws k (claimCount (stepsOf runs)) (S.layout (stepsOf runs)).spanVars (S.layout (stepsOf runs)).witnessVars (6 + (S.layout (stepsOf runs)).keyBlockVars))

/-- Replace the fresh, named, main and key fields. Only the two commitments and opening
are inherited from the supplied argument. -/
noncomputable def produce : Argument ns valid :=
  let b := batch h8 seed B spans S runs wr wf d.fresh
  let fields := {a with
    fresh := freshMessages h8 seed B spans runs wf d.fresh
    named := named h8 seed B spans S runs wr wf d.fresh}
  b.reference (tau P four d) (challenges P four d) fields four fits d.rho width d.zeta

local notation "arg" => produce h8 seed B spans S runs wr wf a four fits width d

noncomputable def path : Replay h8 seed B spans S runs arg :=
  ⟨d.fresh, fun c => lastRound ((arg).fresh c) (d.fresh c).rho, d.aggregate arg P four,
    lastRound (arg).rounds.2 d.rho, lastRound (arg).keyRounds.2 d.zeta⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered
