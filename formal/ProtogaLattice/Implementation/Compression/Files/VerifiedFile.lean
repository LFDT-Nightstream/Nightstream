import ProtogaLattice.Implementation.Compression.Transcript.Replay

/-!
# From the registered kind-15 file to its running and fresh witnesses

The reference verifier replays the file under the registered key before it checks the
sum-checks. Only the joint Akita opening is delegated, with its three requests, row,
proof bytes and replayed session (`compress/verifier.rs::checks`).
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedVerifiedFile

open Circuit CompressedArgument CompressedTranscript Compression.Verifier Compression.Algebra
attribute [local instance] fact_nonSquare_v1

variable {k : ℕ} (st : Fin k → CompressedPrefix.Statement)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)

structure File where
  parts : Fin k → CompressedPrefix.Part
  arg : Argument ns (fun _ => true)
  row : ℕ × ℕ
  draws : Draws k (claimCount ns) (tableSpan (List.ofFn ns)) arg.rounds.1.val arg.keyRounds.1.val

def read (key : Key) (pp : Fin k → CompressedPrefix.State) (bs : Bytes) : Option (File st) := do
  let (parts,tail) ← CompressedPrefix.read ns bs
  let a ← (argumentCodec ns (fun _ => true)).exact tail
  let row ← CompressedSchedule.pick (List.ofFn ns)
  let d ← replay key (fun c => CompressedTranscriptStatement.registeredParts (pp c) (st c) (parts c)) row a
  return ⟨parts,a,row,d⟩

variable {e : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
local notation "params" => S.argParams ns
local notation "vf" => S.vf ns

noncomputable def File.runs (f : File st) : Runs (v1Runs h8 seed B spans) :=
  fun c => CompressedPrefix.run h8 seed B spans c (st c) (f.parts c)

theorem read_pre (key : Key) (pp : Fin k → CompressedPrefix.State) (bs : Bytes) (f : File st)
    (ok : read st key pp bs = some f) : ∀ c, ((f.runs st h8 seed B spans) c).Pre := by
  obtain ⟨⟨parts,tail⟩,parsed,h⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨a,_,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨row,_,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨d,_,equal⟩ := Option.bind_eq_some_iff.mp h
  cases equal
  exact fun c => CompressedPrefix.pre h8 seed B spans c (st c) (parts c) ((CompressedPrefix.parsed _ _ _ _ parsed).1 c)

def lastRound {width : ℕ} : {n : ℕ} → (Fin n → Chunk width) → (Fin n → E) → E
  | 0, _, _ => 0
  | n+1, msgs, draws => roundValue (msgs (Fin.last n)) (draws (Fin.last n))

variable (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
    tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))

def atSpan {n u v l l' : ℕ} (d : Draws k n l u v) (h : l' = l) : Draws k n l' u v :=
  ⟨d.fresh,d.tau,d.omega,d.delta,d.mu,d.psi,d.xi,d.lambda,fun i => d.beta (Fin.cast h i),
    d.rho,d.column,d.zeta,d.session⟩

noncomputable def File.path (f : File st) : Replay h8 seed B spans S (f.runs st h8 seed B spans) f.arg :=
  let d : Draws k (claimCount ns) (S.layout ns).spanVars f.arg.rounds.1.val f.arg.keyRounds.1.val :=
    atSpan f.draws span
  ⟨d.fresh, fun c => lastRound (f.arg.fresh c) (d.fresh c).rho,
   d.aggregate f.arg params four, lastRound f.arg.rounds.2 d.rho, lastRound f.arg.keyRounds.2 d.zeta⟩

/-- The caller registers the key. The opening verifier receives the selected row, the session,
the ordered key/witness/inverse requests, and the exact opening proof bytes. -/
abbrev VerifyOpening := Key → (ℕ × ℕ) → Bytes → (Fin 3 → OpeningRequest) → Bytes → Bool

variable (two : (S.vf (CompressedPrefix.Statement.steps ∘ st)).columnVars = 2) (key : Key) (verifyOpening : VerifyOpening)
local notation "pathOf" => File.path st h8 seed B spans S four span
local notation "runsOf" => File.runs st h8 seed B spans

noncomputable def File.requests (f : File st) : Fin 3 → OpeningRequest :=
  let d := (pathOf f).aggregate
  let P := S.argParams (stepsOf (runsOf f))
  f.arg.openings key.commitment.2.val (rowPoint P.rowVars d.challenges.omega) (List.ofFn d.rho) (List.ofFn d.zeta)
    d.column P.spanVars (S.vf ns).zeros

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

open Classical in
noncomputable def accepted (f : File st) : Bool :=
  seed == ScheduledFile.pinnedSeed && S.rowVars == 5 && decide ((S.vf ns).zeros = f.row.2 - tableSpan (List.ofFn ns) - 2) &&
    decide (Passing h8 seed B spans S (runsOf f) f.arg (pathOf f) four) &&
    verifyOpening key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val

noncomputable def checked (bs : Bytes) : Option (File st) :=
  (read st key (fun c => (v1Runs h8 seed B spans c).ppElems) bs).filter
    (accepted st h8 seed B spans S four span key verifyOpening)

theorem witnesses (bs : Bytes) (f : File st) (ok : checked st h8 seed B spans S four span key verifyOpening bs = some f)
    (wf : WellFormed params) (small : ∀ i, 2 ^ ((S.layout ns).witness i).vars < Params.v1Modulus)
    (fits : ∀ i, ((S.layout ns).witness i).vars - 6 ≤ (S.layout ns).keyBlockVars)
    (W V : Table)
    (soundOpening : verifyOpening key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val = true →
      ∀ i, let request := f.requests st h8 seed B spans S four span key i
           request.value = Compression.Lib.mle request.point (openingTable (P := params) W V i))
    (outside : Outside h8 seed B spans S (runsOf f) f.arg (pathOf f) two W V) :
    S.Clear ⟨runsOf f,(pathOf f).freshOutput h8 seed B spans S (runsOf f) f.arg,
      (pathOf f).statement h8 seed B spans S (runsOf f) f.arg,W⟩ := by
  obtain ⟨decoded,good⟩ := Option.filter_eq_some_iff.mp ok
  simp only [accepted,Bool.and_eq_true,decide_eq_true_eq] at good
  have rows : 17 ≤ 2 ^ S.rowVars := by rw [beq_iff_eq.mp good.1.1.1.2]; decide
  have opened : OpenedAt f.arg (pathOf f).aggregate vf key.commitment.2.val W V := by
    intro i
    exact soundOpening good.2 i
  exact clear h8 seed B spans S (runsOf f) f.arg (pathOf f) four two wf small rows fits
    (read_pre st h8 seed B spans key _ bs f decoded) key.commitment.2.val W V good.1.2 opened outside

end ProtogaLattice.Exec.IVC.Lane.CompressedVerifiedFile
