import ProtogaLattice.Implementation.Compression.Argument.Key28Clear
import ProtogaLattice.Implementation.Compression.Files.VerifiedFile
import ProtogaLattice.Implementation.Compression.Key.Key28Bytes

/-! # Rank-16 kind-15 verification above the joint opening -/

namespace ProtogaLattice.Exec.IVC.Lane.Key28File

open Circuit Key28Transcript Compression.Algebra
open CompressedArgument (Bytes Base Table OpeningRequest openingTable)
open CompressedVerifiedFile (lastRound)
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

variable {k : ℕ} (st : Fin k → Statement) (key : Key) (vkBytes : Bytes) (ranks : Fin k → ℕ) (pp : Fin k → State)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "width" => Key28Schedule.tableSpan (List.ofFn ns)

structure ReplayedFile where
  file : File st
  row : ℕ × ℕ
  draws : Draws k (claimCount ns) width file.main.1.val file.keyRounds.1.val

def File.runWords {st : Fin k → Statement} (f : File st) (pp : Fin k → State) (i : Fin k) :=
  registeredParts (pp i) (st i) (f.parts i)

def replayRead (bs : Bytes) : Option (ReplayedFile st) := do
  let f ← read st key vkBytes ranks pp bs
  let row ← Key28Schedule.pick (List.ofFn ns)
  guard (row.1 == key.mainRounds)
  let draws ← replay key (f.runWords pp) row f
  return ⟨f,row,draws⟩

theorem replayRead_iff (bs : Bytes) (rf : ReplayedFile st) :
    replayRead st key vkBytes ranks pp bs = some rf ↔
      read st key vkBytes ranks pp bs = some rf.file ∧
      Key28Schedule.pick (List.ofFn ns) = some rf.row ∧ rf.row.1 = key.mainRounds ∧
      replay key (rf.file.runWords pp) rf.row rf.file = some rf.draws := by
  constructor
  · intro ok
    obtain ⟨f,hf,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨row,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,guarded,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨d,hd,eq⟩ := Option.bind_eq_some_iff.mp ok
    cases eq
    exact ⟨hf,hr,by simpa [guard] using guarded,hd⟩
  · rintro ⟨hf,hr,h,hd⟩
    simp only [replayRead,hf,hr,h,hd,beq_self_eq_true,guard,ite_true,
      Option.bind_some,pure,Bind.bind]

variable {e : ℕ} (h8 : 4+4 < 2^e) (seed : Bytes) (B : Block Params.v1Modulus 4) (spans : List Span)
  (S : RadixCompressSetup 7 (Key28.lanes (v2Key28LaneIVC h8 seed B spans) k))
  (four : S.lookups = 4)
  (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
    Key28Schedule.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))

local notation "X" => v2Key28LaneIVC h8 seed B spans
local notation "params" => S.argParams ns
local notation "vf" => S.vf ns

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

noncomputable def ReplayedFile.runs (rf : ReplayedFile st) : Runs (Key28.lanes X k) :=
  rf.file.runs h8 seed B spans

theorem File.pre (f : File st) (legal : ∀ i, 1 ≤ (st i).steps ∧ (st i).steps ≤ 64) :
    ∀ c, (f.runs h8 seed B spans c).Pre := by
  intro c
  refine ⟨(legal c).1,(legal c).2,funext fun j => ?_,?_⟩
  · let s := st c
    let p := f.parts c
    let digest := key28StateHash (X).ppElems s.steps s.z0 s.zn p.running
    change Fin.append p.input digest (Fin.natAdd 4 j) = (X).stateHash
      ⟨(X).ppElems,s.steps,s.z0,s.zn,p.running⟩ j
    exact (Fin.append_right p.input digest j).trans (congrFun (key28StateHash_eq h8 seed B spans _ _ _ _ _) j)
  · change (st c).steps = 1 → (f.parts c).running = laneInitAcc
    intro one
    exact dite_eq_left one

noncomputable def ReplayedFile.path (rf : ReplayedFile st) : Replay h8 seed B spans S rf.file :=
  let d := rf.draws
  let aggregate : AggregateDraws rf.file params := {
    tau := fun i => ((d.tau (Fin.cast four i)).val : Base)
    challenges := ((d.mu,d.omega,d.delta,0), (fun i => d.psi (Fin.cast four i)),
      (d.xi,d.lambda), fun i => d.beta (Fin.cast span i))
    rho := d.rho
    column := d.column
    zeta := d.zeta }
  ⟨d.fresh, fun c => lastRound (rf.file.fresh c) (d.fresh c).rho, aggregate,
    lastRound rf.file.main.2 d.rho, lastRound rf.file.keyRounds.2 d.zeta⟩

/-- Check the selected row, replayed session, ordered key, witness and inverse requests, and proof bytes. -/
abbrev VerifyOpening := Key → (ℕ × ℕ) → Bytes → (Fin 3 → OpeningRequest) → Bytes → Bool

variable (two : (S.vf (CompressedPrefix.Statement.steps ∘ st)).columnVars = 2)
  (verifyOpening : VerifyOpening)

local notation "pathOf" => ReplayedFile.path st h8 seed B spans S four span
local notation "runsOf" => ReplayedFile.runs st h8 seed B spans

noncomputable def ReplayedFile.requests (rf : ReplayedFile st) : Fin 3 → OpeningRequest :=
  let d := (pathOf rf).aggregate
  rf.file.openings key.commitment (rowPoint 4 d.challenges.omega) (List.ofFn d.rho) (List.ofFn d.zeta)
    d.column width (vf).zeros

open Classical in
noncomputable def accepted (rf : ReplayedFile st) : Bool :=
  vkBytes == Key28Transcript.key28Bytes && seed == ScheduledFile.pinnedSeed && key.commitmentBytes == 471 &&
    S.rowVars == 4 && (vf).zeros == rf.row.2 - width - 2 &&
    decide (Passing h8 seed B spans S rf.file (pathOf rf) four) &&
    verifyOpening key rf.row rf.draws.sessionBytes (rf.requests st key h8 seed B spans S four span)
      rf.file.opening.2.val

noncomputable def checked (bs : Bytes) : Option (ReplayedFile st) :=
  (replayRead st key vkBytes ranks (fun _ => (X).ppElems) bs).filter
    (accepted st key vkBytes h8 seed B spans S four span verifyOpening)

noncomputable def verifyRegisteredBits (input : List Bool) : Option (Runs (Key28.lanes X k)) := do
  let bs ← AdaptiveFoldGame.readOctets input
  let rf ← checked st key vkBytes ranks h8 seed B spans S four span verifyOpening bs
  return runsOf rf

theorem witnesses (bs : Bytes) (rf : ReplayedFile st)
    (ok : checked st key vkBytes ranks h8 seed B spans S four span verifyOpening bs = some rf)
    (wf : Compression.Verifier.WellFormed params)
    (small : ∀ i, 2 ^ ((S.layout ns).witness i).vars < Params.v1Modulus)
    (fits : ∀ i, ((S.layout ns).witness i).vars - 6 ≤ (S.layout ns).keyBlockVars)
    (W V : Table)
    (soundOpening : verifyOpening key rf.row rf.draws.sessionBytes (rf.requests st key h8 seed B spans S four span)
      rf.file.opening.2.val = true →
      ∀ i, let request := rf.requests st key h8 seed B spans S four span i
           request.value = Compression.Lib.mle request.point (openingTable (P := params) W V i))
    (outside : Outside h8 seed B spans S rf.file (pathOf rf) two W V) :
    S.Clear ⟨runsOf rf,(pathOf rf).freshOutput h8 seed B spans S rf.file,
      (pathOf rf).statement h8 seed B spans S rf.file,W⟩ := by
  obtain ⟨decoded,good⟩ := Option.filter_eq_some_iff.mp ok
  have parsed := ((replayRead_iff st key vkBytes ranks _ bs rf).mp decoded).1
  obtain ⟨_,_,parsed⟩ := Option.bind_eq_some_iff.mp parsed
  have legal := (of_decide_eq_true (Option.filter_eq_some_iff.mp parsed).2).2.2.1
  simp only [accepted,Bool.and_eq_true,decide_eq_true_eq] at good
  have row := beq_iff_eq.mp good.1.1.1.2
  have rows : 16 ≤ 2 ^ S.rowVars := by rw [row]; decide
  have opened : OpenedAt rf.file (pathOf rf).aggregate vf key.commitment W V := by
    let d := (pathOf rf).aggregate
    change ∀ i, let o := rf.file.openings key.commitment (rowPoint S.rowVars d.challenges.omega)
                  (List.ofFn d.rho) (List.ofFn d.zeta) d.column (S.layout ns).spanVars (vf).zeros i
                o.value = Compression.Lib.mle o.point (openingTable (P := params) W V i)
    rw [row,span]
    exact soundOpening good.2
  exact clear h8 seed B spans S rf.file (pathOf rf) four two wf small rows fits
    (File.pre st h8 seed B spans rf.file legal) key.commitment W V good.1.2 opened outside

end ProtogaLattice.Exec.IVC.Lane.Key28File
