import ProtogaLattice.Proofs.History.Checkpoint.Physical.Fold
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Codec

/-! # Finite checked break reports from the physical fold’s returned rows -/

namespace ProtogaLattice.Exec.IVC.CheckpointPhysicalReport
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockChosen
  CheckpointBlockLeaf CheckpointLambdaProgram CheckpointEightProgram CheckpointLambdaPair
  CheckpointKernelCheck CheckpointRealInitial CheckpointNestedBlock HistoryFoldCollision
local notation "Q" => Params.v1Modulus

abbrev Acc := CheckpointGamma.Acc
abbrev Kernel := Fin (2^19) → RqC Q 64

inductive Report
  | digest (left right : Acc)
  | msis (witness : Kernel)

variable (a : Application) (seed : List UInt8)

def checked : Report → Bool
  | .digest x y =>
      decide (laneAccBytes x ≠ laneAccBytes y) &&
        decide ((a.lane seed).xof.digest x = (a.lane seed).xof.digest y)
  | .msis v => kernel a seed v

theorem digest_iff (x y : Acc) :
    checked a seed (.digest x y) = true ↔ x ≠ y ∧ (a.lane seed).xof.digest x = (a.lane seed).xof.digest y := by
  simp only [checked,Bool.and_eq_true,decide_eq_true_eq]
  exact and_congr_left' ⟨fun ne eq => ne (congrArg laneAccBytes eq),fun ne eq =>
    ne (LaneCost.VerifierCompact.acc_injective eq)⟩

theorem msis_iff (v : Kernel) : checked a seed (.msis v) = true ↔ (a.relation seed).breaks v :=
  kernel_iff a seed v

theorem digest_deployed (x : Acc) :
    (a.lane seed).xof.digest x = Duplex.bytesOfElems (Circuit.laneAccDigest 2 Params.v1.words x) := by
  change Duplex.bytesOfElems (Duplex.hash Duplex.v1
    (Duplex.tag accDomainLabel Params.v1.words (laneAccPattern 64 17 6 19 4 3 1))
    (Duplex.elemsOfBytes (laneAccBytes x)) 4) = _
  rw [Circuit.laneAccBytes_eq, Circuit.elemsOfBytes_bytesOfElems (by decide)]
  rfl

def encode : Report → List UInt8
  | .digest x y => 0 :: laneAccBytes x ++ laneAccBytes y
  | .msis v => 1 :: RqC.encodeVec v

def decode : List UInt8 → Option Report
  | tag :: bs =>
    if tag = 0 then
      (decodePair 15824 (LaneAccCodec.parse (by decide : Q ≤ 2^64))
        (LaneAccCodec.parse (by decide : Q ≤ 2^64)) bs).map (fun z : Acc × Acc => .digest z.1 z.2)
    else if tag = 1 then (RqC.decodeVec _ bs).map Report.msis else none
  | [] => none

theorem decode_encode (r : Report) : decode (encode r) = some r := by
  have hq : Q ≤ 2^64 := by decide
  cases r with
  | digest x y =>
    have len (z : Acc) : (laneAccBytes z).length = 15824 := LaneCost.accumulator_size z
    have good : decodePair 15824 (LaneAccCodec.parse hq) (LaneAccCodec.parse hq)
        (laneAccBytes x ++ laneAccBytes y) = some (x,y) :=
      (decodePair_eq_some_iff (LaneAccCodec.canonical hq) len (LaneAccCodec.canonical hq) _ _).mpr rfl
    simp only [encode,List.cons_append,decode,ite_true,good,Option.map_some]
  | msis v =>
    have good : RqC.decodeVec (2^19) (RqC.encodeVec v) = some v :=
      (RqC.decodeVec_eq_some_iff hq _ _).mpr rfl
    simp only [encode,decode,show (1 : UInt8) ≠ 0 by decide,ite_false,ite_true,good,Option.map_some]

def checkBytes (bs : List UInt8) : Bool := (decode bs).any (checked a seed)

theorem checkBytes_encode (r : Report) : checkBytes a seed (encode r) = checked a seed r := by
  rw [checkBytes,decode_encode]
  rfl

theorem checkBytes_iff (bs : List UInt8) :
    checkBytes a seed bs = true ↔ ∃ r, decode bs = some r ∧ checked a seed r = true := by
  cases h : decode bs with
  | none => simp [checkBytes,h]
  | some r => simp [checkBytes,h]

def indices : List Index :=
  [false,true].flatMap fun b => [false,true].flatMap fun c => (List.finRange 4).map fun j => (b,c,j)

theorem mem_indices (i : Index) : i ∈ indices := by
  obtain ⟨b,c,j⟩ := i
  cases b <;> cases c <;> simp [indices]

def digestIndices : List (Index × Index) :=
  indices.flatMap fun i => indices.map fun j => (i,j)

def kernelIndices : List (Index × Index × Index) :=
  indices.flatMap fun i => indices.flatMap fun j => indices.map fun k => (i,j,k)

def test (r : Report) : Option Report := if checked a seed r then some r else none

theorem test_some {r v : Report} (got : test a seed r = some v) :
    checked a seed v = true := by
  unfold test at got
  split at got
  · cases got; assumption
  · contradiction

variable (p : Bool → World) (t : Bool → Eight a seed)

def row (i : Index) : Row a seed := records a seed (t i.1) i.2.1 i.2.2
noncomputable def leaf (i : Index) : Leaf :=
  CheckpointLeaf.read a seed (leafOracle a seed (worlds a seed (p i.1) (t i.1) i.2.1 i.2.2)) (row a seed t i)

def digestReport (i : Index × Index) : Report :=
  .digest (row a seed t i.1).1.running (row a seed t i.2).1.running

noncomputable def kernelReport (i : Index × Index × Index) : Report :=
  .msis (difference (leaf a seed p t i.1) (leaf a seed p t i.2.1) (leaf a seed p t i.2.2))

noncomputable def searchPair : Option Report :=
  (digestIndices.findSome? fun i => test a seed (digestReport a seed t i)).orElse
    (fun () => kernelIndices.findSome? fun i => test a seed (kernelReport a seed p t i))

theorem searchPair_some {v : Report} (got : searchPair a seed p t = some v) :
    checked a seed v = true := by
  unfold searchPair at got
  cases h : digestIndices.findSome? (fun i => test a seed (digestReport a seed t i)) with
  | none =>
    rw [h,Option.orElse_none] at got
    obtain ⟨i,_,found⟩ := List.exists_of_findSome?_eq_some got
    exact test_some a seed found
  | some r =>
    rw [h,Option.orElse_some] at got
    have eq := Option.some.inj got
    subst v
    obtain ⟨i,_,found⟩ := List.exists_of_findSome?_eq_some h
    exact test_some a seed found

theorem searchPair_exists (br : Break a seed p t) :
    ∃ r, searchPair a seed p t = some r := by
  cases out : searchPair a seed p t with
  | some v => exact ⟨v,rfl⟩
  | none =>
    exfalso
    unfold searchPair at out
    change (_ <|> _) = none at out
    rw [Option.orElse_eq_none] at out
    obtain ⟨digestNone,kernelNone⟩ := out
    rw [List.findSome?_eq_none_iff] at digestNone kernelNone
    rcases br with ⟨i,j,collision⟩ | ⟨i,j,k,solution⟩
    · have hit := digestNone (i,j) (by simp [digestIndices,mem_indices])
      have ok : checked a seed (digestReport a seed t (i,j)) = true := (digest_iff a seed _ _).mpr collision
      simp [test,ok] at hit
    · have hit := kernelNone (i,j,k) (by simp [kernelIndices,mem_indices])
      have ok : checked a seed (kernelReport a seed p t (i,j,k)) = true := solution
      simp [test,ok] at hit

inductive Probe
  | lambda
  | round (j : Fin 25)
  | initial

def probes : List Probe := [.lambda] ++ (List.finRange 25).map Probe.round ++ [.initial]

theorem mem_probes (g : Probe) : g ∈ probes := by cases g <;> simp [probes]

variable (original : World) (root : Sixteen a seed) (alts : Fin 25 → World × Sixteen a seed)
  (q : World) (alt : Eight a seed)

def probeWorld : Probe → Bool → World
  | .lambda => fun b => if b then root.2.1 else original
  | .round j => fun b => if b then (alts j).1 else original
  | .initial => fun b => if b then q else original

def probeEight : Probe → Bool → Eight a seed
  | .lambda => fun b => if b then root.2.2 else root.1
  | .round j => fun b => (if b then (alts j).2 else root).1
  | .initial => fun b => if b then alt else root.1

noncomputable def find : Option Report :=
  probes.findSome? fun g =>
    searchPair a seed (probeWorld a seed original root alts q g) (probeEight a seed root alts alt g)

theorem find_checked {v : Report} (got : find a seed original root alts q alt = some v) :
    checked a seed v = true := by
  obtain ⟨g,_,found⟩ := List.exists_of_findSome?_eq_some got
  exact searchPair_some a seed _ _ found

theorem find_exists (result : ExtractedOrBreak a seed original root alts q alt)
    (unextracted : ¬root.1.1.1.1.1.Extracted (a.relation seed)
      (asOpening (opening a seed original root.1))) :
    ∃ v, find a seed original root alts q alt = some v ∧ checked a seed v = true := by
  have someProbe : ∃ g, Break a seed (probeWorld a seed original root alts q g) (probeEight a seed root alts alt g) := by
    rcases result with h | ⟨j,h⟩ | h | extracted
    · exact ⟨.lambda,h⟩
    · exact ⟨.round j,h⟩
    · exact ⟨.initial,h⟩
    · exact (unextracted extracted).elim
  obtain ⟨g,h⟩ := someProbe
  cases out : find a seed original root alts q alt with
  | some v => exact ⟨v,rfl,find_checked a seed original root alts q alt out⟩
  | none =>
    exfalso
    have noneAt := List.findSome?_eq_none_iff.mp out g (mem_probes g)
    obtain ⟨r,yes⟩ := searchPair_exists a seed _ _ h
    rw [yes] at noneAt
    contradiction


abbrev Output := (Sixteen a seed × CheckpointAllRounds.Alternates a seed) × World × Eight a seed

noncomputable def fromOutput (p : World) (out : Output a seed) : Option Report :=
  find a seed p out.1.1 out.1.2 out.2.1 out.2.2

theorem fromOutput_checked (p : World) (out : Output a seed) (v : Report)
    (got : fromOutput a seed p out = some v) : checkBytes a seed (encode v) = true :=
  (checkBytes_encode a seed v).trans (find_checked a seed p out.1.1 out.1.2 out.2.1 out.2.2 got)

theorem on_returned (p : World) (out : Output a seed)
    (result : ExtractedOrBreak a seed p out.1.1 out.1.2 out.2.1 out.2.2)
    (unextracted : ¬out.1.1.1.1.1.1.1.Extracted (a.relation seed)
      (asOpening (opening a seed p out.1.1.1))) :
    ∃ v, fromOutput a seed p out = some v ∧ checkBytes a seed (encode v) = true := by
  obtain ⟨v,h,valid⟩ := find_exists a seed p out.1.1 out.1.2 out.2.1 out.2.2 result unextracted
  exact ⟨v,h,(checkBytes_encode a seed v).trans valid⟩

theorem on_physical (A : Producer a seed) (slack n m k u z cap : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
    (rounds : Retry.Tape (CheckpointLambdaTrial.Coin slack) z) (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) cap)
    (p : World) (out : Output a seed)
    (hit : (CheckpointPhysicalFold.run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p).1 = some out)
    (unextracted : ¬out.1.1.1.1.1.1.1.Extracted (a.relation seed)
      (asOpening (opening a seed p out.1.1.1))) :
    ∃ v, fromOutput a seed p out = some v ∧ checkBytes a seed (encode v) = true :=
  on_returned a seed p out
    (CheckpointPhysicalFold.run_result a seed A slack n m k u z cap inner middle sigma lambda rounds bits p
      out.1.1 out.1.2 out.2.1 out.2.2 hit) unextracted

end ProtogaLattice.Exec.IVC.CheckpointPhysicalReport
