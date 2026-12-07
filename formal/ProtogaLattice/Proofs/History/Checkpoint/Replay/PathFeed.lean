import ProtogaLattice.Proofs.History.Submission.FileSchedule

/-! # Realizing interactive fold paths with canonical field and ring encodings -/

namespace ProtogaLattice.Exec.IVC.HistoryPathFeed

open HistoryChallengeSchedule HistoryAddressResume OracleComp OracleSpec

abbrev Rows := List (List UInt8)

def pop : QueryImpl Spec (StateM Rows) := ⟨fun _ rows => (rows.headD [],rows.tail)⟩

def feed {α : Type} (A : Program α) (rows : Rows) := (simulateQ pop A).run rows

theorem feed_pure {α : Type} (x : α) (rows : Rows) : feed (pure x) rows = (x,rows) := rfl

theorem feed_bind {α β : Type} (A : Program α) (f : α → Program β) (rows : Rows) :
    feed (A >>= f) rows = feed (f (feed A rows).1) (feed A rows).2 := by
  simp only [feed,simulateQ_bind,StateT.run_bind]
  rfl

theorem feed_log {α : Type} (H : Transcript → ℕ → List UInt8) (A : Program α) (tail : Rows) :
    feed A ((runLog (answer H) A).map (fun e => e.2) ++ tail) = (evalWithAnswerFn (answer H) A,tail) := by
  induction A using OracleComp.inductionOn with
  | pure x => rfl
  | query_bind q next ih =>
    rw [runLog_query_bind,List.map_cons,List.cons_append,feed_bind]
    exact ih _

theorem feed_output {α : Type} (H : Transcript → ℕ → List UInt8) (A : Program α) (rows : Rows)
    (logged : (runLog (answer H) A).map (fun e => e.2) = rows) :
    (feed A rows).1 = evalWithAnswerFn (answer H) A := by
  have eq := feed_log H A []
  rw [logged,List.append_nil] at eq
  exact congrArg Prod.fst eq

theorem read_feed (tr : Transcript) (label : String) (kind : UInt8) (count n : ℕ) (bs : List UInt8) (tail : Rows) :
    feed (read tr label kind count n) (bs :: tail) = ((bs,tr ++ [⟨.squeeze,labelBytes label,kind :: wordBytes 4 count⟩]),tail) := rfl

variable {q r : ℕ} [NeZero q]

theorem rounds_feed (tr : Transcript) (msgs : Rows) (bs : Rows) (same : bs.length = msgs.length) (tail : Rows) :
    (feed (rounds q r tr msgs) (bs ++ tail)).1.1 = bs.map (sampleE q r) ∧
    (feed (rounds q r tr msgs) (bs ++ tail)).2 = tail := by
  induction msgs generalizing tr bs with
  | nil => obtain rfl := List.eq_nil_of_length_eq_zero same; exact ⟨rfl,rfl⟩
  | cons msg ms ih =>
    cases bs with
    | nil => simp at same
    | cons x xs =>
      simp only [List.length_cons,Nat.add_right_cancel_iff] at same
      let next := (tr.absorb "sum/round" msg) ++ [⟨.squeeze,labelBytes "sum/r",kindE :: wordBytes 4 1⟩]
      obtain ⟨vals,rest⟩ := ih next xs same
      simp only [rounds,List.cons_append,feed_bind,read_feed,List.map_cons]
      change sampleE q r x :: (feed (rounds q r next ms) (xs ++ tail)).1.1 = _ ∧ _
      exact ⟨congrArg (List.cons _) vals,rest⟩

def fieldBytes (xs : List (Fq2 q r)) := xs.flatMap encodeFq2

theorem field_at (hq : q ≤ 2^64) (xs : List (Fq2 q r)) (i : ℕ) (hi : i < xs.length) :
    sampleE q r (((fieldBytes xs).drop (16*i)).take 16) = xs[i] := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons x xs ih =>
    change sampleE q r (((encodeFq2 x ++ fieldBytes xs).drop (16*i)).take 16) = _
    cases i with
    | zero =>
      rw [Nat.mul_zero,List.drop_zero,List.take_left' (length_encodeFq2 x)]
      exact sampleE_wordBytes hq x.re x.im
    | succ i =>
      rw [Nat.mul_succ,Nat.add_comm,List.drop_append, length_encodeFq2]
      simpa [List.drop_eq_nil_of_le (show (encodeFq2 x).length ≤ 16+16*i by rw [length_encodeFq2]; omega)] using ih i (by simpa using hi)

theorem field_vector (hq : q ≤ 2^64) {n : ℕ} (x : Fin n → Fq2 q r) :
    sampleEs q r n (fieldBytes (List.ofFn x)) = x := by
  funext i
  exact (field_at hq (List.ofFn x) i.val (by simp)).trans (List.getElem_ofFn _)

open InteractiveGame AdaptiveFoldGame AdaptiveFoldGame.HistoryFoldFork Protocols

local notation "Q" => Params.v1Modulus
set_option maxRecDepth 5000
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths Params.nega64ChallengeSet
local notation "C" => Params.nega64ChallengeSet.C

noncomputable def ringBytes (c : Math.NegaQ Q 64) : List UInt8 :=
  Duplex.bytesOfElems (List.ofFn (wordEquiv (.inl (⟨0,by decide⟩,finFunctionFinEquiv (PathIndex.digits c)))))

theorem length_ring (c : Math.NegaQ Q 64) : (ringBytes c).length = 40 := by
  rw [ringBytes,Circuit.length_bytesOfElems,List.length_ofFn]

theorem ring_at (c : Math.NegaQ Q 64) (mem : c ∈ C) :
    RqC.toRq (sampleChallenge Q 64 (ringBytes c)) = c := by
  obtain ⟨i,h⟩ := Cycle.enumeration.surjective ⟨c,mem⟩
  have eq : (Cycle.challenge i).val = c := congrArg Subtype.val h
  rw [← eq]
  rw [ringBytes,Duplex.bytesOfElems,sampleChallenge_elems (by decide),block_decodes,Equiv.symm_apply_apply]
  simp [Cycle.challenge,PathIndex.digits_readback]

omit [NeZero q] in
theorem fieldLength (xs : List (Fq2 q r)) : (fieldBytes xs).length = 16*xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change (encodeFq2 x ++ fieldBytes xs).length = _
    rw [List.length_append,length_encodeFq2,ih,List.length_cons]
    omega

def fieldsAndRings (front : StackPath (Fq2 Q 2) 6 25 3) (sigma delta alpha final : List UInt8) : Rows :=
  let (a,b,g,rs) := front.1
  [fieldBytes (List.ofFn a),fieldBytes (List.ofFn b),encodeFq2 g] ++
    (List.ofFn rs).map encodeFq2 ++ [fieldBytes (List.ofFn front.2),sigma,delta,alpha,final]

noncomputable def pathRows (y : Path) : Rows :=
  fieldsAndRings y.1.1 (ringBytes y.1.2) (ringBytes y.2.1) (ringBytes y.2.2.1) (ringBytes y.2.2.2)

theorem path_widths (y : Path) : (pathRows y).map List.length =
    [400,96,16] ++ List.replicate 25 16 ++ [48,40,40,40,40] := by
  simp only [pathRows,fieldsAndRings,List.map_append,List.map_cons,List.map_nil,List.map_map,Function.comp_def,
    fieldLength,List.length_ofFn,length_encodeFq2,length_ring,List.map_const']

open AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile AdaptiveFoldGame.HistoryFoldCollision

variable (a : Application) (seed : List UInt8) (f : File a seed)

theorem field_one (x : Fq2 Q 2) : sampleE Q 2 (encodeFq2 x) = x := sampleE_wordBytes (by decide) _ _

theorem read_fields_and_rings (front : StackPath (Fq2 Q 2) 6 25 3) (sigma delta alpha final : List UInt8) :
    let decode := fun bs => RqC.toRq (sampleChallenge Q 64 bs)
    stackTuple (feed (run (a.lane seed).xof (fileStatement a seed f) f.proof)
      (fieldsAndRings front sigma delta alpha final)).1 =
      ((front,decode sigma),decode delta,decode alpha,decode final) := by
  rcases front with ⟨⟨al,be,ga,rs⟩,la⟩
  let bs := (List.ofFn rs).map encodeFq2
  let tail := [fieldBytes (List.ofFn la),sigma,delta,alpha,final]
  have n : bs.length = f.proof.roundBytes.length := by
    simp only [bs,List.length_map,List.length_ofFn,StackProof.roundBytes,List.length_append]
  have vals (tr : Transcript) : ((feed (rounds Q 2 tr f.proof.roundBytes) (bs ++ tail)).1.1) = List.ofFn rs := by
    rw [(rounds_feed tr _ bs n tail).1]
    simp [bs,Function.comp_def,field_one]
  have rest (tr : Transcript) := (rounds_feed (q := Q) (r := 2) tr _ bs n tail).2
  simp only [HistoryChallengeSchedule.run,fieldsAndRings,List.cons_append,List.nil_append,feed_bind,read_feed]
  simp only [show (List.ofFn rs).map encodeFq2 = bs from rfl,show [fieldBytes (List.ofFn la),sigma,delta,alpha,final] = tail from rfl]
  simp only [vals,rest]
  simp only [tail,read_feed,feed_pure,stackTuple,field_vector (by decide : Q ≤ 2^64),field_one]
  have hr : (fun i : Fin 25 => (List.ofFn rs).getD i.val 0) = rs := by
    funext i
    rw [List.getD_eq_getElem _ _ (by simp),List.getElem_ofFn]
  rw [hr]

theorem read_path (y : Path) (inside : y ∈ paths) :
    stackTuple (feed (run (a.lane seed).xof (fileStatement a seed f) f.proof) (pathRows y)).1 = y := by
  rw [PathIndex.path_set] at inside
  simp only [stepTuples,Finset.mem_product] at inside
  simp only [pathRows,read_fields_and_rings,ring_at _ inside.1.2,ring_at _ inside.2.1,
    ring_at _ inside.2.2.1,ring_at _ inside.2.2.2]

theorem widths_equal (y : Path) : (pathRows y).map List.length = (HistoryFileSchedule.reads a seed f).map Prod.snd := by
  rw [path_widths]
  exact (chart_sizes (a.lane seed).xof (fileStatement a seed f) f.proof).symm

theorem row_count (y : Path) : (HistoryFileSchedule.reads a seed f).length = (pathRows y).length := by
  simpa using congrArg List.length (widths_equal a seed f y).symm

noncomputable def row (y : Path) (i : Fin (HistoryFileSchedule.reads a seed f).length) :=
  (pathRows y).get (i.cast (row_count a seed f y))

attribute [local irreducible] pathRows HistoryFileSchedule.reads in
theorem row_width (y : Path) (i : Fin (HistoryFileSchedule.reads a seed f).length) :
    (row a seed f y i).length = ((HistoryFileSchedule.reads a seed f).get i).2 := by
  have eq := congrArg (fun l => l[i.val]?) (widths_equal a seed f y)
  have left : i.val < (pathRows y).length := by rw [← row_count a seed f y]; exact i.isLt
  simpa [row,List.getElem?_eq_getElem left,List.getElem?_eq_getElem i.isLt] using eq

theorem rows_eq (y : Path) : List.ofFn (row a seed f y) = pathRows y := by
  apply List.ext_getElem
  · rw [List.length_ofFn,row_count]
  · intro i hi hj
    rw [List.getElem_ofFn]
    rfl

noncomputable def pathHash (y : Path) :=
  let X := (a.lane seed).xof
  LaneReplyFork.withOracle X (patch X.toFS.oracle (HistoryFileSchedule.reads a seed f) (row a seed f y))

attribute [local irreducible] pathRows chart runLog in
theorem realizes (y : Path) (inside : y ∈ paths) :
    stackTuple (laneChallenges (pathHash a seed f y) (fileStatement a seed f) f.proof) = y := by
  let X := (a.lane seed).xof
  let st := fileStatement a seed f
  let A := HistoryChallengeSchedule.run X st f.proof
  let G := patch X.toFS.oracle (HistoryFileSchedule.reads a seed f) (row a seed f y)
  obtain ⟨eq,logged⟩ := patched_challenges X st f.proof rfl X.toFS.oracle (row a seed f y) (row_width a seed f y)
  change (runLog (answer G) A).map (fun e => e.2) = List.ofFn (row a seed f y) at logged
  have same := feed_output G A (pathRows y) (logged.trans (rows_eq a seed f y))
  change evalWithAnswerFn (answer G) A = laneChallenges (pathHash a seed f y) st f.proof at eq
  calc
    _ = stackTuple (feed A (pathRows y)).1 := congrArg _ (same.trans eq).symm
    _ = y := read_path a seed f y inside

noncomputable def strategyAt (y : Path) (w : HistoryCheckpointGame.W a seed) : Strategy :=
  let X := a.lane seed
  let st := fileStatement a seed f
  let ch := laneChallenges (pathHash a seed f y) st f.proof
  f.proof.toSpec (laneRoundPolys X.idx X.bits f.running ch f.proof) (fun j => RqC.toRq (w j))

def verifierAt (y : Path) (w : HistoryCheckpointGame.W a seed) : Prop :=
  let X := a.lane seed
  let st := fileStatement a seed f
  ∃ out, laneFsVerify (pathHash a seed f y) X.dk.cs 2 X.L X.idx X.bits st (encodeStackProof f.proof) = some out ∧
    (a.relation seed).running (f.folds+1) out.1 w

attribute [local irreducible] pathHash in
theorem verification (y : Path) (inside : y ∈ paths) (w : HistoryCheckpointGame.W a seed) :
    verifierAt a seed f y w ↔ accepts seed ⟨a,f.folds,f.running,f.fresh⟩ (strategyAt a seed f y w) y := by
  let X := a.lane seed
  let st := fileStatement a seed f
  let spec := laneFsVerify_laneStepAccepts (b := 2) (by decide : 64 ≤ 64) X.lay (pathHash a seed f y) X.dk.cs X.L X.idx X.bits
    st (encodeStackProof f.proof) (Math.negaNorm Q 64) (X.key.map RqC.toRq) (v1LaneGamma (f.folds+1)) (fun j => RqC.toRq (w j))
  let P := strategyAt a seed f y w
  let u := stackTuple (laneChallenges (pathHash a seed f y) st f.proof)
  have path : u = y := realizes a seed f y inside
  refine Iff.trans ?_ (Iff.of_eq (congrArg (accepts seed ⟨a,f.folds,f.running,f.fresh⟩ P) path))
  have encoded := decodeStackProof_encodeStackProof (by decide : Q ≤ 2^64) f.proof
  constructor
  · rintro ⟨out,ok,opened⟩
    have rel := (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1)) out.1 w).mp opened
    obtain ⟨cap,π,decoded,checks⟩ := spec.mp ⟨out,ok,rel⟩
    obtain rfl := Option.some.inj (encoded.symm.trans decoded)
    exact ⟨cap,checks⟩
  · rintro ⟨cap,checks⟩
    obtain ⟨out,ok,opened⟩ := spec.mpr ⟨cap,f.proof,encoded,checks⟩
    exact ⟨out,ok,(laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1)) out.1 w).mpr opened⟩

end ProtogaLattice.Exec.IVC.HistoryPathFeed
