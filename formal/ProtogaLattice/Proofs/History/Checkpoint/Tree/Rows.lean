import ProtogaLattice.Proofs.History.Checkpoint.Fold.Tree
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Predecessor

/-! # Witnesses from all branches of a sum-check tree for the original fold statement -/

namespace ProtogaLattice.Exec.IVC.CheckpointTreeRows

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressResume HistoryJointOracle
  HistoryByteSubmission CheckpointSupport CheckpointDistinct CheckpointFoldTree OracleComp OracleSpec
open CheckpointRoundTree (Tree Schedule Coins root)
open CheckpointFinalEntry (Words)
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)

abbrev Row := File a seed × Leaf

def statement (f : File a seed) := (f.folds,f.fresh,(a.lane seed).xof.digest f.running)

theorem depth (H : Oracle) (r : Submission a seed) (ok : evalWithAnswerFn (answer H) (check a seed r) = true) :
    r.1.folds < 64 := by
  obtain ⟨_,verify,_⟩ := (checked_row a seed H r).1 ok
  exact ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ _).mp verify).1

theorem same_final (H G : Oracle) (r s : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (check a seed r) = true) (ok' : evalWithAnswerFn (answer G) (check a seed s) = true)
    (addr : HistoryAdaptiveFork.checkpoint a seed r.1 = HistoryAdaptiveFork.checkpoint a seed s.1) :
    statement a seed r.1 = statement a seed s.1 := by
  obtain ⟨index,fresh,digest⟩ := HistoryCheckpointBytes.same_inputs a seed r.1 addr (depth a seed H r ok) (depth a seed G s ok')
  exact Prod.ext index (Prod.ext fresh digest)

def rootFile (ss : Schedule) (tr : Tree (Three (Submission a seed)) ss) := (first (root ss tr)).1

noncomputable def atLeaf (p : Three (Submission a seed)) : Program (List (Row a seed)) := do
  let ((r,x,s),y,u) := p
  let bytes ← liftM (Spec.query (HistoryAdaptiveFork.checkpoint a seed r.1,40))
  let leaf := CheckpointPredecessor.leafOf a seed
  return [(r.1,leaf (sampleChallenge Params.v1Modulus 64 bytes) r),
    (s.1,leaf (CheckpointFinalEntry.decode x) s),(u.1,leaf (CheckpointFinalEntry.decode y) u)]

noncomputable def collect : (ss : Schedule) → Tree (Three (Submission a seed)) ss → Program (List (Row a seed))
  | [],p => atLeaf a seed p
  | s::ss,(l,y,r) => do
    let addr := CheckpointRound.addr a seed (rootFile a seed ss l) s.1
    let left ← collect ss l
    let right ← simulateQ (CheckpointGammaRun.handler addr y) (collect ss r)
    return left ++ right

def Good (f : File a seed) (z : Row a seed) :=
  statement a seed f = statement a seed z.1 ∧ Bounded a seed z.1 z.2

theorem pair_rows (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n)
    (r s : Submission a seed) (x : Words)
    (hit : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some (r,x,s)) :
    let addr := HistoryAdaptiveFork.checkpoint a seed r.1
    let l := CheckpointPredecessor.leafOf a seed (sampleChallenge Params.v1Modulus 64 (H addr 40)) r
    let v := CheckpointPredecessor.leafOf a seed (CheckpointFinalEntry.decode x) s
    evalWithAnswerFn (answer H) A = some r ∧ r.1.folds < 64 ∧ l.1 ≠ v.1 ∧
      Good a seed r.1 (r.1,l) ∧ Good a seed r.1 (s.1,v) := by
  intro addr l v
  let G := CheckpointFinalFork.replace H addr x
  obtain ⟨hr,hs,ks,diff⟩ := CheckpointFinalFork.row_evidence a seed id A H n xs r s x hit
  have orig : CheckpointLeaf.read a seed H r = l := by
    simp [l,CheckpointPredecessor.leafOf,CheckpointLeaf.read,CheckpointFinalEntry.value,addr]
  have alt : CheckpointLeaf.read a seed G s = v := by
    simp only [v,CheckpointPredecessor.leafOf,CheckpointLeaf.read,CheckpointFinalEntry.value,show HistoryAdaptiveFork.checkpoint a seed s.1 = addr from ks]
    have val : G addr 40 = Duplex.bytesOfElems (List.ofFn x) := by
      simp [G,CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry,CheckpointFinalFork.bytes,Circuit.length_bytesOfElems]
    rw [val,show sampleChallenge Params.v1Modulus 64 (Duplex.bytesOfElems (List.ofFn x)) = CheckpointFinalEntry.decode x from sampleChallenge_elems (by decide) x]
  have original := (CheckpointReportFork.validation a seed id A H r).1 (CheckpointFinalFork.retained a seed id A H n xs r s x hit).1
  change (CheckpointLeaf.read a seed H r).1 ≠ (CheckpointLeaf.read a seed G s).1 at diff
  exact ⟨original.1,depth a seed H r hr,by rwa [orig,alt] at diff,
    ⟨rfl,orig ▸ CheckpointLeaf.bounded a seed H r hr⟩,
    ⟨same_final a seed H G r s hr hs ks.symm,alt ▸ CheckpointLeaf.bounded a seed G s hs⟩⟩

theorem readback (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n)
    (ss : Schedule) (tr : Tree (Three (Submission a seed)) ss)
    (cert : Certified a seed id A H n xs ys ss tr) :
    let r := first (root ss tr)
    let rows := evalWithAnswerFn (answer H) (collect a seed ss tr)
    evalWithAnswerFn (answer H) A = some r ∧ r.1.folds < 64 ∧
      (∀ z ∈ rows, Good a seed r.1 z) ∧ ∃ l v tail, rows = l::v::tail ∧ l.2.1 ≠ v.2.1 := by
  induction ss generalizing H with
  | nil =>
    obtain ⟨⟨r,x,s⟩,y,u⟩ := tr
    obtain ⟨p,q,_⟩ := returned_pairs a seed id A H n xs ys r s u x y cert
    obtain ⟨original,cap,diff,left,right⟩ := pair_rows a seed H A n xs r s x p
    have last := (pair_rows a seed H A n ys r u y q).2.2.2.2
    refine ⟨original,cap,?_,_,_,_,rfl,diff⟩
    intro z mem
    change z ∈ [_,_,_] at mem
    simp only [List.mem_cons,List.not_mem_nil,or_false] at mem
    rcases mem with rfl | rfl | rfl
    · exact left
    · exact right
    · exact last
  | cons s ss ih =>
    obtain ⟨l,y,r⟩ := tr
    obtain ⟨lc,rc,compat⟩ := cert
    let f := rootFile a seed ss l
    let g := rootFile a seed ss r
    let addr := CheckpointRound.addr a seed f s.1
    let G := CheckpointReportFork.replace H addr y
    obtain ⟨origin,cap,vl,l₁,l₂,tail,left,diff⟩ := ih H l lc
    obtain ⟨_,cap',vr,_⟩ := ih G r rc
    have same := (CheckpointRound.compatible a seed g f s.1 compat.1).1
    obtain ⟨index,fresh,digest⟩ := CheckpointGammaFork.same_inputs a seed f g same.symm cap cap'
    have common : statement a seed f = statement a seed g := Prod.ext index (Prod.ext fresh digest)
    have join : evalWithAnswerFn (answer H) (collect a seed (s::ss) (l,y,r)) =
        evalWithAnswerFn (answer H) (collect a seed ss l) ++ evalWithAnswerFn (answer G) (collect a seed ss r) := by
      simp only [collect,evalWithAnswerFn_bind,evalWithAnswerFn_pure,CheckpointGammaRun.simulate]
      rfl
    refine ⟨origin,cap,?_,l₁,l₂,_,join.trans (by rw [left]; rfl),diff⟩
    intro z mem
    rw [join,List.mem_append] at mem
    rcases mem with m | m
    · exact vl z m
    · exact ⟨common.trans (vr z m).1,(vr z m).2⟩

def OnLine (l v z : Leaf) : Prop :=
  let uv := CheckpointPredecessor.candidate l v
  z.2 = uv.1 + z.1 • uv.2

private noncomputable def scan (f : File a seed) (l v : Leaf) : List (Row a seed) → Option (Result a seed)
  | [] => none
  | z::zs => open Classical in
    if f.running ≠ z.1.running then some (.inr (f,z.1))
    else if ¬ OnLine l v z.2 then
      some (.inl (.inr (CheckpointKernelCheck.difference l v z.2)))
    else scan f l v zs

attribute [local irreducible] Params.nega64ChallengeSet OnLine
set_option maxRecDepth 5000
theorem scan_spec (f : File a seed) (l v : Leaf) (bl : Bounded a seed f l)
    (bv : Bounded a seed f v) (distinct : l.1 ≠ v.1) (rows : List (Row a seed))
    (good : ∀ z ∈ rows, Good a seed f z) :
    let uv := CheckpointPredecessor.candidate l v
    match scan a seed f l v rows with
    | some value => ValidFor a seed f (some value)
    | none => ∀ z ∈ rows, f.running = z.1.running ∧ z.2.2 = uv.1 + z.2.1 • uv.2 := by
  classical
  intro uv
  induction rows with
  | nil => simp [scan]
  | cons z zs ih =>
    obtain ⟨same,b⟩ := good z (by simp)
    have tail := ih (fun t ht => good t (List.mem_cons_of_mem _ ht))
    rw [scan]
    by_cases ne : f.running ≠ z.1.running
    · rw [ite_eq_left ne]
      exact ⟨rfl,ne,congrArg (fun h => h.2.2) same⟩
    · rw [ite_eq_right ne]
      have eq := not_ne_iff.mp ne
      by_cases off : ¬ OnLine l v z.2
      · rw [ite_eq_left off]
        have fresh := congrArg (fun h => h.2.1) same
        change f.fresh = z.1.fresh at fresh
        have bz : Bounded a seed f z.2 := ⟨b.1,by rw [eq,fresh]; exact b.2.1,b.2.2⟩
        rcases three_openings Params.nega64ChallengeSet ((a.lane seed).key.map RqC.toRq) 16384 bl.1 bv.1 bz.1
          bl.2.1 bv.2.1 bz.2.1 bl.2.2 bv.2.2 bz.2.2 with zero | sol
        · apply False.elim
          apply off
          unfold OnLine
          exact ((on_line _ _ _ _ _ _ (Params.nega64ChallengeSet.isUnit_sub _ bl.1 _ bv.1 distinct)).mp zero)
        · change Relations.IsMSISSolution _ _ _ (fun i => RqC.toRq (CheckpointKernelCheck.difference l v z.2 i))
          simp only [CheckpointKernelCheck.difference,RqC.toRq_ofRq]
          exact ⟨sol.1,sol.2.1,sol.2.2.trans HistoryFoldCollision.radius⟩
      · rw [ite_eq_right off]
        cases res : scan a seed f l v zs with
        | some value => simpa only [res] using tail
        | none =>
          rw [res] at tail
          have line := Classical.not_not.mp off
          unfold OnLine at line
          exact List.forall_mem_cons.mpr ⟨⟨eq,line⟩,tail⟩

open Classical in
noncomputable def recover (f : File a seed) : List (Row a seed) → Option (Result a seed)
  | l::v::tail =>
    if f.running ≠ l.1.running then some (.inr (f,l.1))
    else if f.running ≠ v.1.running then some (.inr (f,v.1))
    else if CheckpointPredecessor.accepts a seed f l.2 v.2 then
      some (.inl (asOpening (CheckpointPredecessor.candidate l.2 v.2)))
    else scan a seed f l.2 v.2 (l::v::tail)
  | _ => none

def Obstruction (f : File a seed) (rows : List (Row a seed)) : Prop :=
  ∃ l v tail, rows = l::v::tail ∧ l.2.1 ≠ v.2.1 ∧
    let uv := CheckpointPredecessor.candidate l.2 v.2
    ¬ f.Extracted (a.relation seed) (asOpening uv) ∧
      ∀ z ∈ rows, f.running = z.1.running ∧ z.2.2 = uv.1 + z.2.1 • uv.2

theorem obstruction_fails (f : File a seed) (rows : List (Row a seed)) (h : Obstruction a seed f rows) :
    recover a seed f rows = none := by
  classical
  obtain ⟨l,v,tail,rfl,_,invalid,all⟩ := h
  have agree (z : Row a seed) (hz : z ∈ l::v::tail) : f.running = z.1.running ∧ OnLine l.2 v.2 z.2 := by
    unfold OnLine
    exact all z hz
  have first := (agree l (by simp)).1
  have second := (agree v (by simp)).1
  have no := fun ok => invalid ((CheckpointPredecessor.accepts_iff a seed f l.2 v.2).mp ok)
  rw [recover,ite_eq_right (not_not_intro first),ite_eq_right (not_not_intro second),ite_eq_right no]
  have clear (zs : List (Row a seed)) (coherent : ∀ z ∈ zs, f.running = z.1.running ∧ OnLine l.2 v.2 z.2) :
      scan a seed f l.2 v.2 zs = none := by
    induction zs with
    | nil => rfl
    | cons z zs ih =>
      obtain ⟨eq,line⟩ := coherent z (by simp)
      rw [scan,ite_eq_right (not_not_intro eq),ite_eq_right (not_not_intro line)]
      exact ih (fun z hz => coherent z (List.mem_cons_of_mem _ hz))
  exact clear _ agree

theorem outcome (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n)
    (ss : Schedule) (cs : Coins ss) (tr : Tree (Three (Submission a seed)) ss)
    (got : evalWithAnswerFn (answer H) (build a seed id A n xs ys ss cs) = some tr) :
    let r := first (root ss tr)
    let rows := evalWithAnswerFn (answer H) (collect a seed ss tr)
    evalWithAnswerFn (answer H) A = some r ∧
      match recover a seed r.1 rows with
      | some value => ValidFor a seed r.1 (some value)
      | none => Obstruction a seed r.1 rows := by
  classical
  intro r rows
  obtain ⟨orig,_,all,l,v,tail,shape,distinct⟩ := readback a seed H A n xs ys ss tr (certified a seed id A H n xs ys ss cs tr got)
  refine ⟨orig,?_⟩
  change rows = _ at shape
  change ∀ z ∈ rows, Good a seed r.1 z at all
  rw [shape] at all ⊢
  have first := all l (by simp)
  have second := all v (by simp)
  have transfer (z : Row a seed) (g : Good a seed r.1 z) (eq : r.1.running = z.1.running) : Bounded a seed r.1 z.2 := by
    have fresh := congrArg (fun h => h.2.1) g.1
    change r.1.fresh = z.1.fresh at fresh
    exact ⟨g.2.1,by rw [eq,fresh]; exact g.2.2.1,g.2.2.2⟩
  by_cases hl : r.1.running ≠ l.1.running
  · rw [recover,ite_eq_left hl]
    exact ⟨rfl,hl,congrArg (fun h => h.2.2) first.1⟩
  by_cases hv : r.1.running ≠ v.1.running
  · rw [recover,ite_eq_right hl,ite_eq_left hv]
    exact ⟨rfl,hv,congrArg (fun h => h.2.2) second.1⟩
  by_cases accept : CheckpointPredecessor.accepts a seed r.1 l.2 v.2 = true
  · rw [recover,ite_eq_right hl,ite_eq_right hv,ite_eq_left accept]
    exact (CheckpointPredecessor.accepts_iff a seed r.1 l.2 v.2).mp accept
  rw [recover,ite_eq_right hl,ite_eq_right hv,ite_eq_right accept]
  have spec := scan_spec a seed r.1 l.2 v.2 (transfer l first (not_ne_iff.mp hl))
    (transfer v second (not_ne_iff.mp hv)) distinct _ all
  cases res : scan a seed r.1 l.2 v.2 (l::v::tail) with
  | some value => simpa only [res] using spec
  | none =>
    rw [res] at spec
    exact ⟨l,v,tail,rfl,distinct,fun h => accept ((CheckpointPredecessor.accepts_iff a seed r.1 l.2 v.2).mpr h),spec⟩

theorem sparse (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n)
    (ss : Schedule) (cs : Coins ss) (tr : Tree (Three (Submission a seed)) ss)
    (got : evalWithAnswerFn (answer H) (build a seed id A n xs ys ss cs) = some tr)
    (miss : recover a seed (rootFile a seed ss tr) (evalWithAnswerFn (answer H) (collect a seed ss tr)) = none) :
    let f := rootFile a seed ss tr
    let rows := evalWithAnswerFn (answer H) (collect a seed ss tr)
    ∃ l v tail, rows = l::v::tail ∧
      let uv := CheckpointPredecessor.candidate l.2 v.2
      ((a.lane seed).key.map RqC.toRq) *ᵥ uv.1 = (fun i => RqC.toRq (f.running.cm i)) ∧
      ((a.lane seed).key.map RqC.toRq) *ᵥ uv.2 = (fun i => RqC.toRq (f.fresh.1 i)) ∧
      ∀ pr : InteractiveGame.Strategy, lineRate a seed f uv pr ≤ 3/(5^64) + 236/(Params.v1Modulus : ℚ)^2 := by
  intro f rows
  obtain ⟨_,ob⟩ := outcome a seed H A n xs ys ss cs tr got
  change (match recover a seed f rows with | some value => ValidFor a seed f (some value) | none => Obstruction a seed f rows) at ob
  rw [miss] at ob
  obtain ⟨l,v,tail,shape,distinct,invalid,same⟩ := ob
  obtain ⟨_,cap,all,_⟩ := readback a seed H A n xs ys ss tr (certified a seed id A H n xs ys ss cs tr got)
  have bound (z : Row a seed) (mem : z ∈ rows) : Bounded a seed f z.2 := by
    obtain ⟨common,b⟩ := all z mem
    have fresh := congrArg (fun h => h.2.1) common
    change f.fresh = z.1.fresh at fresh
    exact ⟨b.1,by rw [(same z mem).1,fresh]; exact b.2.1,b.2.2⟩
  have bl := bound l (by rw [shape]; simp)
  have bv := bound v (by rw [shape]; simp)
  obtain ⟨left,right⟩ := interpolate_open _ (Params.nega64ChallengeSet.isUnit_sub _ bl.1 _ bv.1 distinct) bl.2.1 bv.2.1
  exact ⟨l,v,tail,shape,left,right,fun pr => (equations_or_sparse a seed f _ cap left right pr).resolve_left invalid⟩

open CheckpointReportFork Finset Fintype
open scoped BigOperators

noncomputable def extract (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n)
    (ss : Schedule) (cs : Coins ss) : Program (Option (File a seed × Result a seed)) := do
  let some tr ← build a seed id A n xs ys ss cs | return none
  let rows ← collect a seed ss tr
  let f := rootFile a seed ss tr
  return (recover a seed f rows).map (f,·)

open Classical in
noncomputable def obstructed (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n)
    (ss : Schedule) (cs : Coins ss) : ℝ :=
  match evalWithAnswerFn (answer H) (build a seed id A n xs ys ss cs) with
  | none => 0
  | some tr => if Obstruction a seed (rootFile a seed ss tr) (evalWithAnswerFn (answer H) (collect a seed ss tr)) then 1 else 0

theorem per_run (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n)
    (ss : Schedule) (cs : Coins ss) :
    let out := evalWithAnswerFn (answer H) (extract a seed A n xs ys ss cs)
    (∀ f value, out = some (f,value) → (∃ r : Submission a seed, evalWithAnswerFn (answer H) A = some r ∧ r.1 = f) ∧
      ValidFor a seed f (some value)) ∧
    seen (evalWithAnswerFn (answer H) (build a seed id A n xs ys ss cs)) =
      seen out + obstructed a seed H A n xs ys ss cs := by
  classical
  intro out
  cases hit : evalWithAnswerFn (answer H) (build a seed id A n xs ys ss cs) with
  | none => simp [out,extract,evalWithAnswerFn_bind,hit,seen,obstructed]
  | some tr =>
    let f := rootFile a seed ss tr
    let rows := evalWithAnswerFn (answer H) (collect a seed ss tr)
    have answer_eq : out = (recover a seed f rows).map (f,·) := by simp [out,extract,evalWithAnswerFn_bind,hit,f,rows]
    obtain ⟨original,valid⟩ := outcome a seed H A n xs ys ss cs tr hit
    change (match recover a seed f rows with | some value => ValidFor a seed f (some value) | none => Obstruction a seed f rows) at valid
    cases res : recover a seed f rows with
    | none =>
      rw [res] at valid
      simp [answer_eq,res,seen,obstructed,hit]
      exact valid
    | some value =>
      rw [res] at valid
      constructor
      · intro g v got
        simp only [answer_eq,res,Option.map_some,Option.some.injEq,Prod.mk.injEq] at got
        obtain ⟨rfl,rfl⟩ := got
        exact ⟨⟨_,original,rfl⟩,valid⟩
      · have clear : ¬ Obstruction a seed f rows := fun h => by
          have impossible := obstruction_fails a seed f rows h
          rw [res] at impossible
          contradiction
        simp [answer_eq,res,seen,obstructed,hit]
        exact clear

theorem success (A : Submitter a seed) (base : Oracle) (n : ℕ) (ss : Schedule) :
    let H := fun t u => fields a seed (finals a seed base u) t
    (𝔼 t, 𝔼 u, seen (evalWithAnswerFn (answer (H t u)) (validate a seed id A))) -
      readLoss a seed id A base n - roundLoss a seed id A base n ss -
      (𝔼 t, 𝔼 u, 𝔼 xs, 𝔼 ys, 𝔼 cs, obstructed a seed (H t u) A n xs ys ss cs) ≤
      𝔼 t, 𝔼 u, 𝔼 xs, 𝔼 ys, 𝔼 cs, seen (evalWithAnswerFn (answer (H t u)) (extract a seed A n xs ys ss cs)) := by
  intro H
  have point := expect_le_expect (s := univ) fun t _ => expect_le_expect (s := univ) fun u _ =>
    expect_le_expect (s := univ) fun xs _ => expect_le_expect (s := univ) fun ys _ =>
      expect_le_expect (s := univ) fun cs _ => le_of_eq (per_run a seed (H t u) A n xs ys ss cs).2
  simp only [expect_add_distrib] at point
  exact sub_le_iff_le_add.mpr ((CheckpointFoldTree.success a seed id A base n ss).trans point)

end ProtogaLattice.Exec.IVC.CheckpointTreeRows
