import ProtogaLattice.Proofs.History.Checkpoint.Fold.Residual

/-! # Adaptive affine-root bounds at the two fold challenges -/

namespace ProtogaLattice.Exec.IVC.CheckpointRingFork
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport HistoryAddressPrefixes HistoryFoldCollision CheckpointRoundCausal OracleComp
open CheckpointFinalEntry (Words)
variable (a : Application) (seed : List UInt8)

inductive Point | sigma | alpha deriving DecidableEq
def Point.slot : Point → Fin 33 | .sigma => 29 | .alpha => 31
noncomputable def addr (p : Point) (f : File a seed) :=
  let s := CheckpointValueAddress.addr a seed f ++ [absorb "sum/claims" f.proof.claimBytes,squeeze "fold/sigma" kindC 1]
  match p with
  | .sigma => s
  | .alpha => s ++ [squeeze "fold/delta" kindC 1,absorb "fold/F" (RqC.encodeVec f.proof.F),squeeze "fold/alpha" kindC 1]

theorem scheduled (p : Point) (f : File a seed) :
    (HistoryRawRoute.addresses a seed f)[p.slot.val]? = some (addr a seed p f) := by
  change ((HistoryChallengeSchedule.chart _ _ _).map Prod.fst)[p.slot.val]? = _
  rw [chart_prefixes]
  let ms := f.proof.roundBytes.map roundOps
  have len : ms.length = 25 := by simp [ms,StackProof.roundBytes]
  let front := [[squeeze "sum/alpha" kindE 25],[squeeze "sum/beta" kindE 6],[squeeze "sum/gamma" kindE 1]] ++ ms
  let endOps := [[absorb "sum/values" f.proof.valueBytes,squeeze "sum/lambda" kindE 3],
     [absorb "sum/claims" f.proof.claimBytes,squeeze "fold/sigma" kindC 1],[squeeze "fold/delta" kindC 1],
     [absorb "fold/F" (RqC.encodeVec f.proof.F),squeeze "fold/alpha" kindC 1],[squeeze "fold/c" kindC 1]]
  have cut : blocks (ℓ₂ := 3) f.proof = front ++ endOps := rfl
  have size : front.length = 28 := by simp [front,len]
  rw [cut,prefixes_append,List.getElem?_append_right (by rw [CheckpointUniform.count,size]; cases p <;> decide),CheckpointUniform.count,size]
  cases p <;>
    simp [front,ms,endOps,Point.slot,addr,CheckpointValueAddress.addr,CheckpointValueAddress.appendValues,CheckpointRound.addr,
      CheckpointRound.extend,HistoryReplayGammaLimit.address,LaneGammaFork.before,LaneGammaFork.request,Transcript.squeeze,prefixes,
      StackProof.valueBytes,HistoryAddressPrefixes.squeeze,List.append_assoc,StackProof.roundBytes]

theorem challenge (H : Oracle) (p : Point) (f : File a seed) :
    (match p with | .sigma => (ch a seed H f).σ | .alpha => (ch a seed H f).αF) =
      sampleChallenge Params.v1Modulus 64 (H (addr a seed p f) 40) := by
  cases p <;> simp only [ch,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,
    rounds_end,Transcript.absorb,addr,CheckpointValueAddress.addr,CheckpointValueAddress.appendValues,CheckpointRound.addr,CheckpointRound.extend,
    HistoryReplayGammaLimit.address,LaneGammaFork.before,LaneGammaFork.request,StackProof.valueBytes,HistoryAddressPrefixes.squeeze,
    HistoryAddressPrefixes.absorb,List.append_assoc] <;> rfl

open Finset Fintype CheckpointTableRetry CheckpointEntryRetry
open scoped BigOperators
def Point.label : Point → String | .sigma => "fold/sigma" | .alpha => "fold/alpha"
def Point.request (p : Point) := squeeze p.label kindC 1

theorem last (p : Point) (f : File a seed) : (addr a seed p f).getLast? = some p.request := by
  cases p <;> simp [addr,Point.request,Point.label]

noncomputable def keys (p : Point) := ((CheckpointFinalEntry.keys a seed).image fun tr =>
  ((CheckpointObserved.addrs tr)[p.slot.val]?).getD []).filter fun tr => tr.getLast? = some p.request

theorem disjoint : Disjoint (keys a seed .sigma) (keys a seed .alpha) := by
  apply Finset.disjoint_left.mpr
  intro tr s t
  have eq := (Finset.mem_filter.mp s).2.symm.trans (Finset.mem_filter.mp t).2
  exact (by decide +kernel : Point.sigma.request.label ≠ Point.alpha.request.label) (congrArg Op.label (Option.some.inj eq))

theorem covers (p : Point) (H : Oracle) (A : Submitter a seed) (r : Submission a seed)
    (ok : evalWithAnswerFn (answer H) (checked a seed A) = some r) : addr a seed p r.1 ∈ keys a seed p := by
  apply Finset.mem_filter.mpr
  refine ⟨?_,last a seed p r.1⟩
  apply Finset.mem_image.mpr
  exact ⟨_,CheckpointFinalEntry.covers a seed H A r ok,by rw [CheckpointObserved.addrs_eq a seed r.1 _ rfl,scheduled]; rfl⟩

theorem request (p : Point) (f : File a seed) :
    (HistoryFileSchedule.reads a seed f)[p.slot.val]? = some (addr a seed p f,40) := by
  have fst := scheduled a seed p f
  have widths := HistoryChallengeSchedule.chart_sizes (a.lane seed).xof (fileStatement a seed f) f.proof
  have snd := congrArg (fun xs : List ℕ => xs[p.slot.val]?) widths
  have size : ([400,96,16] ++ List.replicate 25 16 ++ [48,40,40,40,40] : List ℕ)[p.slot.val]? = some 40 := by cases p <;> decide
  change ((HistoryFileSchedule.reads a seed f).map Prod.snd)[p.slot.val]? = _ at snd
  have snd := snd.trans size
  change ((HistoryFileSchedule.reads a seed f).map Prod.fst)[p.slot.val]? = _ at fst
  rw [List.getElem?_map] at snd fst
  generalize (HistoryFileSchedule.reads a seed f)[p.slot.val]? = result at fst snd ⊢
  cases result with
  | none => simp only [Option.map_none,reduceCtorEq] at fst
  | some q => exact congrArg some (Prod.ext (Option.some.inj fst) (Option.some.inj snd))

noncomputable def stage (p : Point) : CheckpointForkStage.Stage a seed Words (RqC Params.v1Modulus 64) :=
  ⟨{ slot := p.slot,width := 40,address := addr a seed p,keys := keys a seed p,encode := CheckpointFinalFork.bytes,
     parse := sampleChallenge Params.v1Modulus 64,decode := CheckpointFinalEntry.decode },
    request a seed p,covers a seed p,(CheckpointFinalFork.stage a seed).property.2.2⟩

abbrev Key (p : Point) := ↥(keys a seed p)
abbrev Table (p : Point) := Key a seed p → Words
def entry (p : Point) (_ : Key a seed p) (x : Words) (n : ℕ) := (CheckpointFinalFork.bytes x).take n
noncomputable def field (p : Point) (base : Oracle) (t : Table a seed p) := oracle _ base (entry a seed p) t
def mask (p : Point) (H : Oracle) (k : Key a seed p) := replaceEntry k.val H (entry a seed p k) 0

abbrev R := Math.NegaQ Params.v1Modulus 64
abbrev Reference (p : Point) := Oracle → Key a seed p → R × R
def Root (z : R × R) (x : R) := (z.1 ≠ 0 ∨ z.2 ≠ 0) ∧ z.1+x*z.2 = 0
variable (p : Point) (A : Submitter a seed) (base : Oracle) (ref : Reference a seed p)
def Returned (t : Table a seed p) : Prop :=
  let H := field a seed p base t
  ∃ r : Submission a seed, evalWithAnswerFn (answer H) (checked a seed A) = some r ∧
    ∃ k : Key a seed p, addr a seed p r.1 = k.val ∧ Root (ref (mask a seed p H k) k)
      (match p with | .sigma => (ch a seed H r.1).σ.toRq | .alpha => (ch a seed H r.1).αF.toRq)

open Classical in
theorem adaptive :
    (𝔼 t : Table a seed p, if Returned a seed p A base ref t then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed p, ((atDepth (stageDepth a seed p.slot) (reads (field a seed p base t) A)).length : ℝ)) + 1) *
        ((1+1/2^171)/5^64) := by
  let H := field a seed p base
  let score (G Z : Oracle) (k : Key a seed p) (x : Words) : ℝ :=
    if picked a seed A p.slot G k.val ∧ Root (ref Z k) (CheckpointFinalEntry.decode x).toRq then 1 else 0
  let stat (t : Table a seed p) (k : Key a seed p) (x : Words) := score (replaceEntry k.val (H t) (entry a seed p k) x) (mask a seed p (H t) k) k x
  have blind k x t u (eq : ∀ i, i ≠ k → t i = u i) : stat t k x = stat u k x := by
    have outside := CheckpointTableRetry.outside _ base (entry a seed p) t u k eq
    exact congrArg₂ (fun G Z => score G Z k x) (outside x) (outside 0)
  have zero t k x (no : selected a seed A p.slot k.val (H t) (entry a seed p k) x = false) : stat t k x = 0 := by
    change picked a seed A p.slot (replaceEntry k.val (H t) (entry a seed p k) x) k.val = false at no
    simp [stat,score,no]
  have each t k : (𝔼 x, stat t k x) ≤ (1+1/2^171)/5^64 := by
    let z := ref (mask a seed p (H t) k) k
    by_cases ne : z.1 ≠ 0 ∨ z.2 ≠ 0
    · apply le_trans _ (CheckpointFoldResidual.affine_atom z.1 z.2 ne)
      apply expect_le_expect
      intro x _
      change (if _ ∧ Root z _ then (1:ℝ) else 0) ≤ _
      split
      · rename_i yes
        rw [ite_eq_left yes.2.2]
      · split <;> norm_num
    · have empty (x : Words) : stat t k x = 0 := by
        change (if _ ∧ Root z _ then (1:ℝ) else 0) = 0
        simp [Root,ne]
      simp only [empty,Fintype.expect_const]; positivity
  apply le_trans _ (charge _ base (entry a seed p) a seed A p.slot stat (by positivity) blind zero each)
  apply expect_le_expect
  intro t _
  have pos k : 0 ≤ stat t k (t k) := by unfold stat score; split <;> norm_num
  split
  · rename_i returned
    obtain ⟨r,ok,k,addrEq,root⟩ := returned
    have pick : picked a seed A p.slot (H t) k.val = true := by simp [picked,H,ok,scheduled,addrEq]
    have val := challenge a seed (H t) p r.1
    rw [addrEq] at val
    change _ = sampleChallenge _ _ (oracle _ base (entry a seed p) t k.val 40) at val
    simp only [CheckpointTableRetry.oracle,dite_eq_left k.property] at val
    have decoded := val.trans ((stage a seed p).property.2.2 (t k))
    have root' : Root (ref (mask a seed p (H t) k) k) (CheckpointFinalEntry.decode (t k)).toRq := by
      change Root _ (RqC.toRq ((stage a seed p).val.decode (t k)))
      rw [← decoded]
      cases p <;> exact root
    have one : stat t k (t k) = 1 := by
      change score (replaceEntry k.val (H t) (entry a seed p k) (t k)) _ _ _ = 1
      rw [show replaceEntry k.val (H t) (entry a seed p k) (t k) = H t from stored _ base (entry a seed p) t k]
      exact ite_eq_left ⟨pick,root'⟩
    exact one.symm.le.trans (Finset.single_le_sum (fun i _ => pos i) (mem_univ k))
  · exact Finset.sum_nonneg fun i _ => pos i

end ProtogaLattice.Exec.IVC.CheckpointRingFork
