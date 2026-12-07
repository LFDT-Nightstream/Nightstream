import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.TranscriptReplay
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.Mean
import ProtogaLattice.Proofs.Security.Oracle.SequentialProbe

/-!
# Sequential transcript reads in the v1 extractor
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.ShortScan

open Math Relations Protocols Protocols.IVC AdaptiveFoldGame RoK RoK.SequentialProbe ShortExtraction
open Finset Fintype
open scoped BigOperators Matrix

set_option maxRecDepth 3000
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths Params.nega64ChallengeSet

local notation "Q" => Params.v1Modulus
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C

noncomputable def pair {S : Type*} [CommRing S] {m : ℕ} (c d : S) (a b : Fin m → S) : Fin (1+1) → Fin m → S :=
  let slope := Ring.inverse (c-d) • (a-b)
  Fin.cons (a-c • slope) (fun _ : Fin 1 => slope)

theorem pair_formula {S : Type*} [CommRing S] {m : ℕ} (w : (Fin 1 → S) → Fin m → S) (c d : S) :
    rewindExtract w (fun _ => c) (fun _ => d) = pair c d (w fun _ => c) (w fun _ => d) := by
  classical
  have point (i : Fin 1) : Function.update (fun _ : Fin 1 => c) i d = fun _ => d := by
    funext j; rw [Subsingleton.elim j i,Function.update_self]
  have slopes : rewindOpening w (fun _ => c) (fun _ => d) =
      fun _ => Ring.inverse (c-d) • (w (fun _ => c)-w (fun _ => d)) := by
    funext i; rw [rewindOpening,point i]
  simp only [rewindExtract,slopes,Fin.sum_univ_one,pair]

def atColumn (p : Prefix) (c : R) : Path := (p.1,p.2.1,p.2.2,c)

theorem pair_eq (seed : List UInt8) (s : Statement seed) (pr : Strategy) (t : RewindTape) :
    openingPair seed s pr t = pair t.2.1 (secondChallenge seed s pr t)
      (transcript pr (atColumn t.1 t.2.1)).opening.w (transcript pr (atColumn t.1 (secondChallenge seed s pr t))).opening.w :=
  pair_formula (fun v : Fin 1 → R => ((pr.fold fun _ => t.1.1).out t.1.2.1 t.1.2.2 v).w) t.2.1 (secondChallenge seed s pr t)

def valid (seed : List UInt8) (s : Statement seed) (o : Fin (1+1) → Fin (2^19) → R) : Prop :=
  let X := s.1.lane seed
  LaneBindValid (negaCoeffRep Q 64) Fq2.basis (negaRingTwist Q 64) (binEquiv 19)
    (X.lay.span.toLayout Q) (negaNorm Q 64) (X.key.map RqC.toRq)
    X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2) 2 (v1LaneGamma (s.2.folds+1))
    Params.nega64ChallengeSet.T (toLaneAcc X.idx X.bits s.2.running) (fun i => RqC.toRq (s.2.fresh.1 i)) o

noncomputable def encodePair (o : Fin (1+1) → Fin (2^19) → R) : List Bool :=
  openingEncoding.encode (.inl (fun j => RqC.ofRq (o 0 j),fun j => RqC.ofRq (o 1 j)))

abbrev Read := Path → Transcript
abbrev Column := Fin (Finset.card C)
abbrev Saved := R × Transcript

open Classical in
noncomputable def column (read : Read) (seed : List UInt8) (s : Statement seed) (t : RewindTape) (i : Column) : Probe Saved :=
  let d := t.2.2 i
  if d=t.2.1 then .skip else
    let y := atColumn t.1 d
    let z := read y
    if Replay.checks seed s y z then .hit (d,z) else .miss

open Classical in
noncomputable def attempt (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (c d : R) (a z : Transcript) (i : Index) : Probe (Fin (2^19) → R) :=
  let y := (retry b i).val
  let v := Candidate.fromThree c d y.2.2.2 a.opening.w z.opening.w (read y).opening.w
  if concreteBreak seed s v then .hit v else .miss

structure Report where
  bytes : List Bool
  columnCalls : ℕ
  retryCalls : ℕ

open Classical in
noncomputable def finish (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (c d : R) (a z : Transcript) : List Bool × ℕ :=
  let o := pair c d a.opening.w z.opening.w
  if valid seed s o then (encodePair o,0) else
    let res := scan _ (attempt read seed s b c d a z)
    (res.answer.elim [] (fun v => openingEncoding.encode (breakEvidence v)),res.calls)

def combine (r : Result Saved) (next : Saved → List Bool × ℕ) : Report :=
  match r.answer with
  | none => ⟨[],1+r.calls,0⟩
  | some saved =>
    let done := next saved
    ⟨done.1,1+r.calls,done.2⟩

theorem combine_some (r : Result Saved) (next : Saved → List Bool × ℕ) (v : Saved) (h : r.answer = some v)
    (bytes : List Bool) (columns tries : ℕ) (done : next v = (bytes,tries)) (calls : 1 + r.calls = columns) :
    combine r next = ⟨bytes,columns,tries⟩ := by simp only [combine,h,done,calls]

theorem combine_none (r : Result Saved) (next : Saved → List Bool × ℕ) (h : r.answer = none) (c : ℕ) (cost : 1+r.calls=c) :
    combine r next = ⟨[],c,0⟩ := by rw [combine,h,cost]

noncomputable def afterOriginal (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins)
    (p : Prefix) (x : Column) (a : Transcript) : Report :=
  let t := Cycle.rewind p x
  combine (scan _ (column read seed s t)) (fun v => finish read seed s b t.2.1 v.1 a v.2)

theorem afterOriginal_some (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins) (p : Prefix) (x : Column)
    (a : Transcript) (v : Saved) (bytes : List Bool) (cols tries : ℕ)
    (chosen : (scan _ (column read seed s (Cycle.rewind p x))).answer = some v)
    (computed : finish read seed s b (Cycle.rewind p x).2.1 v.1 a v.2 = (bytes,tries))
    (cost : 1 + (scan _ (column read seed s (Cycle.rewind p x))).calls = cols) :
    afterOriginal read seed s b p x a = ⟨bytes,cols,tries⟩ := by
  unfold afterOriginal
  exact combine_some _ _ v chosen bytes cols tries computed cost

theorem afterOriginal_none (read : Read) (seed : List UInt8) (s : Statement seed) (b : Coins) (p : Prefix) (x : Column)
    (a : Transcript) (cols : ℕ)
    (absent : (scan _ (column read seed s (Cycle.rewind p x))).answer = none)
    (cost : 1 + (scan _ (column read seed s (Cycle.rewind p x))).calls = cols) :
    afterOriginal read seed s b p x a = ⟨[],cols,0⟩ := by
  unfold afterOriginal
  exact combine_none _ _ absent cols cost

open Classical in
noncomputable def run (read : Read) (seed : List UInt8) (s : Statement seed) (y : Path) (b : Coins) : Report :=
  let a := read y
  if Replay.checks seed s y a then
    if good : y.2.2.2 ∈ C then
      afterOriginal read seed s b (rowOf y) (PathIndex.rankRing ⟨y.2.2.2,good⟩) a
    else ⟨[],1,0⟩
  else ⟨[],1,0⟩


variable (seed : List UInt8) (s : Statement seed) (pr : Strategy)

def alternative (t : RewindTape) (i : Column) :=
  t.2.2 i ≠ t.2.1 ∧ acceptLast seed s pr t.1 (t.2.2 i)

def readAt (t : RewindTape) (i : Column) : Saved := (t.2.2 i,transcript pr (atColumn t.1 (t.2.2 i)))

open Classical in
theorem column_eq (t : RewindTape) (i : Column) (cap : s.2.folds<64) :
    column (transcript pr) seed s t i =
      if t.2.2 i=t.2.1 then .skip else if alternative seed s pr t i then .hit (readAt pr t i) else .miss := by
  let y := atColumn t.1 (t.2.2 i)
  have check : Replay.checks seed s y (transcript pr y) ↔ acceptLast seed s pr t.1 (t.2.2 i) :=
    (Replay.check_eq ..).trans ⟨And.right,And.intro cap⟩
  unfold column
  by_cases same : t.2.2 i=t.2.1
  · rw [ite_eq_left same,ite_eq_left same]
  · rw [ite_eq_right same,ite_eq_right same]
    change (if Replay.checks seed s y (transcript pr y) then _ else _) = _
    by_cases hit : acceptLast seed s pr t.1 (t.2.2 i)
    · rw [ite_eq_left (check.mpr hit),ite_eq_left (show alternative seed s pr t i from ⟨same,hit⟩)]; rfl
    · rw [ite_eq_right (fun a => hit (check.mp a)),ite_eq_right (show ¬alternative seed s pr t i from fun h => hit h.2)]

open Classical in
theorem column_search (t : RewindTape) (cap : s.2.folds<64) :
    (scan _ (column (transcript pr) seed s t)).answer =
      if found : ∃ i, alternative seed s pr t i then some (readAt pr t (Fin.find _ found)) else none := by
  apply find_answer
  · intro i hit
    rw [column_eq seed s pr t i cap,ite_eq_right hit.1,ite_eq_left hit]; rfl
  · intro i miss
    rw [column_eq seed s pr t i cap]
    by_cases same : t.2.2 i=t.2.1
    · rw [ite_eq_left same]; rfl
    · rw [ite_eq_right same,ite_eq_right miss]; rfl

theorem column_cost (p : Prefix) (x : Column) (ok : accepts seed s pr (join p x)) :
    1 + (scan _ (column (transcript pr) seed s (Cycle.rewind p x))).calls = Cycle.queries seed s pr p x := by
  classical
  let t := Cycle.rewind p x
  have orig : acceptLast seed s pr t.1 t.2.1 := ok.2
  change 1 + (scan _ (column (transcript pr) seed s t)).calls = gameCost (acceptLast seed s pr) t
  rw [gameCost,ite_eq_left orig,SequentialProbe.calls,SequentialProbe.count,card_filter]
  apply congrArg (1+·); apply Finset.sum_congr rfl; intro i _
  have stopped (j : Column) : (column (transcript pr) seed s t j).answer = none ↔
      t.2.2 j=t.2.1 ∨ ¬acceptLast seed s pr t.1 (t.2.2 j) := by
    rw [column_eq seed s pr t j ok.1]
    by_cases eq : t.2.2 j=t.2.1 <;> by_cases h : acceptLast seed s pr t.1 (t.2.2 j) <;>
      simp [alternative,eq,h,Probe.answer]
  have pay : (column (transcript pr) seed s t i).charge = (if t.2.2 i = t.2.1 then 0 else 1) := by
    rw [column_eq seed s pr t i ok.1]
    split
    · rfl
    · split <;> rfl
  simp_rw [stopped]
  rw [pay]
  by_cases same : t.2.2 i=t.2.1 <;> simp [same]

theorem scan_encoded {α : Type*} {n : ℕ} (f : Fin n → Probe α) (hit : Fin n → Prop) [DecidablePred hit]
    [Decidable (∃ i, hit i)] (v : Fin n → α) (enc : α → List Bool)
    (eqn : ∀ i, f i = if hit i then .hit (v i) else .miss) :
    ((scan n f).answer.elim [] enc,(scan n f).calls) =
      ((if h : ∃ i, hit i then enc (v (Fin.find hit h)) else []),firstHitCost hit) := by
  have ans := find_answer f hit v (fun i h => by rw [eqn,ite_eq_left h]; rfl) (fun i h => by rw [eqn,ite_eq_right h]; rfl)
  have cost := calls_all f hit (fun i => by rw [eqn]; by_cases h : hit i <;> simp [h,Probe.answer])
    (fun i => by rw [eqn]; split <;> rfl)
  rw [ans,cost,firstHitCost_eq]
  by_cases h : ∃ i, hit i
  · rw [dite_eq_left h,dite_eq_left h]; rfl
  · rw [dite_eq_right h,dite_eq_right h]; rfl

open Classical in
theorem attempt_eq (p : Prefix) (x : Column) (win : Cycle.wins seed s pr p x) (b : Coins) (i : Index) :
    let t := Cycle.rewind p x
    let c := t.2.1
    let d := secondChallenge seed s pr t
    attempt (transcript pr) seed s b c d (transcript pr (atColumn p c)) (transcript pr (atColumn p d)) i =
      if concreteBreak seed s (candidate seed s pr t b i) then .hit (candidate seed s pr t b i) else .miss := by
  dsimp only [attempt]
  exact congrArg (fun v => if concreteBreak seed s v then Probe.hit v else .miss)
    (Candidate.from_transcripts seed s pr p x win (retry b i).val).symm

theorem finish_eq (p : Prefix) (x : Column) (win : Cycle.wins seed s pr p x) (b : Coins) :
    let t := Cycle.rewind p x
    let c := t.2.1
    let d := secondChallenge seed s pr t
    let result := finish (transcript pr) seed s b c d (transcript pr (atColumn p c)) (transcript pr (atColumn p d))
    result = (output seed s pr t b,retryCost seed s pr t b) := by
  classical
  let t := Cycle.rewind p x
  let c := t.2.1
  let d := secondChallenge seed s pr t
  let a := transcript pr (atColumn p c)
  let z := transcript pr (atColumn p d)
  let o := pair c d a.opening.w z.opening.w
  have same : openingPair seed s pr t = o := pair_eq seed s pr t
  have pairValid : valid seed s o ↔ validPair seed s pr t := by
    change valid seed s o ↔ valid seed s (openingPair seed s pr t)
    rw [same]
  have encode : encodePair o = openingEncoding.encode (pairEvidence seed s pr t) := by rw [← same]; rfl
  change finish (transcript pr) seed s b c d a z = (output seed s pr t b,retryCost seed s pr t b)
  by_cases good : validPair seed s pr t
  · rw [finish,ite_eq_left (pairValid.mpr good),output,ite_eq_left good,retryCost,ite_eq_left good,← encode]
  · let f := attempt (transcript pr) seed s b c d a z
    let hit (i : Index) := concreteBreak seed s (candidate seed s pr t b i)
    let v (i : Index) := candidate seed s pr t b i
    have equ := scan_encoded f hit v (fun v => openingEncoding.encode (breakEvidence v)) (attempt_eq seed s pr p x win b)
    rw [finish,ite_eq_right (fun g => good (pairValid.mp g)),output,ite_eq_right good,retryCost,ite_eq_right good]
    exact equ


theorem find_irrel {n : ℕ} (pred : Fin n → Prop) (a b : DecidablePred pred) (found : ∃ i, pred i) :
    @Fin.find n pred a found = @Fin.find n pred b found := by
  cases Subsingleton.elim a b; rfl

theorem searched_second (t : RewindTape) (cap : s.2.folds<64) (has : ∃ i, alternative seed s pr t i) :
    (scan _ (column (transcript pr) seed s t)).answer = some
      (secondChallenge seed s pr t,transcript pr (atColumn t.1 (secondChallenge seed s pr t))) := by
  classical
  rw [column_search seed s pr t cap,dite_eq_left has]
  have key : secondChallenge seed s pr t = t.2.2 (Fin.find (alternative seed s pr t) has) := by
    unfold alternative at has ⊢
    unfold secondChallenge gameSecond
    rw [dite_eq_left has]
    exact congrArg _ (find_irrel _ _ _ has)
  rw [key]; rfl

theorem on_win_queries (p : Prefix) (x : Column) (b : Coins) (ok : accepts seed s pr (join p x)) (win : Cycle.wins seed s pr p x) :
    retryProbes seed s pr (join p x) b = retryCost seed s pr (Cycle.rewind p x) b := by
  classical
  rw [retryProbes,select_join seed s pr p x ok,ite_eq_left win]; rfl

theorem finish_join (p : Prefix) (x : Column) (win : Cycle.wins seed s pr p x) (b : Coins) :
    let t := Cycle.rewind p x
    let d := secondChallenge seed s pr t
    finish (transcript pr) seed s b t.2.1 d (transcript pr (join p x)) (transcript pr (atColumn p d)) =
      (output seed s pr t b,retryCost seed s pr t b) := by
  let t := Cycle.rewind p x
  let d := secondChallenge seed s pr t
  let f (y : Path) := finish (transcript pr) seed s b t.2.1 d (transcript pr y) (transcript pr (atColumn p d))
  have eqv : join p x = atColumn p t.2.1 := rfl
  exact (congrArg f eqv).trans (finish_eq seed s pr p x win b)

theorem after_win (p : Prefix) (x : Column) (b : Coins) (ok : accepts seed s pr (join p x)) (win : Cycle.wins seed s pr p x) :
    afterOriginal (transcript pr) seed s b p x (transcript pr (join p x)) =
      ⟨output seed s pr (Cycle.rewind p x) b,Cycle.queries seed s pr p x,retryCost seed s pr (Cycle.rewind p x) b⟩ := by
  let t := Cycle.rewind p x
  let d := secondChallenge seed s pr t
  let v : Saved := (d,transcript pr (atColumn p d))
  exact afterOriginal_some (transcript pr) seed s b p x (transcript pr (join p x)) v
    (output seed s pr t b) (Cycle.queries seed s pr p x) (retryCost seed s pr t b)
    (searched_second seed s pr t ok.1 win.2) (finish_join seed s pr p x win b) (column_cost seed s pr p x ok)

theorem after_miss (p : Prefix) (x : Column) (b : Coins) (ok : accepts seed s pr (join p x)) (lost : ¬ Cycle.wins seed s pr p x) :
    afterOriginal (transcript pr) seed s b p x (transcript pr (join p x)) = ⟨[],Cycle.queries seed s pr p x,0⟩ := by
  let t := Cycle.rewind p x
  have empty : ¬∃ i, alternative seed s pr t i := fun has => lost ⟨ok.2,has⟩
  have col := column_search seed s pr t ok.1
  rw [dite_eq_right empty] at col
  exact afterOriginal_none (transcript pr) seed s b p x (transcript pr (join p x)) _ col (column_cost seed s pr p x ok)

theorem after_join (p : Prefix) (x : Column) (b : Coins) (ok : accepts seed s pr (join p x)) :
    afterOriginal (transcript pr) seed s b p x (transcript pr (join p x)) =
      ⟨onPath seed s pr (join p x) b,Cycle.queries seed s pr p x,retryProbes seed s pr (join p x) b⟩ := by
  by_cases win : Cycle.wins seed s pr p x
  · rw [on_win_queries seed s pr p x b ok win,ShortExtraction.on_join seed s pr p x ok win b]
    exact after_win seed s pr p x b ok win
  · have noTape := failed_rewind seed s pr p x win
    rw [no_retry seed s pr _ noTape,zero_probes seed s pr _ noTape]
    exact after_miss seed s pr p x b ok win

open Classical in
noncomputable def columnProbes (y : Path) : ℕ :=
  if accepts seed s pr y then
    if good : y.2.2.2 ∈ C then Cycle.queries seed s pr (rowOf y) (PathIndex.rankRing ⟨y.2.2.2,good⟩)
    else 1
  else 1

/-- The single scan returns the semantic extractor's bytes and the exact number of transcript
reads through the first distinct accepting column and the first successful retry candidate. -/
theorem agrees (y : Path) (b : Coins) :
    run (transcript pr) seed s y b = ⟨onPath seed s pr y b,columnProbes seed s pr y,retryProbes seed s pr y b⟩ := by
  classical
  by_cases ok : accepts seed s pr y
  · have check := (Replay.check_eq seed s pr y).mpr ok
    by_cases mem : y.2.2.2 ∈ C
    · let p := rowOf y
      let x := PathIndex.rankRing ⟨y.2.2.2,mem⟩
      have atStart : join p x = y := by
        have last := congrArg Subtype.val (PathIndex.ringIndex.apply_symm_apply (⟨y.2.2.2,mem⟩ : ↥C))
        change (y.1,y.2.1,y.2.2.1,(Cycle.enumeration x).val) = y
        rw [show (Cycle.enumeration x).val = y.2.2.2 from last]
      have same := after_join seed s pr p x b (atStart ▸ ok)
      rw [atStart] at same
      rw [run,ite_eq_left check,dite_eq_left mem,columnProbes,ite_eq_left ok,dite_eq_left mem]
      exact same
    · have noTape : selectRewind seed s pr y = none := by rw [selectRewind,ite_eq_left ok,dite_eq_right mem]
      rw [run,ite_eq_left check,dite_eq_right mem,no_retry seed s pr y noTape,zero_probes seed s pr y noTape,
        columnProbes,ite_eq_left ok,dite_eq_right mem]
  · have noTape := rejected seed s pr y ok
    rw [run,ite_eq_right (fun h => ok ((Replay.check_eq seed s pr y).mp h)),no_retry seed s pr y noTape,
      columnProbes,ite_eq_right ok,zero_probes seed s pr y noTape]

/-- For every fixed setup and strategy, this scan's retry count has the proved original-game
mean bound. Each retry reuses the same two opening transcripts. -/
theorem mean_retry_calls :
    (𝔼 y : ↥paths, 𝔼 b : Coins, ((run (transcript pr) seed s y.val b).retryCalls : ℝ)) ≤ 29770 := by
  calc
    _ = 𝔼 y : ↥paths, 𝔼 b : Coins, (retryProbes seed s pr y.val b : ℝ) :=
      expect_congr rfl fun y _ => expect_congr rfl fun b _ => congrArg (fun r : Report => (r.retryCalls : ℝ)) (agrees seed s pr y.val b)
    _ ≤ _ := original_retry_probes seed s pr

theorem column_row (p : Prefix) : (𝔼 x : Column, (columnProbes seed s pr (join p x) : ℝ)) ≤ 2 := by
  classical
  have point (x : Column) : columnProbes seed s pr (join p x) ≤ Cycle.queries seed s pr p x := by
    unfold columnProbes
    split
    · rw [dite_eq_left (show (join p x).2.2.2 ∈ C from (Cycle.challenge x).property)]
      change Cycle.queries seed s pr p (PathIndex.rankRing (Cycle.challenge x)) ≤ Cycle.queries seed s pr p x
      rw [PathIndex.read_ring]
    · unfold Cycle.queries gameCost; omega
  have total := (Finset.sum_le_sum fun x (_ : x ∈ (univ : Finset Column)) => point x).trans (Cycle.row_bounds seed s pr p).1
  have pos : (0:ℝ)<Finset.card C := by exact_mod_cast (show 0<Finset.card C by rw [Cycle.count]; positivity)
  rw [Fintype.expect_eq_sum_div_card,Fintype.card_fin]
  exact (div_le_iff₀ pos).mpr (by exact_mod_cast total)

theorem mean_columns : (𝔼 y : ↥paths, (columnProbes seed s pr y.val : ℝ)) ≤ 2 := by
  let f (y : ↥paths) : ℝ := columnProbes seed s pr y.val
  let g (z : ↥prefixes × Column) : ℝ := columnProbes seed s pr (join z.1.val z.2)
  have equal : (𝔼 z, g z) = (𝔼 y, f y) := Fintype.expect_equiv rows.symm g f (fun z => by simp only [f,g,row_path])
  change (𝔼 y, f y) ≤ _
  rw [← equal,mean_product g]
  have : Nonempty ↥prefixes := paths_nonempty.to_subtype.map (fun y : ↥paths => (rows y).1)
  exact (expect_le_expect (s := (univ : Finset ↥prefixes)) (fun z _ => column_row seed s pr z.val)).trans_eq (Fintype.expect_const _)

/-- Mean transcript reads of the scan, including the original, column rewinds and retries. -/
theorem mean_calls :
    (𝔼 y : ↥paths, 𝔼 b : Coins, ((run (transcript pr) seed s y.val b).columnCalls +
      (run (transcript pr) seed s y.val b).retryCalls : ℝ)) ≤ 29772 := by
  have inner (y : ↥paths) :
      (𝔼 b : Coins, ((run (transcript pr) seed s y.val b).columnCalls + (run (transcript pr) seed s y.val b).retryCalls : ℝ)) =
        (columnProbes seed s pr y.val : ℝ) + 𝔼 b : Coins, (retryProbes seed s pr y.val b : ℝ) := by
    simp only [agrees,expect_add_distrib,Fintype.expect_const]
  simp_rw [inner]
  rw [expect_add_distrib]
  exact (add_le_add (mean_columns seed s pr) (original_retry_probes seed s pr)).trans_eq (by norm_num)

def decoded (source : Path → Option Transcript) (total : ∀ y, (source y).isSome) : Read :=
  fun y => (source y).get (total y)

/-- An admitted prover gives one replay machine whose decoded answers drive the scan for
every setup, prover tape, public path and extractor tape. -/
theorem admitted_scan {bits : ℕ → ℕ} (wire : Wire) (A : Prover bits) (choose play : MachineProfile)
    (admitted : A.admitted wire choose play) :
    ∃ replay : Run (fun _ => 0), play.Admits (fun _ => 0) replay ∧ ∀ seed r,
      let source := Replay.read (bits := bits) wire replay seed r
      ∃ total : ∀ y, (source y).isSome, ∀ y b,
        run (decoded source total) seed (A.statement seed r) y b =
          ⟨onPath seed (A.statement seed r) (A.strategy seed r) y b,
            columnProbes seed (A.statement seed r) (A.strategy seed r) y,
            retryProbes seed (A.statement seed r) (A.strategy seed r) y b⟩ := by
  obtain ⟨replay,budget,eqn⟩ := Replay.admitted_replay wire A choose play admitted
  refine ⟨replay,budget,?_⟩
  intro seed r
  let source := Replay.read (bits := bits) wire replay seed r
  have eqv (y : Path) : source y = some (transcript (A.strategy seed r) y) := (eqn seed r y).1
  have total (y : Path) : (source y).isSome := by rw [eqv]; rfl
  refine ⟨total,?_⟩
  have read_eq : decoded source total = transcript (A.strategy seed r) := by
    funext y; exact Option.get_of_eq_some (total y) (eqv y)
  intro y b; rw [read_eq]; exact agrees ..

end ProtogaLattice.Exec.IVC.InteractiveGame.ShortScan
