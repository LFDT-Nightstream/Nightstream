import ProtogaLattice.Proofs.History.Checkpoint.Replay.Scan.Comparison
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Statement.Rate

/-! # Row evidence from the zero-fresh checkpoint scan -/

namespace ProtogaLattice.Exec.IVC.CheckpointRowEvidence
open LaneCost Protocols.IVC CheckpointPermutation CheckpointFullOutput CheckpointOriginalFoldTrace
  CheckpointOriginalInitial CheckpointDeciderLine CheckpointRoundOrder AdaptiveFoldGame.HistoryFoldCollision
  CheckpointTerminalStatement CheckpointStatementRate CheckpointStatementVisit CheckpointSelectionLaw
  AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile AdaptiveFoldGame.Kind14History Finset RoK RoK.PermQuery
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus readFold equation sigmaSite CheckpointOriginalVerifier.inspect checkDigest

def Continues (k : KeyInput) (f g : FoldClaim k.lane.types) (q : Equiv.Perm Block) : Prop :=
  fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧
    f.witness = g.witness ∧ (equation k g q).Nonzero

def Advances (k : KeyInput) (f : FoldClaim k.lane.types) (bytes : List Bool) (x : Block)
    (q : Equiv.Perm Block) (allowance total : ℕ) : Prop :=
  ∃ g, Physical k g bytes x q allowance total ∧ (CheckpointFinalEvidence.Evidence k f g q ∨ Continues k f g q)

set_option maxRecDepth 8192 in
theorem bad_step (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (side : Bool) (row : candidateRow k f p.val side ≠ 0)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (sigmaSite k f p.val) A h).run (answer p.val) = .found cp)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16) :
    let x := sigmaSite k f p.val
    let bytes := fun q : Completion cp.before => (cp.next (q.val x)).run (answer q.val)
    let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
      (dom cp.before).card (queries+allowance) : ℝ)
    (𝔼 q : Completion cp.before, if (∃ g, Physical k g (bytes q) x q.val allowance total) ∧
      ¬ Advances k f (bytes q) x q.val allowance total then (1:ℝ) else 0) ≤
      (if CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val then (1:ℝ) else 0) + cap +
        (CheckpointPairRing.affineLoss cp.before.length + cap) := by
  intro x bytes cap
  have statements := CheckpointTerminalStatement.selected k f h A queries allowance total budget p read pass ordered cp found unique
  have rows := CheckpointSelectedSigma.selected_sigma k f h A queries allowance total budget p read pass ordered cp found unique room side row
  apply le_trans _ (add_le_add statements rows)
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro q _
  split
  next bad =>
    obtain ⟨⟨g,phys⟩,none⟩ := bad
    obtain ⟨rd,ok,addr⟩ := phys
    have clean := fun e => none ⟨g,⟨rd,ok,addr⟩,.inl e⟩
    by_cases st : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g
    · have anchor := matching_return k f f _ allowance total p.val read pass rfl
      have saved := (matching_witness k f g f.witness zero allowance _ _ p.val anchor _ allowance total q.val rd ok st.symm).resolve_right
        (fun report => clean (.inl report))
      have dead := fun live => none ⟨g,⟨rd,ok,addr⟩,.inr ⟨st,saved,live⟩⟩
      split
      · split <;> norm_num
      · rw [ite_eq_left (Exists.intro g ⟨rd,ok,addr,st,saved,dead⟩)]
        norm_num
    · have failed := Bool.eq_false_iff.mpr (fun yes => clean (.inr yes))
      rw [ite_eq_left (Exists.intro g ⟨rd,ok,addr,st,failed⟩)]
      split <;> norm_num
  next => split <;> split <;> norm_num

noncomputable def step (k : KeyInput) (f : FoldClaim k.lane.types) (cp : SelectedCheckpoint.Site Block (List Bool))
    (x : Block) (allowance total : ℕ) (later : Equiv.Perm Block → ℝ) : Option (Completion cp.before) → ℝ
  | none => 1
  | some q =>
    let bytes := (cp.next (q.val x)).run (answer q.val)
    if (CheckpointFinalEvidence.outputAt k f x cp q).isSome then 0
    else if Advances k f bytes x q.val allowance total then later q.val else 1

noncomputable def excess (k : KeyInput) (cp : SelectedCheckpoint.Site Block (List Bool))
    (x : Block) (accept : Completion cp.before → Bool) (queries allowance total trials : ℕ) : ℝ :=
  let switched := 𝔼 q : Completion cp.before, if accept q = true ∧
    ¬ ∃ g, Physical k g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total then (1:ℝ) else 0
  let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
    (dom cp.before).card (queries+allowance) : ℝ)
  (switched + (cap + (CheckpointPairRing.affineLoss cp.before.length + cap))) * Retry.calls (Retry.rejects accept) trials

theorem fixed_key_excess (k : KeyInput) (acceptsApp : AdaptiveFoldGame.Application → Bool)
    (only : ∀ a, acceptsApp a = true → a = k.app) (cp : SelectedCheckpoint.Site Block (List Bool))
    (x : Block) (queries allowance total trials : ℕ) :
    let accept := fun q : Completion cp.before => CheckpointStatementVisit.accepts (address .sigma acceptsApp k.seed allowance total) x cp.next cp.before q.val
    let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
      (dom cp.before).card (queries+allowance) : ℝ)
    excess k cp x accept queries allowance total trials =
      (cap + (CheckpointPairRing.affineLoss cp.before.length + cap)) * Retry.calls (Retry.rejects accept) trials := by
  intro accept cap
  have clean (q : Completion cp.before) :
      ¬(accept q = true ∧ ¬ ∃ g, Physical k g ((cp.next (q.val x)).run (answer q.val)) x q.val allowance total) := by
    rintro ⟨yes,miss⟩
    exact miss (same_key_return .sigma k acceptsApp only _ x _ allowance total (of_decide_eq_true yes))
  simp only [excess,ite_eq_right (clean _),Finset.expect_const_zero,zero_add,cap]

set_option maxRecDepth 8192 in
theorem retry (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total trials : ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (side : Bool) (row : candidateRow k f p.val side ≠ 0)
    (ordered : ¬ Unordered h k.seed A allowance p.val) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect (sigmaSite k f p.val) A h).run (answer p.val) = .found cp)
    (unique : ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before)
    (room : cp.before.length < Params.v1Modulus^16)
    (accept : Completion cp.before → Bool) (later : Equiv.Perm Block → ℝ) (positive : ∀ q, 0 ≤ later q) :
    let x := sigmaSite k f p.val
    let run := fun bits => (Retry.search accept trials bits).1
    (𝔼 bits, step k f cp x allowance total later (run bits)) ≤
      (𝔼 bits, Retry.miss (fun _ => false) (run bits)) +
      (𝔼 bits, ((run bits).map (fun q => later q.val)).getD 0) +
      excess k cp x accept queries allowance total trials +
      (if CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val then (1:ℝ) else 0) := by
  intro x run
  let bytes := fun q : Completion cp.before => (cp.next (q.val x)).run (answer q.val)
  let bad := fun q => decide (¬ Advances k f (bytes q) x q.val allowance total)
  have bound : (𝔼 bits, step k f cp x allowance total later (run bits)) ≤
      (𝔼 bits, Retry.miss bad (run bits)) + 𝔼 bits, ((run bits).map (fun q => later q.val)).getD 0 := by
    rw [←expect_add_distrib]
    apply expect_le_expect
    intro bits _
    cases hit : run bits with
    | none => simp [step,Retry.miss]
    | some q => simp only [step,Retry.miss,Option.map_some,Option.getD_some]
                split <;> split <;> simp_all [bad,bytes]; linarith [positive q.val]
  have orig := found
  unfold SelectedCheckpoint.inspect at orig
  split at orig
  · cases orig
  next fresh =>
    have old := (SelectedCheckpoint.located x A h p.val p.property fresh cp orig).1
    let _ : Nonempty (Completion cp.before) := ⟨⟨p.val,old⟩⟩
    let B := program k.seed A allowance
    let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
      (dom cp.before).card (queries+allowance) : ℝ)
    have capNN : 0 ≤ cap := (expect_nonneg (fun _ _ => by split <;> norm_num)).trans
      (CheckpointSelectedSigma.capacity_mean k cp.before ⟨p.val,old⟩ B _ (CheckpointOriginalFoldTrace.calls k.seed A queries allowance budget))
    have affineNN : 0 ≤ CheckpointPairRing.affineLoss cp.before.length := by
      unfold CheckpointPairRing.affineLoss
      positivity
    have costNN : 0 ≤ Retry.calls (Retry.rejects accept) trials := by
      rw [←Retry.cost accept]; exact expect_nonneg (fun _ _ => Nat.cast_nonneg _)
    have falseMass : Retry.badMass accept (fun _ => false) = 0 := by simp [Retry.badMass,Retry.miss]
    have exhausted : 0 ≤ (𝔼 bits, Retry.miss (fun _ => false) (run bits)) := by
      apply expect_nonneg
      intro bits _
      cases run bits <;> simp [Retry.miss]
    by_cases unstable : CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val
    · rw [ite_eq_left unstable]
      have prob : (𝔼 bits, Retry.miss bad (run bits)) ≤ 1 := by
        apply expect_le Finset.univ_nonempty
        intro bits _
        cases run bits <;> simp [Retry.miss]; split <;> norm_num
      have extra : 0 ≤ excess k cp x accept queries allowance total trials := by
        unfold excess
        exact mul_nonneg (add_nonneg (expect_nonneg (fun _ _ => by split <;> norm_num)) (add_nonneg capNN (add_nonneg affineNN capNN))) costNN
      linarith
    rw [ite_eq_right unstable,add_zero]
    have base := bad_step k f h A queries allowance total budget p read pass zero side row ordered cp found unique room
    dsimp only at base
    rw [ite_eq_right unstable,zero_add] at base
    have mix : Retry.badMass accept bad ≤
        (𝔼 q : Completion cp.before, if accept q = true ∧ ¬ ∃ g, Physical k g (bytes q) x q.val allowance total then (1:ℝ) else 0) +
          (cap + (CheckpointPairRing.affineLoss cp.before.length+cap)) := by
      apply le_trans _ (add_le_add (le_refl _) base)
      rw [←expect_add_distrib]
      apply expect_le_expect
      intro q _
      change (if accept q then (if bad q then 1 else 0) else 0) ≤ _
      change (if accept q then (if bad q then 1 else 0) else 0) ≤
        (if accept q = true ∧ ¬ ∃ g, Physical k g (bytes q) x q.val allowance total then 1 else 0) +
        (if (∃ g, Physical k g (bytes q) x q.val allowance total) ∧ ¬ Advances k f (bytes q) x q.val allowance total then 1 else 0)
      by_cases yes : accept q = true <;> by_cases present : ∃ g, Physical k g (bytes q) x q.val allowance total <;>
        by_cases good : Advances k f (bytes q) x q.val allowance total <;> simp [yes,present,good,bad]
    apply bound.trans
    dsimp only [run] at *
    rw [Retry.failure,Retry.failure,falseMass,zero_mul,add_zero]
    have price := mul_le_mul_of_nonneg_right mix costNN
    unfold excess
    dsimp only [bytes,cap] at price
    linarith

noncomputable def baseline (choose : List Bool → Equiv.Perm Block → Option Block) (A : Producer)
    (h : Hist Block) (n : ℕ) (later : Equiv.Perm Block → ℝ) (p : Completion h) :=
  CheckpointStatementVisit.selected choose A h n false p + successful choose later A h n p

private theorem baseline_nonneg (choose : List Bool → Equiv.Perm Block → Option Block) (A : Producer)
    (h : Hist Block) (n : ℕ) (later : Equiv.Perm Block → ℝ) (pos : ∀ q, 0 ≤ later q) (p : Completion h) :
    0 ≤ baseline choose A h n later p := by
  unfold baseline CheckpointStatementVisit.selected successful
  cases orig : choose (A.run (answer p.val)) p.val with
  | none => norm_num
  | some x =>
    cases found : (SelectedCheckpoint.inspect x A h).run (answer p.val) with
    | found cp =>
      simp only [found,Bool.false_eq_true,ite_false]
      rw [←expect_add_distrib]
      apply expect_nonneg
      intro bits _
      cases (sample choose x cp n bits).1 <;> simp [Retry.miss,pos]
    | previous | inverse | absent => simp [found]

noncomputable def original (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer)
    (h : Hist Block) (queries allowance total sigmaTrials finalTrials : ℕ) (p : Completion h) : ℝ × ℝ :=
  let bytes := A.run (answer p.val)
  match readFold z bytes with
  | none => (0,0)
  | some ⟨k,f⟩ =>
    if acceptsApp k.app = true ∧ (CheckpointOriginalVerifier.inspect z bytes allowance total).run p.val = true ∧
        f.fresh.1 = 0 ∧ ∃ side, candidateRow k f p.val side ≠ 0 then
      let x := sigmaSite k f p.val
      match (SelectedCheckpoint.inspect x A h).run (answer p.val) with
      | .found cp =>
        if ¬ Unordered h z A allowance p.val ∧ ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn z))} cp.before ∧
            cp.before.length < Params.v1Modulus^16 then
          let choose := address .sigma acceptsApp z allowance total
          let later := CheckpointFinalEvidence.afterSigma h z A queries allowance total finalTrials
          (𝔼 bits, step k f cp x allowance total later (sample choose x cp sigmaTrials bits).1,
            excess k cp x (fun q => CheckpointStatementVisit.accepts choose x cp.next cp.before q.val) queries allowance total sigmaTrials)
        else (1,1)
      | _ => (1,0)
    else (0,0)

open CheckpointScanComparison (scanMiss comparableReport) in
theorem comparable_sigma (k : KeyInput) (root f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (tries : Stage → ℕ) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (row : ∃ side, candidateRow k f p.val side ≠ 0)
    (acc : f.running = root.running) (saved : f.witness = root.witness) :
    scanMiss k A h allowance total tries (comparableReport k root A) [.sigma,.final] p.val ≤
      (original (fun a => decide (a = k.app)) k.seed A h queries allowance total (tries .sigma) (tries .final) p).1 := by
  have upper := (CheckpointScanComparison.scanMiss_bounds k A h allowance total tries (comparableReport k root A) [.sigma,.final] p.val).2
  dsimp only [original]
  simp only [read]
  simp only [decide_true,pass,zero,row,true_and,ite_true]
  split
  next cp found =>
    split
    next good =>
      rw [CheckpointScanComparison.comparable_found k root f h A allowance total tries p .sigma [.final] read pass acc saved cp found]
      apply expect_le_expect
      intro bits _
      let x := sigmaSite k f p.val
      let select := address .sigma (fun a => decide (a = k.app)) k.seed allowance total
      let ret := (sample select x cp (tries .sigma) bits).1
      let later := CheckpointFinalEvidence.afterSigma h k.seed A queries allowance total (tries .final)
      change (match ret with
        | none => (1:ℝ)
        | some q => if (CheckpointFinalEvidence.outputAt k f x cp q).isSome then 0 else scanMiss k A h allowance total tries (comparableReport k root A) [.final] q.val) ≤ step k f cp x allowance total later ret
      cases ret with
      | none => exact le_rfl
      | some q =>
        dsimp only [step]
        split
        next => exact le_rfl
        next missing =>
          split
          next adv =>
            obtain ⟨g,physical,result⟩ := adv
            rcases result with win | ⟨st,w,live⟩
            · exact (CheckpointFinalEvidence.output_of_evidence k f g x cp q physical.1 win (by simpa using missing)).elim
            · have free : x ∉ h.map Prod.fst := by intro mem; simp [x,SelectedCheckpoint.inspect,mem] at found
              change (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp at found
              have loc := (SelectedCheckpoint.located x A h p.val p.property free cp
                (by simpa only [SelectedCheckpoint.inspect,ite_eq_right free] using found)).2.2 q.val q.property
              obtain ⟨rd,ok,_⟩ := physical
              rw [←loc.1] at rd ok
              have gzero := (congrArg (fun s => s.fresh) st).symm.trans zero
              have same := (congrArg (fun s => s.acc) st).symm.trans acc
              simpa only [later,CheckpointFinalEvidence.afterSigma,dite_eq_left loc.2] using
                CheckpointScanComparison.comparable_final k root g h A queries allowance total tries ⟨q.val,loc.2⟩ rd ok
                  gzero live same (w.symm.trans saved)
          next => exact (CheckpointScanComparison.scanMiss_bounds k A h allowance total tries (comparableReport k root A) [.final] q.val).2
    next => exact upper
  next => exact upper

open CheckpointOriginalStack in
theorem exposed_return (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (p : Completion h) (cp : SelectedCheckpoint.Site Block (List Bool)) (side : Bool) (allowance total : ℕ)
    (zero : f.fresh.1 = 0) (x : Block) (found : (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp)
    (q : Completion cp.before)
    (exposed : CheckpointAdaptiveStack.Exposes k f p.val q.val ((cp.next (q.val x)).run (answer q.val)) allowance total side) :
    Agrees q.val h ∧ ∃ g, readFold k.seed (A.run (answer q.val)) = some ⟨k,g⟩ ∧
      (CheckpointOriginalVerifier.inspect k.seed (A.run (answer q.val)) allowance total).run q.val = true ∧
      fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g ∧
      (Report k f.witness g.witness ∨ (g.fresh.1 = 0 ∧ candidateRow k g q.val side ≠ 0)) := by
  unfold SelectedCheckpoint.inspect at found
  split at found
  · cases found
  next fresh =>
    obtain ⟨bytes,old⟩ := (SelectedCheckpoint.located x A h p.val p.property fresh cp found).2.2 q.val q.property
    rw [←bytes] at exposed
    obtain ⟨g,m,hit⟩ := exposed
    refine ⟨old,g,m.1,m.2.1,m.2.2.1.symm,hit.imp_right ?_⟩
    rintro ⟨i,row⟩
    exact ⟨(congrArg (fun s => s.fresh) m.2.2.1).trans zero,fun eq => row (congrFun eq i)⟩

set_option maxRecDepth 8192 in
private theorem pointwise (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer)
    (h : Hist Block) (queries allowance total sigmaTrials finalTrials : ℕ) (budget : A.QueryBound queries) (p : Completion h) :
    let s := original acceptsApp z A h queries allowance total sigmaTrials finalTrials p
    let choose := address .sigma acceptsApp z allowance total
    let later := CheckpointFinalEvidence.afterSigma h z A queries allowance total finalTrials
    s.1 ≤ baseline choose A h sigmaTrials later p + s.2 +
      (if CheckpointOriginalDigest.Changed .running h z A allowance p.val then (1:ℝ) else 0) := by
  intro s choose later
  have pos := CheckpointFinalEvidence.nonnegative h z A queries allowance total finalTrials
  have nn := baseline_nonneg choose A h sigmaTrials later pos p
  have timing : 0 ≤ (if CheckpointOriginalDigest.Changed .running h z A allowance p.val then (1:ℝ) else 0) := by split <;> norm_num
  dsimp only [s,original]
  split
  next => linarith
  next k f rd =>
    have seed := readFold_seed rd
    subst z
    split
    next good =>
      obtain ⟨adm,pass,zero,side,row⟩ := good
      let x := sigmaSite k f p.val
      have yes : choose (A.run (answer p.val)) p.val = some x :=
        (address_iff ..).mpr ⟨k,f,rd,adm,pass,rfl⟩
      split
      next cp found =>
        split
        next ready =>
          have localBound := retry k f h A queries allowance total sigmaTrials budget p rd pass zero side row ready.1 cp found ready.2.1 ready.2.2
            (fun q => CheckpointStatementVisit.accepts choose x cp.next cp.before q.val) later pos
          simpa only [baseline,CheckpointStatementVisit.selected,successful,yes,found,sample,Bool.false_eq_true,ite_false,x] using localBound
        next => linarith
      next no =>
        unfold baseline CheckpointStatementVisit.selected successful
        rw [yes]
        cases selected : (SelectedCheckpoint.inspect x A h).run (answer p.val) with
        | found cp => exact (no cp selected).elim
        | absent | inverse | previous => simpa only [selected,Bool.false_eq_true,ite_false,add_zero,le_add_iff_nonneg_right] using timing
    next => linarith

theorem rate (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer)
    (h : Hist Block) (ref : Completion h) (queries allowance total sigmaTrials finalTrials : ℕ)
    (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let sigma := address .sigma acceptsApp z allowance total
    let row := original acceptsApp z A h queries allowance total sigmaTrials finalTrials
    let final := CheckpointFinalEvidence.original h z A queries allowance total finalTrials
    let P := (dom h).card
    let M := Fintype.card Block
    let n := queries + allowance
    let digest := ((permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) M P n +
      permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) M P n : ℚ) : ℝ)
    (𝔼 p, (row p).1) ≤ (𝔼 p, unavailable sigma A h p) + queries / ((sigmaTrials:ℝ)+1) +
      ((𝔼 p, (final p).2) + digest) + (𝔼 p, (row p).2) + digest := by
  intro sigma row final P M n digest
  apply (expect_le_expect (fun p _ => pointwise acceptsApp z A h queries allowance total sigmaTrials finalTrials budget p)).trans
  rw [expect_add_distrib,expect_add_distrib]
  apply add_le_add (add_le_add (CheckpointFinalEvidence.selected_rate h ref z A acceptsApp queries allowance total sigmaTrials finalTrials budget room) (le_refl _))
  rw [CheckpointPresetRetry.mass_indicator]
  have cost := CheckpointOriginalDigest.rate .running h ref.val ref.property z A queries allowance budget
  dsimp only at cost
  simpa only [Rat.cast_div,Rat.cast_natCast] using (Rat.cast_le (K := ℝ)).mpr cost

private theorem original_nonneg (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer)
    (h : Hist Block) (queries allowance total sigmaTrials finalTrials : ℕ) (p : Completion h) :
    0 ≤ (original acceptsApp z A h queries allowance total sigmaTrials finalTrials p).1 := by
  dsimp only [original]
  split
  next => rfl
  next k f read =>
    split
    next good =>
      split
      next cp found =>
        split
        next ready =>
          apply expect_nonneg
          intro bits _
          unfold step
          split
          · norm_num
          · dsimp only
            split
            · rfl
            · split
              · exact CheckpointFinalEvidence.nonnegative ..
              · norm_num
        next => norm_num
      next => norm_num
    next => rfl

section
open CheckpointScanComparison CheckpointOriginalStack

private theorem comparable_stacking_return (k : KeyInput) (root f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (tries : Stage → ℕ) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (acc : f.running = root.running) (saved : f.witness = root.witness)
    (x : Block) (cp : SelectedCheckpoint.Site Block (List Bool))
    (found : (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp) (q : Completion cp.before) (side : Bool)
    (exposed : CheckpointAdaptiveStack.Exposes k f p.val q.val ((cp.next (q.val x)).run (answer q.val)) allowance total side)
    (empty : (CheckpointFinalEvidence.outputAt k f x cp q).isNone = true) :
    ∃ old : Agrees q.val h, scanMiss k A h allowance total tries (comparableReport k root A) [.sigma,.final] q.val ≤
      (original (fun a => decide (a = k.app)) k.seed A h queries allowance total (tries .sigma) (tries .final) ⟨q.val,old⟩).1 := by
  obtain ⟨old,g,rd,ok,st,result⟩ := exposed_return k f h A p cp side allowance total zero x found q exposed
  have free : x ∉ h.map Prod.fst := by intro mem; simp [SelectedCheckpoint.inspect,mem] at found
  have raw := ((SelectedCheckpoint.located x A h p.val p.property free cp
    (by simpa only [SelectedCheckpoint.inspect,ite_eq_right free] using found)).2.2 q.val q.property).1
  have clean (hit : Report k f.witness g.witness) := CheckpointFinalEvidence.output_of_evidence k f g x cp q (raw ▸ rd) (.inl hit) empty
  obtain ⟨gz,wrong⟩ := result.resolve_left clean
  have eq := (matching_witness k f g f.witness zero allowance _ _ p.val
    (matching_return k f f _ allowance total p.val read pass rfl) _ allowance total q.val rd ok st.symm).resolve_right clean
  exact ⟨old, comparable_sigma k root g h A queries allowance total tries ⟨q.val,old⟩ rd ok gz ⟨side,wrong⟩
    ((congrArg (fun s => s.acc) st).symm.trans acc) (eq.symm.trans saved)⟩

theorem comparable_stacking (k : KeyInput) (root f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (tries : Stage → ℕ) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (wrong : ReadingMismatch k f p.val)
    (acc : f.running = root.running) (saved : f.witness = root.witness) :
    let choose := address .stacking (fun a => decide (a = k.app)) k.seed allowance total
    let later := fun q => if ok : Agrees q h then
      (original (fun a => decide (a = k.app)) k.seed A h queries allowance total (tries .sigma) (tries .final) ⟨q,ok⟩).1 else 0
    scanMiss k A h allowance total tries (comparableReport k root A) [.stacking,.sigma,.final] p.val ≤
      (originalReadings k.app k.seed A h queries allowance total (tries .stacking) p).1 + successful choose later A h (tries .stacking) p := by
  intro choose later
  have pos (q) : 0 ≤ later q := by dsimp only [later]; split; exact original_nonneg ..; rfl
  have positive := successful_nonneg choose later pos A h (tries .stacking) p
  have upper := (scanMiss_bounds k A h allowance total tries (comparableReport k root A) [.stacking,.sigma,.final] p.val).2
  let x := (stackingState k f p.val).block
  have addr : choose (A.run (answer p.val)) p.val = some x := (address_iff ..).mpr ⟨k,f,read,decide_eq_true rfl,pass,rfl⟩
  dsimp only [originalReadings]
  simp only [read,pass,zero,wrong,true_and,ite_true]
  split
  next cp found =>
    split
    next good =>
      rw [comparable_found k root f h A allowance total tries p .stacking [.sigma,.final] read pass acc saved cp found]
      unfold successful
      simp only [addr]
      change (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp at found
      rw [found]
      unfold stackingAt
      rw [←expect_add_distrib]
      apply expect_le_expect
      intro bits _
      let side := decide (f.proof.v1 ≠ sideReadings k f p.val true)
      let bad := stackingBad k f p.val cp allowance total
      let ret := (sample choose x cp (tries .stacking) bits).1
      change (match ret with
        | none => (1:ℝ)
        | some q => if (CheckpointFinalEvidence.outputAt k f x cp q).isSome then 0 else scanMiss k A h allowance total tries (comparableReport k root A) [.sigma,.final] q.val) ≤ Retry.miss bad ret + (ret.map (fun q => later q.val)).getD 0
      cases ret with
      | none => simp [Retry.miss]
      | some q =>
        dsimp only [Retry.miss,Option.map_some,Option.getD_some]
        split
        next => split <;> linarith [pos q.val]
        next empty =>
          split
          next => linarith [(scanMiss_bounds k A h allowance total tries (comparableReport k root A) [.sigma,.final] q.val).2,pos q.val]
          next ok =>
            simp only [zero_add]
            have hit := of_not_not ((Bool.eq_false_iff.mpr ok) |> of_decide_eq_false)
            rcases hit with exposed | ⟨g,⟨rd,_,_⟩,digest⟩
            · obtain ⟨old,le⟩ := comparable_stacking_return k root f h A queries allowance total tries p read pass zero acc saved x cp found q side exposed (by simpa using empty)
              simpa only [later,dite_eq_left old] using le
            · exact (CheckpointFinalEvidence.output_of_evidence k f g x cp q rd (.inr digest) (by simpa using empty)).elim
    next => linarith
  next => linarith
end

theorem terminal_reading_rate (app : AdaptiveFoldGame.Application) (z : Seed) (A : Producer)
    (h : Hist Block) (ref : Completion h) (queries allowance total stackTrials sigmaTrials finalTrials : ℕ)
    (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let acceptsApp := fun a => decide (a = app)
    let stack := address .stacking acceptsApp z allowance total
    let sigma := address .sigma acceptsApp z allowance total
    let readings := originalReadings app z A h queries allowance total stackTrials
    let row := original acceptsApp z A h queries allowance total sigmaTrials finalTrials
    let downstream := fun q => if ok : Agrees q h then (row ⟨q,ok⟩).1 else 0
    let final := CheckpointFinalEvidence.original h z A queries allowance total finalTrials
    let M := Fintype.card Block
    let P := (dom h).card
    let n := queries + allowance
    let digest := ((permEscapeSum (fun i => (2*i+1+CheckpointOriginalDigest.roots.card)*Params.v1Modulus^12) M P n +
      permEscapeSum (fun i => (i+1)*Params.v1Modulus^12) M P n : ℚ) : ℝ)
    (𝔼 p : Completion h, ((readings p).1 + successful stack downstream A h stackTrials p)) ≤
      ((𝔼 p, unavailable stack A h p) + queries/((stackTrials:ℝ)+1) + (𝔼 p, (readings p).2)) +
      ((𝔼 p, unavailable sigma A h p) + queries/((sigmaTrials:ℝ)+1) +
        ((𝔼 p, (final p).2) + digest) + (𝔼 p, (row p).2) + digest) := by
  intro acceptsApp stack sigma readings row downstream final M P n digest
  rw [expect_add_distrib]
  apply add_le_add (original_reading_rate app z A h ref queries allowance total stackTrials budget room)
  have transfer := original_distribution stack downstream A h ref stackTrials queries budget room (by
    intro q
    dsimp only [downstream]
    split
    · exact original_nonneg ..
    · rfl)
  apply transfer.trans
  have same (p : Completion h) : downstream p.val = (row p).1 := by
    simp only [downstream,dite_eq_left p.property,Subtype.coe_eta]
  simp_rw [same]
  exact rate acceptsApp z A h ref queries allowance total sigmaTrials finalTrials budget room

open CheckpointFirstSumcheck in
noncomputable def roundScores (app : AdaptiveFoldGame.Application) (z : Seed) (A : Producer) (h : Hist Block)
    (queries allowance total trials : ℕ) (j : Fin 25) (p : Completion h) : ℝ × ℝ :=
  let bytes := A.run (answer p.val)
  match readFold z bytes with
  | none => (0,0)
  | some ⟨k,f⟩ =>
    if k.app = app ∧ (CheckpointOriginalVerifier.inspect z bytes allowance total).run p.val = true ∧
        f.fresh.1 = 0 ∧ Pending k f p.val j.val then
      match (SelectedCheckpoint.inspect (CheckpointFirstSumcheck.address k f p.val j) A h).run (answer p.val) with
      | .found cp =>
        if ¬ Unordered h z A allowance p.val ∧ ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn z))} cp.before ∧
            ¬ CheckpointOriginalDigest.Changed .running h z A allowance p.val ∧ cp.before.length < Params.v1Modulus^16 then
          CheckpointFinalEvidence.roundAt k f A p.val j cp queries allowance total trials
        else (1,1)
      | _ => (1,1)
    else (0,0)

private theorem round_bound (app : AdaptiveFoldGame.Application) (z : Seed) (A : Producer) (h : Hist Block)
    (queries allowance total trials : ℕ) (budget : A.QueryBound queries) (j : Fin 25) (p : Completion h) :
    let r := roundScores app z A h queries allowance total trials j p
    0 ≤ r.1 ∧ r.1 ≤ r.2 := by
  dsimp only [roundScores]
  split
  next => exact ⟨le_rfl,le_rfl⟩
  next k f rd =>
    have seed := readFold_seed rd
    subst z
    split
    next valid =>
      split
      next cp found =>
        split
        next good =>
          exact CheckpointFinalEvidence.round_retry k f h A p queries allowance total trials budget j valid.2.2.2 valid.2.2.1
            rd valid.2.1 cp found good.1 good.2.1 good.2.2.1 good.2.2.2
        next => exact ⟨zero_le_one,le_rfl⟩
      next => exact ⟨zero_le_one,le_rfl⟩
    next => exact ⟨le_rfl,le_rfl⟩

private theorem reading_nonneg (app : AdaptiveFoldGame.Application) (z : Seed) (A : Producer) (h : Hist Block)
    (queries allowance total trials : ℕ) (p : Completion h) :
    0 ≤ (originalReadings app z A h queries allowance total trials p).1 := by
  dsimp only [originalReadings]
  split
  next => rfl
  next k f rd =>
    split
    next valid =>
      split
      next cp found =>
        split
        next ready =>
          apply expect_nonneg
          intro coins _
          unfold Retry.miss
          split <;> (try split) <;> norm_num
        next => norm_num
      next => norm_num
    next => rfl

theorem sumcheck_scan (app : AdaptiveFoldGame.Application) (z : Seed) (A : Producer) (h : Hist Block) (ref : Completion h)
    (queries allowance total stackTrials sigmaTrials finalTrials : ℕ) (tries : Fin 25 → ℕ) (budget : A.QueryBound queries)
    (room : h.length+queries < Params.v1Modulus^5) :
    let acceptsApp := fun a => decide (a = app)
    let choose := fun j => address (.round j) acceptsApp z allowance total
    let scores := fun j => roundScores app z A h queries allowance total (tries j) j
    let stack := address .stacking acceptsApp z allowance total
    let readings := originalReadings app z A h queries allowance total stackTrials
    let row := original acceptsApp z A h queries allowance total sigmaTrials finalTrials
    let downstream := fun q => if ok : Agrees q h then (row ⟨q,ok⟩).1 else 0
    let terminal := fun q => if ok : Agrees q h then
      (readings ⟨q,ok⟩).1 + successful stack downstream A h stackTrials ⟨q,ok⟩ else 0
    (𝔼 p : Completion h, schedule choose A h tries (fun j p => (scores j p).1) terminal (List.finRange 25) p.val) ≤
      ((List.finRange 25).map (fun j => 𝔼 p : Completion h, (scores j p).2)).sum +
      (𝔼 p : Completion h, ((readings p).1 + successful stack downstream A h stackTrials p)) := by
  intro acceptsApp choose scores stack readings row downstream terminal
  have localBound := fun j => round_bound app z A h queries allowance total (tries j) budget j
  have pos (q) : 0 ≤ downstream q := by
    dsimp only [downstream]
    split
    · exact original_nonneg ..
    · rfl
  have terminalPos (q) : 0 ≤ terminal q := by
    dsimp only [terminal]
    split
    · exact add_nonneg (reading_nonneg ..) (successful_nonneg _ _ pos ..)
    · rfl
  have bound := schedule_bound choose A h tries _ terminal (fun j p => (localBound j p).1) terminalPos
    (List.finRange 25) ref queries budget room (fun j => 𝔼 p, (scores j p).2)
    (fun j => expect_le_expect (fun p _ => (localBound j p).2))
  have same (p : Completion h) : terminal p.val = (readings p).1 + successful stack downstream A h stackTrials p := by
    simp only [terminal,dite_eq_left p.property,Subtype.coe_eta]
  simpa only [same] using bound

open CheckpointScanComparison
open CheckpointFirstSumcheck (Pending RoundPrefix)
private theorem comparable_round (k : KeyInput) (root f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (tries : Stage → ℕ) (p : Completion h) (j : Fin 25) (rest : List Stage)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) (pending : Pending k f p.val j.val)
    (acc : f.running = root.running) (saved : f.witness = root.witness)
    (later : Equiv.Perm Block → ℝ) (pos : ∀ q, 0 ≤ later q)
    (next : ∀ (q : Completion h) (g : FoldClaim k.lane.types), readFold k.seed (A.run (answer q.val)) = some ⟨k,g⟩ →
      (CheckpointOriginalVerifier.inspect k.seed (A.run (answer q.val)) allowance total).run q.val = true →
      g.fresh.1 = 0 → Pending k g q.val (j.val+1) → g.running = root.running → g.witness = root.witness →
      scanMiss k A h allowance total tries (comparableReport k root A) rest q.val ≤ later q.val) :
    let choose := address (.round j) (fun a => decide (a = k.app)) k.seed allowance total
    scanMiss k A h allowance total tries (comparableReport k root A) (.round j :: rest) p.val ≤
      (roundScores k.app k.seed A h queries allowance total (tries (.round j)) j p).1 +
      successful choose later A h (tries (.round j)) p := by
  intro choose
  have positive := successful_nonneg choose later pos A h (tries (.round j)) p
  have upper := (scanMiss_bounds k A h allowance total tries (comparableReport k root A) (.round j :: rest) p.val).2
  let x := CheckpointFirstSumcheck.address k f p.val j
  have addr : choose (A.run (answer p.val)) p.val = some x := (address_iff ..).mpr ⟨k,f,read,decide_eq_true rfl,pass,rfl⟩
  dsimp only [roundScores]
  simp only [read,pass,zero,pending,true_and,ite_true]
  split
  next cp found =>
    split
    next good =>
      rw [comparable_found k root f h A allowance total tries p (.round j) rest read pass acc saved cp found]
      unfold successful
      simp only [addr]
      change (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp at found
      rw [found]
      unfold CheckpointFinalEvidence.roundAt
      rw [←expect_add_distrib]
      apply expect_le_expect
      intro bits _
      let ret := (sample choose x cp (tries (.round j)) bits).1
      let bad := CheckpointFinalEvidence.roundBad k f A p.val j cp
      change (match ret with
        | none => (1:ℝ)
        | some q => if (CheckpointFinalEvidence.outputAt k f x cp q).isSome then 0 else scanMiss k A h allowance total tries (comparableReport k root A) rest q.val) ≤ Retry.miss bad ret + (ret.map (fun q => later q.val)).getD 0
      cases hit : ret with
      | none => simp [Retry.miss]
      | some q =>
        dsimp only [Retry.miss,Option.map_some,Option.getD_some]
        split
        next => split <;> linarith [pos q.val]
        next empty =>
          split
          next => linarith [(scanMiss_bounds k A h allowance total tries (comparableReport k root A) rest q.val).2,pos q.val]
          next ok =>
            simp only [zero_add]
            have noReport : (CheckpointFinalEvidence.outputAt k f x cp q).isNone = true := by simpa using empty
            dsimp only [x] at noReport
            simp only [bad,CheckpointFinalEvidence.roundBad,noReport,Bool.true_and,decide_eq_true_eq,not_not] at ok
            obtain ⟨g,rd,pre,more⟩ := ok
            have free : x ∉ h.map Prod.fst := by intro mem; simp [SelectedCheckpoint.inspect,mem] at found
            have loc := (SelectedCheckpoint.located x A h p.val p.property free cp
              (by simpa only [SelectedCheckpoint.inspect,ite_eq_right free] using found)).2.2 q.val q.property
            have returned := CheckpointStatementVisit.returned choose x cp (tries (.round j)) bits q hit
            obtain ⟨_,_,_,_,checked,_⟩ := (address_iff ..).mp returned
            rw [←loc.1] at checked
            exact next ⟨q.val,loc.2⟩ g rd checked ((congrArg (fun s => s.fresh) pre.statement).symm.trans zero)
              more ((congrArg (fun s => s.acc) pre.statement).symm.trans acc) (pre.saved.symm.trans saved)
    next => linarith
  next => linarith
theorem pending_miss (k : KeyInput) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (tries : Stage → ℕ) (budget : A.QueryBound queries) (p : Completion h) :
    let acceptsApp := fun a => decide (a = k.app)
    let choose := fun j => address (.round j) acceptsApp k.seed allowance total
    let now := fun j (q : Completion h) => (roundScores k.app k.seed A h queries allowance total (tries (.round j)) j q).1
    let stack := address .stacking acceptsApp k.seed allowance total
    let later := fun q => if ok : Agrees q h then
      (original acceptsApp k.seed A h queries allowance total (tries .sigma) (tries .final) ⟨q,ok⟩).1 else 0
    let last := fun q => if ok : Agrees q h then
      (originalReadings k.app k.seed A h queries allowance total (tries .stacking) ⟨q,ok⟩).1 +
        successful stack later A h (tries .stacking) ⟨q,ok⟩ else 0
    (originalMiss k A h allowance total tries (fun f p => f.fresh.1 = 0 ∧ Pending k f p 0) p).2 ≤
      schedule choose A h (fun j => tries (.round j)) now last (List.finRange 25) p.val := by
  intro acceptsApp choose now stack later last
  have pos (q) : 0 ≤ later q := by dsimp only [later]; split; exact original_nonneg ..; rfl
  have lastPos (q) : 0 ≤ last q := by
    dsimp only [last]
    split
    · exact add_nonneg (reading_nonneg ..) (successful_nonneg _ _ pos ..)
    · rfl
  have nonneg := schedule_nonneg choose A h (fun i => tries (.round i)) now last
    (fun i q => (round_bound k.app k.seed A h queries allowance total _ budget i q).1) lastPos
  have down (root : FoldClaim k.lane.types) (js : List (Fin 25)) (n : ℕ) (atEnd : n + js.length = 25)
      (indices : js.map Fin.val = List.range' n js.length) (p : Completion h) (f : FoldClaim k.lane.types)
      (rd : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
      (ok : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
      (gz : f.fresh.1 = 0) (pend : Pending k f p.val n) (a : f.running = root.running) (w : f.witness = root.witness) :
      scanMiss k A h allowance total tries (comparableReport k root A) (js.map Stage.round ++ [.stacking,.sigma,.final]) p.val ≤
        schedule choose A h (fun j => tries (.round j)) now last js p.val := by
    induction js generalizing n p f with
    | nil =>
      simp only [List.length_nil,Nat.add_zero] at atEnd
      subst n
      simpa only [List.map_nil,List.nil_append,schedule,last,dite_eq_left p.property,Subtype.coe_eta] using
        comparable_stacking k root f h A queries allowance total tries p rd ok gz
          (CheckpointFirstSumcheck.pending_end k f p.val (checked_fold k f _ p.val allowance total rd ok) pend) a w
    | cons j js ih =>
      simp only [List.length_cons,List.map_cons,List.range'_succ,List.cons.injEq] at indices
      obtain ⟨rfl,tail⟩ := indices
      simp only [List.map_cons,List.cons_append,schedule,dite_eq_left p.property,Subtype.coe_eta]
      apply comparable_round k root f h A queries allowance total tries p j _ rd ok gz pend a w
      · exact nonneg js
      · intro q g rd ok gz pend a w
        exact ih (j.val+1) (by simp only [List.length_cons] at atEnd; omega) tail q g rd ok gz pend a w
  dsimp only [originalMiss]
  split
  next => exact nonneg _ _
  next l f rd =>
    split
    next eq =>
      subst l
      split
      next valid =>
        exact down f (List.finRange 25) 0 (by simp) (by simp [List.range_eq_range']) p f rd valid.1 valid.2.1 valid.2.2 rfl rfl
      next => exact nonneg _ _
    next => exact nonneg _ _

noncomputable def initialCharge (k : KeyInput) (f : FoldClaim k.lane.types) (A : Producer) (h : Hist Block)
    (queries allowance total trials : ℕ) (p : Completion h) : ℝ :=
  let x := (initialState k f p.val).block
  match (SelectedCheckpoint.inspect x A h).run (answer p.val) with
  | .found cp =>
    if ¬ Unordered h k.seed A allowance p.val ∧ ChainsUnique {Duplex.rootOf (tag k.app (List.ofFn k.seed))} cp.before ∧
        ¬ CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val ∧ cp.before.length + 6 ≤ Params.v1Modulus^12 then
      let choose := address .initial (fun a => decide (a = k.app)) k.seed allowance total
      let r := Retry.rejects (fun q : Completion cp.before => accepts choose x cp.next cp.before q.val)
      let cap := (permEscapeSum (fun i => (2*i+1+1)*Params.v1Modulus^12) (Fintype.card Block)
        (dom cp.before).card (queries+allowance) : ℝ)
      r^trials + (27/(Params.v1Modulus:ℝ)^2 + CheckpointInitialAverage.capLoss cp.before.length + cap)*Retry.calls r trials
    else 1
  | _ => 1

private theorem original_comparison_bounds (k : KeyInput) (A : Producer) (h : Hist Block) (allowance total : ℕ)
    (tries : Stage → ℕ) (keep : FoldClaim k.lane.types → Equiv.Perm Block → Prop) (p : Completion h) :
    0 ≤ (originalMiss k A h allowance total tries keep p).2 := by
  dsimp only [originalMiss]
  split
  · rfl
  · split
    · split
      · exact (scanMiss_bounds ..).1
      · rfl
    · rfl

private theorem initial_step (k : KeyInput) (f : FoldClaim k.lane.types) (h : Hist Block) (A : Producer)
    (queries allowance total : ℕ) (tries : Stage → ℕ) (budget : A.QueryBound queries) (p : Completion h)
    (read : readFold k.seed (A.run (answer p.val)) = some ⟨k,f⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed (A.run (answer p.val)) allowance total).run p.val = true)
    (zero : f.fresh.1 = 0) :
    let choose := address .initial (fun a => decide (a = k.app)) k.seed allowance total
    let later := fun q => if old : Agrees q h then
      (originalMiss k A h allowance total tries (fun g v => g.fresh.1 = 0 ∧ Pending k g v 0) ⟨q,old⟩).2 else 0
    scanMiss k A h allowance total tries (comparableReport k f A) (.initial :: foldStages) p.val ≤
      initialCharge k f A h queries allowance total (tries .initial) p + successful choose later A h (tries .initial) p := by
  intro choose later
  have pos (q) : 0 ≤ later q := by dsimp only [later]; split; exact original_comparison_bounds ..; rfl
  have positive := successful_nonneg choose later pos A h (tries .initial) p
  have upper := (scanMiss_bounds k A h allowance total tries (comparableReport k f A) (.initial :: foldStages) p.val).2
  let x := (initialState k f p.val).block
  have addr : choose (A.run (answer p.val)) p.val = some x := (address_iff ..).mpr ⟨k,f,read,decide_eq_true rfl,pass,rfl⟩
  dsimp only [initialCharge]
  split
  next cp found =>
    split
    next good =>
      have price := CheckpointFinalEvidence.initial_retry k f h A p queries allowance total (tries .initial) budget
        read pass zero cp found good.1 good.2.1 good.2.2.1 good.2.2.2
      apply le_trans _ (add_le_add price (le_refl _))
      rw [comparable_found k f f h A allowance total tries p .initial foldStages read pass rfl rfl cp found]
      unfold successful
      simp only [addr]
      change (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp at found
      rw [found,←expect_add_distrib]
      apply expect_le_expect
      intro bits _
      let ret := (sample choose x cp (tries .initial) bits).1
      let bad := CheckpointFinalEvidence.initialBad k f A p.val cp
      change (match ret with
        | none => (1:ℝ)
        | some q => if (CheckpointFinalEvidence.outputAt k f x cp q).isSome then 0 else scanMiss k A h allowance total tries (comparableReport k f A) foldStages q.val) ≤ Retry.miss bad ret + (ret.map (fun q => later q.val)).getD 0
      cases hit : ret with
      | none => simp [Retry.miss]
      | some q =>
        dsimp only [Retry.miss,Option.map_some,Option.getD_some]
        split
        next => split <;> linarith [pos q.val]
        next missing =>
          split
          next => linarith [(scanMiss_bounds k A h allowance total tries (comparableReport k f A) foldStages q.val).2,pos q.val]
          next ok =>
            have noReport : (CheckpointFinalEvidence.outputAt k f (initialState k f p.val).block cp q).isNone = true := by simpa [x] using missing
            simp only [bad,CheckpointFinalEvidence.initialBad,noReport,Bool.true_and,decide_eq_true_eq,not_not] at ok
            obtain ⟨g,rd,acc,w,gz,pend⟩ := ok
            have free : x ∉ h.map Prod.fst := by intro mem; simp [SelectedCheckpoint.inspect,mem] at found
            have loc := (SelectedCheckpoint.located x A h p.val p.property free cp
              (by simpa only [SelectedCheckpoint.inspect,ite_eq_right free] using found)).2.2 q.val q.property
            obtain ⟨_,_,_,_,checked,_⟩ := (address_iff ..).mp (returned choose x cp (tries .initial) bits q hit)
            rw [←loc.1] at checked
            simp only [later,dite_eq_left loc.2,originalMiss,rd,dite_true,checked,gz,pend,true_and,ite_true,zero_add]
            rw [comparableReport_eq k f A g acc w]
    next => linarith
  next => linarith

theorem zero_fresh_scan (k : KeyInput) (h : Hist Block) (A : Producer) (queries allowance total : ℕ)
    (tries : Stage → ℕ) (ref : Completion h) (budget : A.QueryBound queries)
    (room : h.length+queries < Params.v1Modulus^5) :
    let stages := Stage.initial :: foldStages
    let select := fun j => address j (fun a => decide (a = k.app)) k.seed allowance total
    let pending := fun p => (originalMiss k A h allowance total tries (fun f v => f.fresh.1 = 0 ∧ Pending k f v 0) p).2
    let initial := fun p : Completion h =>
      let raw := A.run (answer p.val)
      match readFold k.seed raw with
      | some ⟨l,f⟩ => if l = k ∧ (CheckpointOriginalVerifier.inspect k.seed raw allowance total).run p.val = true ∧ f.fresh.1 = 0 then
          initialCharge l f A h queries allowance total (tries .initial) p else 0
      | none => 0
    let risk := 𝔼 p : Completion h, if Unordered h k.seed A allowance p.val ∨ CheckpointOriginalDigest.Changed .running h k.seed A allowance p.val then (1:ℝ) else 0
    (𝔼 p : Completion h, (originalMiss k A h allowance total tries (fun f _ => f.fresh.1 = 0) p stages).1) ≤
      ((𝔼 p, initial p) + 𝔼 p, pending p) +
      (stages.map (fun j => 2*risk + 𝔼 p : Completion h, successful (select j)
        (parentCollision k.seed A p.val) A h (tries j) p)).sum := by
  intro stages select pending initial risk
  apply (original_miss_rate k A h allowance total tries (fun f _ => f.fresh.1 = 0) ref queries budget room stages).trans
  apply add_le_add _ (le_refl _)
  let later := fun q => if old : Agrees q h then pending ⟨q,old⟩ else 0
  have pos (q) : 0 ≤ later q := by dsimp only [later,pending]; split; exact original_comparison_bounds ..; rfl
  have bound (p : Completion h) : (originalMiss k A h allowance total tries (fun f _ => f.fresh.1 = 0) p stages).2 ≤
      initial p + successful (select .initial) later A h (tries .initial) p := by
    have nonneg := successful_nonneg (select .initial) later pos A h (tries .initial) p
    dsimp only [initial,originalMiss]
    split
    next rd => simpa only [rd,zero_add] using nonneg
    next l f rd =>
      simp only [rd]
      by_cases key : l = k
      · subst l
        simp only [dite_true,true_and]
        split
        next yes => exact initial_step k f h A queries allowance total tries budget p rd yes.1 yes.2
        next => simpa only [zero_add] using nonneg
      · simp only [key,dite_false,false_and,ite_false,zero_add]
        exact nonneg
  apply (expect_le_expect (fun p _ => bound p)).trans
  rw [expect_add_distrib]
  apply add_le_add (le_refl _) _
  have law := original_distribution (select .initial) later A h ref (tries .initial) queries budget room pos
  have onHistory (p : Completion h) : later p.val = pending p := by simp only [later,dite_eq_left p.property,Subtype.coe_eta]
  simpa only [onHistory] using law

end ProtogaLattice.Exec.IVC.CheckpointRowEvidence
