import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Causal

/-! # Adaptive root bounds for the verifier’s sum-check rounds -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundRoots

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork CheckpointEntryRetry CheckpointTableRetry OracleComp Finset Fintype
open CheckpointGamma (E)
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] CheckpointRound.roundKeys

theorem roots (p : Polynomial E) (ne : p ≠ 0) (d : ℕ) (deg : p.natDegree ≤ d) :
    (𝔼 x : E, if p.eval x = 0 then (1:ℝ) else 0) ≤ d/(Params.v1Modulus:ℝ)^2 := by
  classical
  have count := (Polynomial.card_roots_le_natDegree (Protocols.sampling_field (univ : Finset E)) ne).trans deg
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole]
  simp only [E,Fq2.card,Nat.cast_pow]
  exact div_le_div_of_nonneg_right (by exact_mod_cast count) (by positivity)

variable (a : Application) (seed : List UInt8) (A : Submitter a seed) (j : Fin 25) (base : Oracle)
abbrev Key := ↥(CheckpointRound.roundKeys a seed)

noncomputable def field (t : Table a seed) := oracle _ base (CheckpointRound.fieldEntry a seed) t

open Classical in
noncomputable def hitRoot (p : Polynomial E) (d : ℕ) (x : E) : Bool :=
  decide (p ≠ 0 ∧ p.natDegree ≤ d ∧ p.eval x = 0)

theorem selected_roots (P : Oracle → Key a seed → Polynomial E) (d : ℕ) :
    let K := CheckpointRound.roundKeys a seed
    let stage := CheckpointRound.slot j
    let erased := fun (t : Table a seed) (k : ↥K) => replaceEntry k.val (field a seed base t) (CheckpointRound.fieldEntry a seed k) 0
    let bound := (𝔼 t : Table a seed, ((atDepth (stageDepth a seed stage) (reads (field a seed base t) A)).length : ℝ))+1
    (𝔼 t : Table a seed, ∑ k : ↥K, if picked a seed A stage (field a seed base t) k.val && hitRoot (P (erased t k) k) d (t k) then (1:ℝ) else 0) ≤
      bound * (d/(Params.v1Modulus:ℝ)^2) := by
  classical
  intro K stage erased bound
  let stat (t : Table a seed) (k : ↥K) (x : E) : ℝ :=
    if selected a seed A stage k.val (field a seed base t) (CheckpointRound.fieldEntry a seed k) x &&
      hitRoot (P (erased t k) k) d x then 1 else 0
  have blind k x t u (agree : ∀ h, h ≠ k → t h = u h) : stat t k x = stat u k x := by
    have outside := CheckpointTableRetry.outside K base (CheckpointRound.fieldEntry a seed) t u k agree
    let score (G Z : Oracle) : ℝ := if picked a seed A stage G k.val && hitRoot (P Z k) d x then 1 else 0
    exact congrArg₂ score (outside x) (outside 0)
  have zero t k x (no : selected a seed A stage k.val (field a seed base t) (CheckpointRound.fieldEntry a seed k) x = false) :
      stat t k x = 0 := by simp [stat,no]
  have each (t : Table a seed) (k : ↥K) : (𝔼 x, stat t k x) ≤ d/(Params.v1Modulus:ℝ)^2 := by
    let p := P (erased t k) k
    by_cases ok : p ≠ 0 ∧ p.natDegree ≤ d
    · apply le_trans _ (roots p ok.1 d ok.2)
      apply expect_le_expect
      intro x _
      change (if _ && hitRoot p d x then _ else _) ≤ _
      by_cases h : p.eval x = 0 <;> simp [hitRoot,ok.1,ok.2,h]; split <;> norm_num
    · have empty : ∀ x, stat t k x = 0 := by
        intro x
        have no : hitRoot p d x = false := by
          apply decide_eq_false
          exact fun h => ok ⟨h.1,h.2.1⟩
        change (if _ && hitRoot p d x then _ else _) = _
        simp [no]
      simp only [empty,Fintype.expect_const]; positivity
  have charge := CheckpointTableRetry.charge K base (CheckpointRound.fieldEntry a seed) a seed A stage stat
    (show (0:ℝ) ≤ d/(Params.v1Modulus:ℝ)^2 by positivity) blind zero each
  have storedPick (t : Table a seed) (k : ↥K) : selected a seed A stage k.val (field a seed base t) (CheckpointRound.fieldEntry a seed k) (t k) =
      picked a seed A stage (field a seed base t) k.val := original_pick K base (CheckpointRound.fieldEntry a seed) a seed A stage t k
  simp only [stat,storedPick] at charge
  simpa only [bound,field,K] using charge

theorem message_length (f : File a seed) (i : Fin 25) : (f.proof.msgs i).length = 8 := by
  refine Fin.addCases (m := 6) (n := 19) (motive := fun j => (f.proof.msgs j).length = 8) ?_ ?_ i
  · intro j; simp [StackProof.msgs]; rfl
  · intro j; simp [StackProof.msgs]; rfl

theorem degree (H : Oracle) (f : File a seed) (i : Fin 25) : (CheckpointRoundCausal.polynomial a seed H f i).natDegree ≤ 8 := by
  exact (natDegree_roundPoly _ _).trans (message_length a seed f i).le

theorem erased_polynomial (H : Oracle) (f g : File a seed) (i : Fin 25)
    (same : CheckpointRound.addr a seed f i = CheckpointRound.addr a seed g i)
    (st : HistoryFoldCollision.fileStatement a seed f = HistoryFoldCollision.fileStatement a seed g) :
    let G := CheckpointReportFork.replace H (CheckpointRound.addr a seed f i) 0
    CheckpointRoundCausal.polynomial a seed H f i = CheckpointRoundCausal.polynomial a seed G g i := by
  intro G
  have run : f.running = g.running := congrArg (fun s => s.acc) st
  obtain ⟨_,beta,gamma⟩ := CheckpointRoundCausal.early a seed H f g i 0 st
  have msg := CheckpointRound.typed_messages a seed f g i same
  have prior := CheckpointRound.prior a seed H G f g i same (fun tr n ne => by
    simp [G,CheckpointReportFork.replace,replaceEntry,ne])
  simp only [CheckpointRoundCausal.polynomial,laneRoundPolys,roundPolys,run,beta,gamma,msg i le_rfl]
  congr 2
  exact CheckpointRoundCausal.claim_prefix _ _ _ _ _ _ _ (fun k h => ⟨msg k (Fin.le_of_lt h),prior k h⟩)

abbrev Reference := Oracle → Key a seed → File a seed × Polynomial E

noncomputable def mask (t : Table a seed) (k : Key a seed) := CheckpointReportFork.replace (field a seed base t) k.val 0

def Reconciles (ref : Reference a seed) (t : Table a seed) : Prop :=
  ∃ r : Submission a seed, evalWithAnswerFn (answer (field a seed base t)) (checked a seed A) = some r ∧
    ∃ k : Key a seed, CheckpointRound.addr a seed r.1 j = k.val ∧
      let (g,p) := ref (mask a seed base t k) k
      let m := CheckpointRoundCausal.polynomial a seed (field a seed base t) r.1 j
      CheckpointRound.addr a seed g j = k.val ∧ HistoryFoldCollision.fileStatement a seed r.1 = HistoryFoldCollision.fileStatement a seed g ∧
        let y := (CheckpointRoundCausal.ch a seed (field a seed base t) r.1).ρ j
        p.natDegree ≤ 8 ∧ m ≠ p ∧ m.eval y = p.eval y

open Classical in
theorem adaptive (ref : Reference a seed) :
    let bound := (𝔼 t : Table a seed, ((atDepth (stageDepth a seed (CheckpointRound.slot j)) (reads (field a seed base t) A)).length : ℝ))+1
    (𝔼 t : Table a seed, if Reconciles a seed A j base ref t then (1:ℝ) else 0) ≤ bound * (8/(Params.v1Modulus:ℝ)^2) := by
  intro bound
  let P : Oracle → Key a seed → Polynomial E := fun Z k =>
    CheckpointRoundCausal.polynomial a seed Z (ref Z k).1 j - (ref Z k).2
  apply le_trans _ (selected_roots a seed A j base P 8)
  apply expect_le_expect
  intro t _
  let term (k : Key a seed) : ℝ := if picked a seed A (CheckpointRound.slot j) (field a seed base t) k.val &&
    hitRoot (P (mask a seed base t k) k) 8 (t k) then 1 else 0
  change (if Reconciles a seed A j base ref t then (1:ℝ) else 0) ≤ ∑ k, term k
  have pos k : 0 ≤ term k := by unfold term; split <;> norm_num
  split
  · rename_i h
    obtain ⟨r,accepted,k,atK,same,st,deg,ne,eq⟩ := h
    let Z := mask a seed base t k
    let g := (ref Z k).1
    let p := (ref Z k).2
    have old : picked a seed A (CheckpointRound.slot j) (field a seed base t) k.val = true := by
      simp only [picked,accepted,Option.bind_some,CheckpointRound.read_address,atK,beq_self_eq_true]
    have samePoly := erased_polynomial a seed (field a seed base t) r.1 g j (atK.trans same.symm) st
    rw [atK] at samePoly
    change CheckpointRoundCausal.polynomial a seed (field a seed base t) r.1 j = CheckpointRoundCausal.polynomial a seed Z g j at samePoly
    have low : (P Z k).natDegree ≤ 8 := (Polynomial.natDegree_sub_le _ _).trans (max_le (degree a seed Z g j) deg)
    have read : (CheckpointRoundCausal.ch a seed (field a seed base t) r.1).ρ j = t k := by
      have mem : CheckpointRound.addr a seed r.1 j ∈ CheckpointRound.roundKeys a seed := atK ▸ k.property
      exact (CheckpointRound.decode a seed base t r.1 j mem).trans (congrArg t (Subtype.ext atK))
    rw [read] at eq
    have root : hitRoot (P Z k) 8 (t k) = true := by
      apply decide_eq_true
      exact ⟨sub_ne_zero.mpr (samePoly ▸ ne),low,by rw [show P Z k = _ - p from rfl,Polynomial.eval_sub,← samePoly,eq,sub_self]⟩
    have one : term k = 1 := by
      change (if picked a seed A (CheckpointRound.slot j) (field a seed base t) k.val && hitRoot (P Z k) 8 (t k) then (1:ℝ) else 0) = 1
      rw [old,root]
      rfl
    exact one.symm.le.trans (Finset.single_le_sum (fun i _ => pos i) (Finset.mem_univ k))
  · exact Finset.sum_nonneg fun k _ => pos k

theorem depth_reads (xs : List Transcript) :
    ∑ i : Fin 25, (atDepth (stageDepth a seed (CheckpointRound.slot i)) xs).length ≤ xs.length := by
  classical
  let depth := fun i => stageDepth a seed (CheckpointRound.slot i)
  have inj : Function.Injective depth := by
    intro i j same
    have off := Nat.add_left_cancel same
    have eq := (show (HistoryChallengeSchedule.offsets 25).Nodup by decide).getElem_inj_iff.mp off
    apply Fin.ext
    simpa [CheckpointRound.slot] using eq
  change ∑ i, (atDepth (depth i) xs).length ≤ xs.length
  induction xs with
  | nil => simp [atDepth]
  | cons x xs ih =>
    have step i : (atDepth (depth i) (x::xs)).length =
        (if x.length = depth i then 1 else 0) + (atDepth (depth i) xs).length := by
      by_cases h : x.length = depth i <;> simp [atDepth,h,Nat.add_comm]
    have once : (∑ i, if x.length = depth i then 1 else 0 : ℕ) ≤ 1 := by
      rw [Finset.sum_boole]
      apply Finset.card_le_one.mpr
      intro i hi j hj
      exact inj ((Finset.mem_filter.mp hi).2.symm.trans (Finset.mem_filter.mp hj).2)
    simp_rw [step]
    rw [Finset.sum_add_distrib,List.length_cons]
    omega

open Classical in
theorem all_rounds (ref : Fin 25 → Reference a seed) :
    (𝔼 t : Table a seed, if ∃ i, Reconciles a seed A i base (ref i) t then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((reads (field a seed base t) A).length : ℝ)) + 25) *
        (8/(Params.v1Modulus:ℝ)^2) := by
  let loss (t : Table a seed) (i : Fin 25) : ℝ := if Reconciles a seed A i base (ref i) t then 1 else 0
  let cost (t : Table a seed) (i : Fin 25) : ℝ :=
    (atDepth (stageDepth a seed (CheckpointRound.slot i)) (reads (field a seed base t) A)).length
  calc
    _ ≤ 𝔼 t : Table a seed, ∑ i, loss t i := by
      apply expect_le_expect
      intro t _
      have pos i : 0 ≤ loss t i := by unfold loss; split <;> norm_num
      split
      · rename_i h
        obtain ⟨i,hi⟩ := h
        simpa [loss,hi] using Finset.single_le_sum (fun j _ => pos j) (Finset.mem_univ i)
      · exact Finset.sum_nonneg fun i _ => pos i
    _ = ∑ i, 𝔼 t, loss t i := by rw [expect_sum_comm]
    _ ≤ ∑ i, ((𝔼 t, cost t i)+1) * (8/(Params.v1Modulus:ℝ)^2) :=
      Finset.sum_le_sum fun i _ => adaptive a seed A i base (ref i)
    _ ≤ _ := by
      rw [← Finset.sum_mul,Finset.sum_add_distrib,← expect_sum_comm]
      apply mul_le_mul_of_nonneg_right _ (by positivity)
      simp only [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul,Nat.cast_ofNat,mul_one]
      apply add_le_add_left
      apply expect_le_expect
      intro t _
      unfold cost
      exact_mod_cast depth_reads a seed (reads (field a seed base t) A)

end ProtogaLattice.Exec.IVC.CheckpointRoundRoots
