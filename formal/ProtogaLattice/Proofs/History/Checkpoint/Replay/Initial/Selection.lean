import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Fork

/-! # Roots at the initial challenges selected by the original prover -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialSelection
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport HistoryAddressPrefixes HistoryFoldCollision CheckpointRoundCausal CheckpointInitialFork
  CheckpointPairValidity CheckpointNestedPair OracleComp Finset Fintype
open CheckpointFinalEntry (Words)
open CheckpointGamma (E)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
def Test : Point → Type
  | .alpha => (Fin 25 → Bool) → E
  | .beta => (Fin 6 → Bool) → E
  | .gamma => E × E × E

def Root : (pt : Point) → Test pt → Draw pt → Prop
  | .alpha,h,x => (∃ i, h i ≠ 0) ∧ evaluated h x = 0
  | .beta,h,x => (∃ i, h i ≠ 0) ∧ evaluated h x = 0
  | .gamma,z,x => (z.1 ≠ 0 ∨ z.2.1 ≠ 0 ∨ z.2.2 ≠ 0) ∧ z.1 + x (0 : Fin 1)*z.2.1 + (x (0 : Fin 1))^2*z.2.2 = 0

def units : Point → ℕ | .alpha => 25 | .beta => 6 | .gamma => 2

open Classical in
theorem roots (pt : Point) (z : Test pt) :
    (𝔼 x : Draw pt, if Root pt z x then (1:ℝ) else 0) ≤ (units pt : ℝ)/(Params.v1Modulus:ℝ)^2 := by
  have vector {n : ℕ} (h : (Fin (n+1) → Bool) → E) :
      (𝔼 x : Fin (n+1) → E, if (∃ j, h j ≠ 0) ∧ evaluated h x = 0 then (1:ℝ) else 0) ≤ ((n:ℝ)+1)/(Params.v1Modulus:ℝ)^2 := by
    by_cases ne : ∃ j, h j ≠ 0
    · simpa only [ne,true_and] using eval_bound h ne
    · simp only [ne,false_and,ite_false,Fintype.expect_const]; positivity
  cases pt with
  | alpha =>
    apply le_trans _ ((vector (n := 24) z).trans_eq (by norm_num [units]))
    apply expect_le_expect
    intro x _
    by_cases h : Root .alpha z x
    · rw [ite_eq_left h,ite_eq_left (show _ ∧ _ from h)]
    · rw [ite_eq_right h,ite_eq_right (show ¬ (_ ∧ _) from h)]
  | beta =>
    apply le_trans _ ((vector (n := 5) z).trans_eq (by norm_num [units]))
    apply expect_le_expect
    intro x _
    by_cases h : Root .beta z x
    · rw [ite_eq_left h,ite_eq_left (show _ ∧ _ from h)]
    · rw [ite_eq_right h,ite_eq_right (show ¬ (_ ∧ _) from h)]
  | gamma =>
    let e : Draw .gamma ≃ E := Equiv.funUnique (Fin 1) E
    let P := fun x : E => if (z.1 ≠ 0 ∨ z.2.1 ≠ 0 ∨ z.2.2 ≠ 0) ∧ z.1+x*z.2.1+x^2*z.2.2 = 0 then (1:ℝ) else 0
    apply le_trans (Fintype.expect_equiv e (fun x => if Root .gamma z x then (1:ℝ) else 0) P (fun x => by
      change (if Root .gamma z x then (1:ℝ) else 0) = P (x (0 : Fin 1))
      by_cases h : Root .gamma z x <;> simp only [P,Root] at h ⊢ <;> simp [h])).le
    by_cases ne : z.1 ≠ 0 ∨ z.2.1 ≠ 0 ∨ z.2.2 ≠ 0
    · simpa only [P,ne,true_and,units,Nat.cast_ofNat] using CheckpointPairValidity.gamma_bound z.1 z.2.1 z.2.2 ne
    · simp only [P,ne,false_and,ite_false,Fintype.expect_const,units]; positivity

variable (a : Application) (seed : List UInt8)
open Classical in
noncomputable def test (pt : Point) (H : Oracle) (f : File a seed) (uv : WitnessPair) : Test pt :=
  match pt with
  | .alpha => if ∃ i, freshRange a seed uv i ≠ 0 then freshRange a seed uv else freshCCS a seed f uv
  | .beta => running a seed f uv
  | .gamma =>
    let c := ch a seed H f
    (evaluated (freshRange a seed uv) c.α,evaluated (freshCCS a seed f uv) c.α,evaluated (running a seed f uv) c.βlo)

def Vanishes (pt : Point) (H : Oracle) (p : Pair a seed) := Root pt (test a seed pt H p.1.1 (witnesses a seed H p)) (draw a seed pt H p.1.1)

theorem initial_root (H : Oracle) (f : File a seed) (uv : WitnessPair)
    (sum : CheckpointTrueRound.start a seed H f = RoK.cubeSum
      (CheckpointTrueRound.target a seed (CheckpointTrueRound.lane a seed f uv.1 uv.2) H f))
    (wrong : (∃ i, freshRange a seed uv i ≠ 0) ∨ (∃ i, freshCCS a seed f uv i ≠ 0) ∨ ∃ i, running a seed f uv i ≠ 0) :
    ∃ pt, Root pt (test a seed pt H f uv) (draw a seed pt H f) := by
  let c := ch a seed H f
  let z := test a seed .gamma H f uv
  have eqn := (cube_sum_residual a seed H f uv).mp sum
  by_cases live : z.1 ≠ 0 ∨ z.2.1 ≠ 0 ∨ z.2.2 ≠ 0
  · exact ⟨.gamma,live,eqn⟩
  have z0 : z.1 = 0 := Classical.not_not.mp (fun h => live (Or.inl h))
  have z1 : z.2.1 = 0 := Classical.not_not.mp (fun h => live (Or.inr (Or.inl h)))
  have z2 : z.2.2 = 0 := Classical.not_not.mp (fun h => live (Or.inr (Or.inr h)))
  have chooseYes (h : ∃ i, freshRange a seed uv i ≠ 0) : test a seed .alpha H f uv = freshRange a seed uv := by
    unfold test
    exact ite_eq_left h
  have chooseNo (h : ¬ ∃ i, freshRange a seed uv i ≠ 0) : test a seed .alpha H f uv = freshCCS a seed f uv := by
    unfold test
    exact ite_eq_right h
  by_cases range : ∃ i, freshRange a seed uv i ≠ 0
  · refine ⟨.alpha,?_⟩
    rw [chooseYes range]
    exact ⟨range,z0⟩
  rcases wrong with impossible | ccs | run
  · exact (range impossible).elim
  · refine ⟨.alpha,?_⟩
    rw [chooseNo range]
    exact ⟨ccs,z1⟩
  · exact ⟨.beta,run,z2⟩

theorem split (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n)
    (p : Pair a seed) (got : evalWithAnswerFn (answer H) (reports a seed A n xs) = some p)
    (bad : ¬ p.1.1.Extracted (a.relation seed) (asOpening (witnesses a seed H p))) :
    CheckpointRingLoss.Collision a seed p ∨ CheckpointEndRead.WrongStart a seed H p ∨
      Vanishes a seed .alpha H p ∨ Vanishes a seed .beta H p ∨ Vanishes a seed .gamma H p := by
  rcases obstruction a seed H A n xs p got with col | opened | wrong
  · exact Or.inl col
  · exact (bad opened).elim
  right
  by_cases init : CheckpointEndRead.WrongStart a seed H p
  · exact Or.inl init
  right
  obtain ⟨pt,root⟩ := initial_root a seed H p.1.1 (witnesses a seed H p) (Classical.not_not.mp init) wrong
  cases pt with
  | alpha => exact Or.inl root
  | beta => exact Or.inr (Or.inl root)
  | gamma => exact Or.inr (Or.inr root)

theorem test_eq (pt : Point) (H G : Oracle) (f g : File a seed) (st : fileStatement a seed f = fileStatement a seed g)
    (outside : ∀ tr i, tr ≠ addr a seed pt f → H tr i = G tr i) (uv : WitnessPair) :
    test a seed pt H f uv = test a seed pt G g uv := by
  have eqFresh : f.fresh.2 = g.fresh.2 := congrArg (fun s => s.state) st
  have run : f.running = g.running := congrArg (fun s => s.acc) st
  have ccs : freshCCS a seed f uv = freshCCS a seed g uv := by funext i; simp only [freshCCS,eqFresh]
  have acc : running a seed f uv = running a seed g uv := by funext i; simp only [running,run]
  cases pt with
  | alpha => simp only [test,ccs]
  | beta => exact acc
  | gamma =>
    have atKey (p : Point) : addr a seed p f = addr a seed p g := by simp only [addr,st]
    have last (p : Point) : (addr a seed p f).getLast? = some p.request := by
      cases p <;> simp [addr,Point.ops]
    have earlier (p : Point) (ne : p.request ≠ Point.gamma.request) : draw a seed p H f = draw a seed p G g := by
      have different : addr a seed p f ≠ addr a seed .gamma f := fun h => ne (Option.some.inj ((last p).symm.trans ((congrArg List.getLast? h).trans (last .gamma))))
      rw [challenge,challenge,← atKey,outside _ _ different]
    have al : (ch a seed H f).α = (ch a seed G g).α := earlier .alpha (by decide +kernel)
    have be : (ch a seed H f).βlo = (ch a seed G g).βlo := earlier .beta (by decide +kernel)
    simp only [test,ccs,acc,al,be]
    rfl

open CheckpointTableRetry CheckpointEntryRetry
abbrev Key (pt : Point) := ↥(keys a seed pt)
abbrev Table (pt : Point) := Key a seed pt → Draw pt
def entry (pt : Point) (_ : Key a seed pt) (x : Draw pt) (n : ℕ) := (encodeRound x).take n
noncomputable def field (pt : Point) (base : Oracle) (t : Table a seed pt) := oracle _ base (entry a seed pt) t
def mask (pt : Point) (H : Oracle) (k : Key a seed pt) := replaceEntry k.val H (entry a seed pt k) 0
abbrev Reference (pt : Point) := Oracle → Key a seed pt → Test pt
variable (pt : Point) (A : Submitter a seed) (base : Oracle) (ref : Reference a seed pt)
def Returned (t : Table a seed pt) : Prop :=
  let H := field a seed pt base t
  ∃ r : Submission a seed, evalWithAnswerFn (answer H) (checked a seed A) = some r ∧
    ∃ k : Key a seed pt, addr a seed pt r.1 = k.val ∧ Root pt (ref (mask a seed pt H k) k) (draw a seed pt H r.1)

open Classical in
theorem adaptive :
    (𝔼 t : Table a seed pt, if Returned a seed pt A base ref t then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed pt, ((atDepth (stageDepth a seed pt.slot) (reads (field a seed pt base t) A)).length : ℝ)) + 1) *
        ((units pt:ℝ)/(Params.v1Modulus:ℝ)^2) := by
  let H := field a seed pt base
  let score (G Z : Oracle) (k : Key a seed pt) (x : Draw pt) : ℝ :=
    if picked a seed A pt.slot G k.val ∧ Root pt (ref Z k) x then 1 else 0
  let stat (t : Table a seed pt) (k : Key a seed pt) (x : Draw pt) := score (replaceEntry k.val (H t) (entry a seed pt k) x) (mask a seed pt (H t) k) k x
  have blind k x t u (eq : ∀ i, i ≠ k → t i = u i) : stat t k x = stat u k x := by
    have outside := CheckpointTableRetry.outside _ base (entry a seed pt) t u k eq
    exact congrArg₂ (fun G Z => score G Z k x) (outside x) (outside 0)
  have zero t k x (no : selected a seed A pt.slot k.val (H t) (entry a seed pt k) x = false) : stat t k x = 0 := by
    change picked a seed A pt.slot (replaceEntry k.val (H t) (entry a seed pt k) x) k.val = false at no
    simp [stat,score,no]
  have each t k : (𝔼 x, stat t k x) ≤ (units pt:ℝ)/(Params.v1Modulus:ℝ)^2 := by
    apply le_trans _ (roots pt (ref (mask a seed pt (H t) k) k))
    apply expect_le_expect; intro x _
    change (if _ ∧ Root pt _ x then (1:ℝ) else 0) ≤ _
    split
    · rename_i yes; rw [ite_eq_left yes.2]
    · split <;> norm_num
  apply le_trans _ (charge _ base (entry a seed pt) a seed A pt.slot stat (by positivity) blind zero each)
  apply expect_le_expect; intro t _
  have pos k : 0 ≤ stat t k (t k) := by unfold stat score; split <;> norm_num
  split
  · rename_i returned
    obtain ⟨r,ok,k,addrEq,root⟩ := returned
    have pick : picked a seed A pt.slot (H t) k.val = true := by simp [picked,H,ok,scheduled,addrEq]
    have val := challenge a seed pt (H t) r.1
    rw [addrEq] at val
    change _ = parse pt (CheckpointTableRetry.oracle _ base (entry a seed pt) t k.val _) at val
    simp only [CheckpointTableRetry.oracle,dite_eq_left k.property] at val
    have decoded := val.trans (CheckpointInitialFork.decoded pt (t k))
    have one : stat t k (t k) = 1 := by
      change score (replaceEntry k.val (H t) (entry a seed pt k) (t k)) _ _ _ = 1
      rw [show replaceEntry k.val (H t) (entry a seed pt k) (t k) = H t from stored _ base (entry a seed pt) t k]
      exact ite_eq_left ⟨pick,decoded ▸ root⟩
    exact one.symm.le.trans (Finset.single_le_sum (fun i _ => pos i) (mem_univ k))
  · exact Finset.sum_nonneg fun i _ => pos i

end ProtogaLattice.Exec.IVC.CheckpointInitialSelection
