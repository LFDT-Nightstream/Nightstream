import ProtogaLattice.Proofs.History.Checkpoint.Replay.Nested.Pair
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.TrueRound

/-! # Adaptive false sums for predecessor candidates from nested round and final retries -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairSum

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork HistoryFoldCollision OracleComp CheckpointNestedPair Finset Fintype RoK
open CheckpointGamma (E)
open CheckpointFinalEntry (Words)
open CheckpointRoundRoots (field mask Reconciles Key Reference)
open CheckpointTrueRound (lane target start)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n)
  (m : ℕ) (ys : Fin 25 → Retry.Tape E m)

noncomputable def polynomialRef (f₀ : File a seed) (j : Fin 25) : Reference a seed := fun Z k =>
  match reference a seed A n xs j m (ys j) Z k.val with
  | none => (f₀,0)
  | some (g,u,v) => (g,(honest (target a seed (lane a seed g u v) Z g)).msgs (CheckpointRoundCausal.ch a seed Z g).ρ j)

def Passed (H : Oracle) (p : Pair a seed) :=
  ∀ j : Fin 25, ∃ y r, (evalWithAnswerFn (answer H) (forkPairs a seed A n xs j m (ys j))).1 = some (p,y,r) ∧
    ¬ Break a seed H (replace H (CheckpointRound.addr a seed p.1.1 j) y) p r

def FalseClaim (H : Oracle) (p : Pair a seed) :=
  let uv := witnesses a seed H p
  let Q := target a seed (lane a seed p.1.1 uv.1 uv.2) H p.1.1
  let c := start a seed H p.1.1
  let ρ := (CheckpointRoundCausal.ch a seed H p.1.1).ρ
  c ≠ cubeSum Q ∧ reducedClaim c (CheckpointRoundCausal.polynomial a seed H p.1.1) ρ = MvPolynomial.eval ρ Q

theorem detects (base : Oracle) (t : Table a seed) (p : Pair a seed) (f₀ : File a seed)
    (pass : Passed a seed A n xs m ys (field a seed base t) p)
    (falseClaim : FalseClaim a seed (field a seed base t) p) :
    ∃ j, Reconciles a seed A j base (polynomialRef a seed A n xs m ys f₀ j) t := by
  classical
  let H := field a seed base t
  let f := p.1.1
  let uv := witnesses a seed H p
  let F := lane a seed f uv.1 uv.2
  let Q := target a seed F H f
  let ch := CheckpointRoundCausal.ch a seed H f
  have truth := sumcheck_complete (Q := Q) (CheckpointTrueRound.lane_degree a seed f uv.1 uv.2 _ _ _) ch.ρ
  obtain ⟨j,diff,eq⟩ := CheckpointTrueRound.crossing (CheckpointTrueRound.checks a seed H f) truth.1 falseClaim.1 (falseClaim.2.trans truth.2.symm)
  obtain ⟨y,r,hit,safe⟩ := pass j
  obtain ⟨st,addr,ref⟩ := (recovered a seed A n xs j m (ys j) H p r y hit).resolve_left safe
  have orig := (CheckpointReportFork.retained a seed Prod.fst (reports a seed A n xs) j H m (ys j) p r y hit).1
  have inner := ((validation a seed _ _ _ _).mp orig).1
  have got : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some p := by
    simpa only [reports,CheckpointFinalFork.pairReports,CheckpointForkStage.pairReports,evalWithAnswerFn_map] using inner
  have checkedRow := (CheckpointFinalFork.retained a seed id A H n xs p.1 p.2.2 p.2.1 got).1
  have checked' : evalWithAnswerFn (answer H) (checked a seed A) = some p.1 :=
    (returned a seed H A p.1).2 ⟨((validation a seed id A H p.1).1 checkedRow).1,
      (checked_row a seed H p.1).1 ((validation a seed id A H p.1).1 checkedRow).2⟩
  let k : Key a seed := ⟨_,CheckpointRound.covers a seed H A p.1 checked' j⟩
  let Z := mask a seed base t k
  let g := r.1.1
  have spec : reference a seed A n xs j m (ys j) Z k.val = some (g,uv) := ref
  have prior := CheckpointRound.prior a seed H Z f g j addr.symm (fun tr len ne => by
    simp [Z,mask,replace,CheckpointEntryRetry.replaceEntry,k,H,f,ne])
  have msg : (honest Q).msgs ch.ρ j = (honest Q).msgs (CheckpointRoundCausal.ch a seed Z g).ρ j := by
    apply congrArg ((honest Q) j)
    funext i
    exact prior ⟨i.val,by omega⟩ i.isLt
  have run : f.running = g.running := congrArg (fun x => x.acc) st
  have pub : f.fresh.2 = g.fresh.2 := congrArg (fun x => x.state) st
  have fam : F = lane a seed g uv.1 uv.2 := by simp only [F,lane,run,pub]
  obtain ⟨alpha,beta,gamma⟩ := CheckpointRoundCausal.early a seed H f g j 0 st
  have targetEq : Q = target a seed (lane a seed g uv.1 uv.2) Z g := by
    change F _ _ _ = _
    rw [fam,alpha,beta,gamma]
    rfl
  have value := msg.trans (congrArg (fun P => (honest P).msgs (CheckpointRoundCausal.ch a seed Z g).ρ j) targetEq)
  refine ⟨j,p.1,checked',k,rfl,?_⟩
  have chosen : polynomialRef a seed A n xs m ys f₀ j (mask a seed base t k) k =
      (g,(honest (target a seed (lane a seed g uv.1 uv.2) Z g)).msgs (CheckpointRoundCausal.ch a seed Z g).ρ j) := by
    change polynomialRef a seed A n xs m ys f₀ j Z k = _
    simp only [polynomialRef,spec]
  rw [chosen]
  exact ⟨addr,st,value ▸ (truth.1 j).1,value ▸ diff,value ▸ eq⟩

open Classical in
theorem bound (base : Oracle) :
    (𝔼 t : Table a seed, if ∃ p, Passed a seed A n xs m ys (field a seed base t) p ∧ FalseClaim a seed (field a seed base t) p then (1:ℝ) else 0) ≤
      ((𝔼 t : Table a seed, ((reads (field a seed base t) A).length : ℝ)) + 25) * (8/(Params.v1Modulus:ℝ)^2) := by
  by_cases h : Nonempty (File a seed)
  · apply le_trans _ (CheckpointRoundRoots.all_rounds a seed A base (polynomialRef a seed A n xs m ys h.some))
    apply expect_le_expect
    intro t _
    split
    · rename_i e
      obtain ⟨p,pass,bad⟩ := e
      rw [ite_eq_left (detects a seed A n xs m ys base t p h.some pass bad)]
    · split <;> norm_num
  · have no (t : Table a seed) : ¬ ∃ p, Passed a seed A n xs m ys (field a seed base t) p ∧ FalseClaim a seed (field a seed base t) p :=
      fun ⟨p,_⟩ => h ⟨p.1.1⟩
    simp only [no,ite_false,Fintype.expect_const]
    apply mul_nonneg _ (by positivity)
    exact add_nonneg (expect_nonneg fun _ _ => Nat.cast_nonneg _) (by positivity)

end ProtogaLattice.Exec.IVC.CheckpointPairSum
