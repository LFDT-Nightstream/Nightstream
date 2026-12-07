import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Selection

/-! # Retry losses for the three initial field challenges on interpolated witnesses -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialRetry
open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission HistoryJointOracle CheckpointSupport
  CheckpointInitialFork CheckpointInitialSelection CheckpointNestedPair CheckpointPairLoss OracleComp Finset Fintype
open CheckpointReportFork (submit validate validation)
open HistoryAdaptiveFork.ChosenFile (Submission)
open CheckpointFinalEntry (Words)
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open scoped BigOperators
def inactive : (pt : Point) → Test pt | .alpha => fun _ => 0 | .beta => fun _ => 0 | .gamma => (0,0,0)

variable (a : Application) (seed : List UInt8)
variable (pt : Point) (A : Submitter a seed) (n : ℕ) (xs : Tape Words n) (m : ℕ) (ys : Tape (Draw pt) m)
noncomputable abbrev program := CheckpointForkStage.fork a seed Prod.fst (reports a seed A n xs) (stage a seed pt) m ys
noncomputable abbrev replace := CheckpointForkStage.replace a seed (stage a seed pt)
noncomputable def comparison (Z : Oracle) (k : Key a seed pt) :=
  let out := CheckpointBlindRetry.Stage.attempts a seed Prod.fst (reports a seed A n xs) (stage a seed pt) Z k.val m ys
  match out.1 with
  | none => inactive pt
  | some (y,r) => test a seed pt Z r.1.1 (witnesses a seed (replace a seed pt Z k.val y) r)

theorem detect (base : Oracle) (t : Table a seed pt) (p r : Pair a seed) (y : Draw pt)
    (hit : (evalWithAnswerFn (answer (field a seed pt base t)) (program a seed pt A n xs m ys)).1 = some (p,y,r))
    (bad : Vanishes a seed pt (field a seed pt base t) p) :
    let H := field a seed pt base t
    Break a seed H (replace a seed pt H (addr a seed pt p.1.1) y) p r ∨
      Returned a seed pt A base (comparison a seed pt A n xs m ys) t := by
  intro H
  let k0 := addr a seed pt p.1.1
  let G := replace a seed pt H k0 y
  obtain ⟨orig,alt,key,_⟩ := CheckpointForkStage.retained a seed Prod.fst (reports a seed A n xs) (stage a seed pt) H m ys p r y hit
  change addr a seed pt r.1.1 = k0 at key
  have original := ((validation a seed _ _ _ _).mp orig).1
  have alternate := ((validation a seed _ _ _ _).mp alt).1
  have returned := CheckpointNestedPair.original_return a seed A n xs H p original
  let k : Key a seed pt := ⟨k0,covers a seed pt H A p.1 returned⟩
  let Z := mask a seed pt H k
  have gamma := same_gamma a seed pt r.1.1 p.1.1 key
  rcases agreement_at_gamma a seed A n xs H G p r original alternate gamma with br | ⟨st,ws⟩
  · exact Or.inl br
  right
  refine ⟨p.1,returned,k,rfl,?_⟩
  have blind := (CheckpointBlindRetry.Stage.retained a seed Prod.fst (reports a seed A n xs) (stage a seed pt) 0 H m ys p r y hit).1
  change (CheckpointBlindRetry.Stage.attempts a seed Prod.fst (reports a seed A n xs) (stage a seed pt) Z k.val m ys).1 = some (y,r) at blind
  have cancel : replace a seed pt Z k.val y = G := by
    funext tr i
    by_cases h : tr = k.val <;> simp [replace,Z,mask,CheckpointForkStage.replace,CheckpointEntryRetry.replaceEntry,G,k,h,k0]
  have eq := test_eq a seed pt H Z p.1.1 r.1.1 st
    (fun tr i ne => by simp [Z,mask,CheckpointEntryRetry.replaceEntry,k,k0,ne]) (witnesses a seed H p)
  have same : comparison a seed pt A n xs m ys Z k = test a seed pt H p.1.1 (witnesses a seed H p) := by
    simp only [comparison,blind,cancel,ws]
    exact eq.symm
  rw [same]
  exact bad

theorem atom (pt : Point) (x : Draw pt) : (𝔼 y : Draw pt, if y = x then (1:ℝ) else 0) = 1/(Fintype.card (Draw pt):ℝ) := by
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole]
  simp only [Finset.filter_eq',Finset.mem_univ,ite_true,Finset.card_singleton,Nat.cast_one]

noncomputable def retryLoss (pt : Point) (m : ℕ) := 1/((m:ℝ)+1)+1/(Fintype.card (Draw pt):ℝ)

variable (a : Application) (seed : List UInt8) (pt : Point) (A : Submitter a seed) (n : ℕ) (xs : Tape Words n) (m : ℕ)
def BreakFound (H : Oracle) (ys : Tape (Draw pt) m) :=
  ∃ p y r, (evalWithAnswerFn (answer H) (program a seed pt A n xs m ys)).1 = some (p,y,r) ∧
    Break a seed H (replace a seed pt H (addr a seed pt p.1.1) y) p r

theorem account (base : Oracle) (t : Table a seed pt) (ys : Tape (Draw pt) m) :
    let H := field a seed pt base t
    let orig := original a seed A n xs H
    let out := (evalWithAnswerFn (answer H) (program a seed pt A n xs m ys)).1
    mass (∃ p, orig = some p ∧ Vanishes a seed pt H p) ≤
      mass (BreakFound a seed pt A n xs m H ys) + mass (Returned a seed pt A base (comparison a seed pt A n xs m ys) t) +
        (mass orig.isSome - mass out.isSome) := by
  exact account_fork a seed A n xs m (stage a seed pt) ys (field a seed pt base t)
    (Vanishes a seed pt _) _ _ (fun p y r => detect a seed pt A n xs m ys base t p r y)

noncomputable def cost (base : Oracle) (P : Submitter a seed) :=
  (𝔼 t : Table a seed pt, ((atDepth (stageDepth a seed pt.slot) (reads (field a seed pt base t) P)).length : ℝ))+1

noncomputable def loss (base : Oracle) :=
  let H := field a seed pt base
  let P := submit a seed Prod.fst (reports a seed A n xs)
  (𝔼 t : Table a seed pt, 𝔼 ys : Tape (Draw pt) m, mass (BreakFound a seed pt A n xs m (H t) ys)) +
    cost a seed pt base A * ((units pt:ℝ)/(Params.v1Modulus:ℝ)^2) +
    cost a seed pt base P * retryLoss pt m

theorem charged (base : Oracle) :
    let H := field a seed pt base
    let P := submit a seed Prod.fst (reports a seed A n xs)
    ((𝔼 t : Table a seed pt, CheckpointJointSum.reported a seed A n xs (Vanishes a seed pt) (H t)) ≤ loss a seed pt A n xs m base) ∧
      (𝔼 t : Table a seed pt, 𝔼 ys : Tape (Draw pt) m, ((evalWithAnswerFn (answer (H t)) (program a seed pt A n xs m ys)).2 : ℝ)) ≤ cost a seed pt base P := by
  intro H P
  exact charge_fork a seed A n xs m base (stage a seed pt) (1/(Fintype.card (Draw pt):ℝ)) _ (by positivity)
    (fun x => (atom pt x).le) (fun t => ∃ p, original a seed A n xs (H t) = some p ∧ Vanishes a seed pt (H t) p)
    (fun t ys => BreakFound a seed pt A n xs m (H t) ys)
    (fun t ys => Returned a seed pt A base (comparison a seed pt A n xs m ys) t)
    (fun ys => adaptive a seed pt A base (comparison a seed pt A n xs m ys)) (account a seed pt A n xs m base)

end ProtogaLattice.Exec.IVC.CheckpointInitialRetry
