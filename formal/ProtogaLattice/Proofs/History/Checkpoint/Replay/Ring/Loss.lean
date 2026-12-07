import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Causal

/-! # Charging nonzero recovered ring rows to the two adaptive fold retries -/

namespace ProtogaLattice.Exec.IVC.CheckpointRingLoss
open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission HistoryJointOracle CheckpointSupport
  CheckpointRingFork CheckpointRingCausal CheckpointNestedPair CheckpointPairLoss OracleComp Finset Fintype
open CheckpointReportFork (submit validate validation)
open CheckpointFinalEntry (Words)
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open scoped BigOperators

variable (a : Application) (seed : List UInt8) (pt : Point) (A : Submitter a seed) (n : ℕ) (xs : Tape Words n) (m : ℕ)
def BreakFound (H : Oracle) (ys : Tape Words m) :=
  ∃ p y r, (evalWithAnswerFn (answer H) (program a seed pt A n xs m ys)).1 = some (p,y,r) ∧
    Break a seed H (CheckpointRingCausal.replace a seed pt H (addr a seed pt p.1.1) y) p r

theorem account (base : Oracle) (t : Table a seed pt) (ys : Tape Words m) :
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
  (𝔼 t : Table a seed pt, 𝔼 ys : Tape Words m, mass (BreakFound a seed pt A n xs m (H t) ys)) +
    cost a seed pt base A * ((1+1/2^171)/5^64) +
    cost a seed pt base P * CheckpointFinalFork.loss m

theorem charged (base : Oracle) :
    let H := field a seed pt base
    let P := submit a seed Prod.fst (reports a seed A n xs)
    ((𝔼 t : Table a seed pt, CheckpointJointSum.reported a seed A n xs (Vanishes a seed pt) (H t)) ≤ loss a seed pt A n xs m base) ∧
      (𝔼 t : Table a seed pt, 𝔼 ys : Tape Words m, ((evalWithAnswerFn (answer (H t)) (program a seed pt A n xs m ys)).2 : ℝ)) ≤ cost a seed pt base P := by
  intro H P
  exact charge_fork a seed A n xs m base (stage a seed pt) ((1+1/2^171)/5^64) _ (by positivity)
    CheckpointFinalEntry.atom (fun t => ∃ p, original a seed A n xs (H t) = some p ∧ Vanishes a seed pt (H t) p)
    (fun t ys => BreakFound a seed pt A n xs m (H t) ys)
    (fun t ys => Returned a seed pt A base (comparison a seed pt A n xs m ys) t)
    (fun ys => adaptive a seed pt A base (comparison a seed pt A n xs m ys)) (account a seed pt A n xs m base)

theorem commute (base : Oracle) (s : Table a seed .sigma) (t : Table a seed .alpha) :
    field a seed .alpha (field a seed .sigma base s) t = field a seed .sigma (field a seed .alpha base t) s := by
  funext tr i
  by_cases mem : tr ∈ keys a seed .sigma
  · have no := Finset.disjoint_left.mp (disjoint a seed) mem
    simp [field,CheckpointTableRetry.oracle,mem,no]
  · simp [field,CheckpointTableRetry.oracle,mem]

noncomputable def mean (base : Oracle) (stat : Oracle → ℝ) :=
  𝔼 s : Table a seed .sigma, 𝔼 t : Table a seed .alpha, stat (field a seed .alpha (field a seed .sigma base s) t)

theorem swapped (base : Oracle) (stat : Oracle → ℝ) :
    mean a seed base stat = 𝔼 t : Table a seed .alpha, 𝔼 s : Table a seed .sigma,
      stat (field a seed .sigma (field a seed .alpha base t) s) := by
  unfold mean
  simp_rw [commute]
  exact expect_comm _ _ _

def Collision (p : Pair a seed) := CheckpointTerminalRows.DigestCollision a seed p.1.1 p.2.2.1

noncomputable def total (base : Oracle) (mSigma mAlpha : ℕ) :=
  mean a seed base (CheckpointJointSum.reported a seed A n xs (fun _ => Collision a seed)) +
  (𝔼 t : Table a seed .alpha, loss a seed .sigma A n xs mSigma (field a seed .alpha base t)) +
  (𝔼 s : Table a seed .sigma, loss a seed .alpha A n xs mAlpha (field a seed .sigma base s))

attribute [local irreducible] CheckpointJointSum.reported field loss

theorem rows (base : Oracle) (mSigma mAlpha : ℕ) :
    mean a seed base (CheckpointJointSum.reported a seed A n xs (CheckpointJointSum.NonzeroRow a seed)) ≤
      total a seed A n xs base mSigma mAlpha := by
  let stat := CheckpointJointSum.reported a seed A n xs
  let digest := fun (_ : Oracle) => Collision a seed
  have point (H : Oracle) : stat (CheckpointJointSum.NonzeroRow a seed) H ≤ stat digest H +
      stat (Vanishes a seed .sigma) H + stat (Vanishes a seed .alpha) H := by
    let P := fun p => Collision a seed p ∨ Vanishes a seed .sigma H p
    have one := CheckpointEndRead.mass_split (original a seed A n xs H) (CheckpointJointSum.NonzeroRow a seed H) P (Vanishes a seed .alpha H)
      (fun p h bad => or_assoc.mpr (dichotomy a seed H A n xs p h bad))
    have two := CheckpointEndRead.mass_split (original a seed A n xs H) P (Collision a seed) (Vanishes a seed .sigma H) (fun _ _ h => h)
    simp only [stat,digest,CheckpointJointSum.reported]
    exact one.trans (add_le_add_left two _)
  have bound := expect_le_expect (s := univ) fun (s : Table a seed .sigma) _ => expect_le_expect (s := univ) fun (t : Table a seed .alpha) _ =>
    point (field a seed .alpha (field a seed .sigma base s) t)
  simp only [expect_add_distrib] at bound
  apply bound.trans
  unfold total
  apply add_le_add (add_le_add le_rfl _) _
  · change mean a seed base (stat (Vanishes a seed .sigma)) ≤ _
    rw [swapped]
    exact expect_le_expect (fun t _ => (charged a seed .sigma A n xs mSigma (field a seed .alpha base t)).1)
  · exact expect_le_expect (fun s _ => (charged a seed .alpha A n xs mAlpha (field a seed .sigma base s)).1)

end ProtogaLattice.Exec.IVC.CheckpointRingLoss
