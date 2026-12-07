import ProtogaLattice.Proofs.History.Checkpoint.Replay.ThirdPath.Path
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Retry.Density
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.PathIndex

/-! # First-accepting third-path retries on finite random tapes -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile.Retry

open Finset Fintype
open scoped BigOperators
variable {α : Type} [Fintype α] [Nonempty α]

def Tape (α : Type) : ℕ → Type
  | 0 => Unit
  | n+1 => α × Tape α n

instance finiteTapes : (n : ℕ) → Fintype (Tape α n)
  | 0 => inferInstanceAs (Fintype Unit)
  | n+1 => letI := finiteTapes n; inferInstanceAs (Fintype (α × Tape α n))

instance inhabitedTapes : (n : ℕ) → Nonempty (Tape α n)
  | 0 => ⟨()⟩
  | n+1 => letI := inhabitedTapes n; inferInstanceAs (Nonempty (α × Tape α n))

variable (accept bad : α → Bool)

def search : (n : ℕ) → Tape α n → Option α × ℕ
  | 0, _ => (none,0)
  | n+1, (x,xs) => if accept x then (some x,1) else
      let (out,calls) := search n xs
      (out,calls+1)

def miss : Option α → ℝ
  | none => 1
  | some x => if bad x then 1 else 0

noncomputable def rejects : ℝ := 𝔼 x, if accept x then (0 : ℝ) else 1

noncomputable def badMass : ℝ := 𝔼 x, if accept x then miss bad (some x) else 0

def calls (r : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => 1 + r * calls r n

omit [Nonempty α] in
theorem mean_step {n : ℕ} (stat : Tape α (n+1) → ℝ) :
    (𝔼 xs, stat xs) = 𝔼 x : α, 𝔼 tail : Tape α n, stat (x,tail) := by
  change (𝔼 xs : α × Tape α n, stat xs) = _
  exact (congrArg (fun S : Finset (α × Tape α n) => S.expect (fun x => stat x)) univ_product_univ.symm).trans
    (expect_product univ univ (fun x => stat x))

theorem failure (n : ℕ) :
    (𝔼 xs, miss bad (search accept n xs).1) =
      (rejects accept)^n + badMass accept bad * calls (rejects accept) n := by
  induction n with
  | zero => simp [search,miss,calls]
  | succ n ih =>
    rw [mean_step]
    have split (x : α) : (𝔼 tail : Tape α n, miss bad (search accept (n+1) (x,tail)).1) =
        (if accept x then miss bad (some x) else 0) +
          (if accept x then (0:ℝ) else 1) * (𝔼 tail, miss bad (search accept n tail).1) := by
      cases hx : accept x <;> simp [search,hx]
    simp_rw [split]
    rw [expect_add_distrib,← expect_mul,ih]
    change _ + rejects accept * _ = _
    simp only [calls,pow_succ]
    unfold badMass
    ring

theorem cost (n : ℕ) :
    (𝔼 xs, ((search accept n xs).2 : ℝ)) = calls (rejects accept) n := by
  induction n with
  | zero => simp [search,calls]
  | succ n ih =>
    rw [mean_step]
    have split (x : α) : (𝔼 tail : Tape α n, ((search accept (n+1) (x,tail)).2 : ℝ)) =
        1 + (if accept x then (0:ℝ) else 1) * (𝔼 tail, ((search accept n tail).2 : ℝ)) := by
      cases hx : accept x <;> simp [search,hx,expect_add_distrib,add_comm]
    simp_rw [split]
    rw [expect_add_distrib,← expect_mul,ih]
    simp [calls,rejects]

open HistoryFoldFork Protocols.IVC InteractiveGame
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths PathIndex.unrank
set_option maxRecDepth 6000

variable (a : Application) (seed : List UInt8) (f : File a seed) (l r : Leaf) (pr : Strategy)

abbrev Bits (slack : ℕ) := Fin (sampleWidth paths.card slack) → Bool

noncomputable def draw (slack : ℕ) (bits : Bits slack) : ↥paths :=
  sampleSet paths_nonempty PathIndex.unrank slack bits

open Classical in
noncomputable def acceptsPath (y : ↥paths) : Bool := decide (foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y.val)

open Classical in
noncomputable def badPath (y : ↥paths) : Bool :=
  decide (¬ f.Extracted (a.relation seed) (thirdAnswer l r (y.val.2.2.2,Protocols.stepOut1 pr y.val)))

theorem sampled_bad (slack : ℕ) :
    badMass (acceptsPath a seed f pr ∘ draw slack) (badPath a seed f l r pr ∘ draw slack) ≤
      (missRate a seed f l r pr : ℝ) + 1/2^slack := by
  classical
  let p (y : Path) := foldChecks seed ⟨a,f.folds,f.running,f.fresh⟩ pr y ∧
    ¬ f.Extracted (a.relation seed) (thirdAnswer l r (y.2.2.2,Protocols.stepOut1 pr y))
  let test (y : ↥paths) : ℝ := if p y.val then 1 else 0
  have hb := sampleSet_bias paths_nonempty PathIndex.unrank slack test
    (fun y => by dsimp [test]; split <;> norm_num) (fun y => by dsimp [test]; split <;> norm_num)
  have raw : badMass (acceptsPath a seed f pr ∘ draw slack) (badPath a seed f l r pr ∘ draw slack) =
      𝔼 bits, test (draw slack bits) := by
    unfold badMass
    apply expect_congr rfl
    intro y _
    simp only [acceptsPath,badPath,Function.comp_apply,miss,decide_eq_true_eq,test,p,ite_and]
  have uniform : (𝔼 y, test y) = (missRate a seed f l r pr : ℝ) := by
    rw [Fintype.expect_eq_sum_div_card]
    simp only [test,sum_boole,Fintype.card_coe,missRate,Rat.cast_div,Rat.cast_natCast,p]
    exact congrArg (fun n : ℕ => (n : ℝ) / paths.card) (RetryBlocks.selected_card paths p)
  change |(𝔼 bits, test (draw slack bits)) - (𝔼 y, test y)| ≤ _ at hb
  rw [raw,← uniform]
  linarith [(abs_le.mp hb).2]

theorem calls_nonneg {r : ℝ} (hr : 0 ≤ r) (n : ℕ) : 0 ≤ calls r n := by
  induction n with
  | zero => rfl
  | succ n ih => exact add_nonneg zero_le_one (mul_nonneg hr ih)

theorem calls_times_success (r : ℝ) (n : ℕ) : calls r n * (1-r) = 1-r^n := by
  induction n with
  | zero => simp [calls]
  | succ n ih =>
    rw [calls,pow_succ,add_mul,one_mul,mul_assoc,ih]
    ring

theorem retry_bound (slack n : ℕ) :
    let A := acceptsPath a seed f pr ∘ draw slack
    let B := badPath a seed f l r pr ∘ draw slack
    let ρ := rejects A
    let work := calls ρ n
    (𝔼 xs, miss B (search A n xs).1) ≤ ρ^n + ((missRate a seed f l r pr : ℝ) + 1/2^slack) * work ∧
      (𝔼 xs, ((search A n xs).2 : ℝ)) = work := by
  intro A B ρ work
  refine ⟨?_,cost A n⟩
  rw [failure]
  apply add_le_add_right
  apply mul_le_mul_of_nonneg_right (sampled_bad a seed f l r pr slack)
  apply calls_nonneg
  exact expect_nonneg fun _ _ => by split <;> norm_num

open OracleComp HistoryCheckpointGame
open scoped ENNReal
attribute [local instance] measure

noncomputable def ready (k : ℕ) (out : Option (Trace a seed k × Trace a seed k)) : Prop :=
  ∃ t u f g l r, out = some (t,u) ∧ readLeaf a seed k t = some (f,l) ∧ readLeaf a seed k u = some (g,r) ∧
    ((f.running ≠ g.running ∧ (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running) ∨
     ∀ (pr : Strategy) (slack n : ℕ),
       let A := acceptsPath a seed f pr ∘ draw slack
       let B := badPath a seed f l r pr ∘ draw slack
       let ρ := rejects A
       let work := calls ρ n
       (𝔼 xs, miss B (search A n xs).1) ≤ ρ^n + (3/(5^64) + 236/(Params.v1Modulus : ℝ)^2 + 1/2^slack) * work ∧
         (𝔼 xs, ((search A n xs).2 : ℝ)) = work)

theorem ready_of_third (k : ℕ) (out : Option (Trace a seed k × Trace a seed k)) (good : thirdReady a seed k out) :
    ready a seed k out := by
  obtain ⟨t,u,f,g,l,r,ret,left,right,collision | small⟩ := good
  · exact ⟨t,u,f,g,l,r,ret,left,right,Or.inl collision⟩
  refine ⟨t,u,f,g,l,r,ret,left,right,Or.inr ?_⟩
  intro pr slack n
  obtain ⟨loss,work⟩ := retry_bound a seed f l r pr slack n
  refine ⟨loss.trans (add_le_add_right (mul_le_mul_of_nonneg_right (add_le_add_left ?_ _) ?_) _),work⟩
  · simpa only [Rat.cast_add,Rat.cast_div,Rat.cast_pow,Rat.cast_natCast,Rat.cast_ofNat] using
      (Rat.cast_le (K := ℝ)).mpr (small pr)
  · apply calls_nonneg
    exact expect_nonneg fun _ _ => by split <;> norm_num

theorem reduction (k : ℕ) (submit : OracleComp Source (Option (Submission a seed))) :
    let driver := run a seed k submit
    let p := mass a seed k driver
    p * (p / (k+1 : ℕ) - ((5^64 : ℕ) : ℝ≥0∞)⁻¹) ≤
      Pr{let out ← experiment a seed k driver}[ready a seed k out] := by
  refine (third_reduction a seed k submit).trans (prEvent_mono_of_support _ _ _ ?_)
  intro out _ good
  exact ready_of_third a seed k out good

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile.Retry
