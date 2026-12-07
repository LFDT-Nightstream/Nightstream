import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Retry
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Nested.Block

/-! # Finite random-tape retries on one permutation profile -/

namespace ProtogaLattice.Exec.IVC.CheckpointProfileTrial
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullRetry CheckpointPathProbe
  CheckpointBlockSampling CheckpointSampledWork CheckpointNestedBlock Finset Fintype
open scoped BigOperators
variable {P K T B V : Type} (e : P ≃ K × T) (read : P → Option V) (bad : P × V → T → Bool)

def probe (k : K) (t : T) : Option (P × V) :=
  let p := e.symm (k,t)
  (read p).map fun v => (p,v)

variable (sample : B → T) (n : ℕ)

def run (p : P) (bits : Retry.Tape B n) : Option (V × P × V) × ℕ :=
  match read p with
  | none => (none,0)
  | some v =>
    let search := firstValue (probe e read (e p).1) n (mapTape sample n bits)
    ((search.1.filter (fun alt => !(bad alt (e p).2))).map (fun alt => (v,alt)),search.2)

theorem result (p q : P) (v w : V) (bits : Retry.Tape B n)
    (hit : (run e read bad sample n p bits).1 = some (v,q,w)) :
    read p = some v ∧ read q = some w ∧ bad (q,w) (e p).2 = false := by
  cases got : read p with
  | none => simp [run,got] at hit
  | some orig =>
    simp only [run,got,Option.map_eq_some_iff,Option.filter_eq_some_iff] at hit
    obtain ⟨alt,⟨chosen,good⟩,eq⟩ := hit
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    obtain ⟨y,hy⟩ := found _ chosen
    obtain ⟨w,ok,eq⟩ := Option.map_eq_some_iff.mp hy
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    exact ⟨rfl,ok,by simpa using good⟩

variable [Fintype T] [Nonempty T] [Fintype B] [Nonempty B]
variable (slack : ℕ) (law : ∀ test : T → ℝ, (∀ t, 0 ≤ test t) → (∀ t, test t ≤ 1) →
    |(𝔼 b, test (sample b)) - (𝔼 t, test t)| ≤ 1/2^slack)

include law in
theorem sampled_loss (check : T → Option V) (fail : V → T → Bool) (δ : ℝ) (δpos : 0 ≤ δ)
    (small : ∀ v, (∃ y, check y = some v) → (𝔼 t, flag (fail v t)) ≤ δ) :
    (𝔼 old, 𝔼 bits, flag (CheckpointFullRetry.missed (check old) fail old (firstValue check n (mapTape sample n bits)).1)) ≤
      1/((n:ℝ)+1)+n*(1/2^slack)+δ := by
  let score (old : T) (ys : Retry.Tape T n) := flag (CheckpointFullRetry.missed (check old) fail old (firstValue check n ys).1)
  have comparison := expect_le_expect (s := univ) fun old _ => (abs_le.mp
    (sample_retries sample (1/2^slack) law n (score old) (fun _ => flag_lo _) (fun _ => flag_hi _))).2
  rw [expect_sub_distrib,Fintype.expect_const] at comparison
  have ideal := ideal_loss check fail n δ δpos small
  change (𝔼 old, 𝔼 ys, score old ys) ≤ _ at ideal
  change (𝔼 old, 𝔼 bits, score old (mapTape sample n bits)) ≤ _
  linarith only [comparison,ideal]

omit [Fintype T] [Nonempty T] [Fintype B] [Nonempty B] in
theorem at_profile (k : K) (t : T) (bits : Retry.Tape B n) :
    win (read (e.symm (k,t))) - win (run e read bad sample n (e.symm (k,t)) bits).1 =
      flag (CheckpointFullRetry.missed (probe e read k t) bad t (firstValue (probe e read k) n (mapTape sample n bits)).1) := by
  unfold run
  rw [e.apply_symm_apply]
  cases first : read (e.symm (k,t)) with
  | none => simp [probe,first,CheckpointFullRetry.missed,flag,win]
  | some v =>
    cases next : (firstValue (probe e read k) n (mapTape sample n bits)).1 with
    | none => simp [next,probe,first,CheckpointFullRetry.missed,flag,win]
    | some alt => cases rejected : bad alt t <;> simp [next,probe,first,CheckpointFullRetry.missed,flag,win,rejected,Option.filter]

variable [Fintype P] [Fintype K] [Nonempty K]
include law in
theorem fixed_rate (δ : ℝ) (δpos : 0 ≤ δ)
    (small : ∀ p v, read p = some v → (𝔼 t, flag (bad (p,v) t)) ≤ δ) :
    (𝔼 p, win (read p)) - (𝔼 p, 𝔼 bits, win (run e read bad sample n p bits).1) ≤
      1/((n:ℝ)+1)+n*(1/2^slack)+δ := by
  let stat (p : P) := 𝔼 bits, (win (read p) - win (run e read bad sample n p bits).1)
  have eqn : (𝔼 p, stat p) = (𝔼 k, 𝔼 t, stat (e.symm (k,t))) := by
    rw [Fintype.expect_equiv e stat (fun z => stat (e.symm z)) (fun p => congrArg stat (e.symm_apply_apply p).symm),
      ←univ_product_univ,expect_product]
  have bound (k : K) : (𝔼 t, stat (e.symm (k,t))) ≤ 1/((n:ℝ)+1)+n*(1/2^slack)+δ := by
    simp only [stat,at_profile]
    apply sampled_loss sample n slack law _ _ δ δpos
    intro alt hit
    obtain ⟨t,ht⟩ := hit
    obtain ⟨v,got,eq⟩ := Option.map_eq_some_iff.mp ht
    subst alt
    exact small _ _ got
  have all := expect_le univ_nonempty fun k _ => bound k
  rw [←eqn] at all
  simpa only [stat,expect_sub_distrib,Fintype.expect_const] using all

include law in
theorem fixed_work :
    (𝔼 p, 𝔼 bits, ((run e read bad sample n p bits).2 : ℝ)) ≤ 1+workBias n slack := by
  let stat p := 𝔼 bits, ((run e read bad sample n p bits).2 : ℝ)
  change (𝔼 p, stat p) ≤ _
  rw [Fintype.expect_equiv e stat (fun z => stat (e.symm z)) (fun p => congrArg stat (e.symm_apply_apply p).symm),
    ←univ_product_univ,expect_product]
  apply expect_le univ_nonempty
  intro k _
  have per (t : T) (bits : Retry.Tape B n) :
      ((run e read bad sample n (e.symm (k,t)) bits).2 : ℝ) =
        flag (probe e read k t).isSome * ((firstValue (probe e read k) n (mapTape sample n bits)).2 : ℝ) := by
    unfold run
    rw [e.apply_symm_apply]
    cases got : read (e.symm (k,t)) <;> simp [probe,got,flag]
  simp only [stat,per]
  exact calls_at_ref sample slack n (probe e read k) law

end ProtogaLattice.Exec.IVC.CheckpointProfileTrial
