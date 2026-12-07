import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Output
import ProtogaLattice.Proofs.History.Checkpoint.Sampling.Work

/-! # Finite-bit retries with a bad set selected by the alternative report -/

namespace ProtogaLattice.Exec.IVC.CheckpointFullRetry
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput CheckpointPathProbe CheckpointBlockSampling
  CheckpointSampledWork Finset Fintype
open scoped BigOperators
variable {T V : Type}

def flag (b : Bool) : ℝ := if b then 1 else 0

theorem flag_lo (b : Bool) : 0 ≤ flag b := by cases b <;> norm_num [flag]
theorem flag_hi (b : Bool) : flag b ≤ 1 := by cases b <;> norm_num [flag]

theorem stats (probe : T → Option V) (n : ℕ) (ys : Retry.Tape T n) :
    (firstValue probe n ys).1.isNone = (Retry.search (fun y => (probe y).isSome) n ys).1.isNone ∧
      (firstValue probe n ys).2 = (Retry.search (fun y => (probe y).isSome) n ys).2 := by
  induction n with
  | zero => exact ⟨rfl,rfl⟩
  | succ n ih =>
    obtain ⟨y,ys⟩ := ys
    cases got : probe y with
    | none => simpa [firstValue,Retry.search,got] using ih ys
    | some _ => simp [firstValue,Retry.search,got]

theorem found {probe : T → Option V} {v : V} {n : ℕ} (xs : Retry.Tape T n)
    (hit : (firstValue probe n xs).1 = some v) : ∃ y, probe y = some v := by
  induction n with
  | zero => contradiction
  | succ n ih =>
    obtain ⟨y,ys⟩ := xs
    cases h : probe y with
    | none => exact ih ys (by simpa [firstValue,h] using hit)
    | some w => exact ⟨y,h.trans (by simpa [firstValue,h] using hit)⟩

def missed (start : Option V) (bad : V → T → Bool) (old : T) (alt : Option V) : Bool :=
  start.isSome && (alt.elim true fun v => bad v old)

variable [Fintype T] [Nonempty T]
theorem ideal_loss (probe : T → Option V) (bad : V → T → Bool) (n : ℕ) (δ : ℝ) (δpos : 0 ≤ δ)
    (small : ∀ v, (∃ y, probe y = some v) → (𝔼 old, flag (bad v old)) ≤ δ) :
    (𝔼 old : T, 𝔼 ys : Retry.Tape T n, flag (missed (probe old) bad old (firstValue probe n ys).1)) ≤
      1/((n:ℝ)+1)+δ := by
  let pass := fun y => (probe y).isSome
  let p := 𝔼 y, flag (pass y)
  let r := Retry.rejects pass
  have pr : p + r = 1 := by
    unfold p r Retry.rejects
    rw [← expect_add_distrib,← Fintype.expect_const (ι := T) (1:ℝ)]
    exact expect_congr rfl (fun y _ => by cases h : pass y <;> norm_num [flag,h])
  have p0 : 0 ≤ p := expect_nonneg fun y _ => flag_lo _
  have r0 : 0 ≤ r := expect_nonneg fun y _ => by split <;> norm_num
  have both := HistoryJointOracle.weighted_retries p0 r0 (by linarith : p ≤ 1-r) (le_refl (0:ℝ)) n
  have exhaust : (𝔼 ys : Retry.Tape T n, flag (firstValue probe n ys).1.isNone) = r^n := by
    have same (ys : Retry.Tape T n) : flag (firstValue probe n ys).1.isNone =
        Retry.miss (fun _ => false) (Retry.search pass n ys).1 := by
      rw [(stats probe n ys).1]
      change flag (Retry.search pass n ys).1.isNone = _
      cases (Retry.search pass n ys).1 <;> rfl
    simp_rw [same]
    rw [Retry.failure]
    simp [Retry.badMass,Retry.miss,r]
  have per (ys : Retry.Tape T n) :
      (𝔼 old, flag (missed (probe old) bad old (firstValue probe n ys).1)) ≤
        p * flag (firstValue probe n ys).1.isNone + δ := by
    cases hit : (firstValue probe n ys).1 with
    | none => simp [missed,flag,p,pass,δpos]
    | some v =>
      refine (expect_le_expect fun old _ => ?_).trans (by simpa [flag] using small v (found ys hit))
      cases e : (probe old).isSome <;> cases b : bad v old <;> norm_num [missed,e,b,flag]
  rw [expect_comm]
  have avg := expect_le_expect (s := univ) fun ys _ => per ys
  rw [expect_add_distrib,Fintype.expect_const,←mul_expect,exhaust] at avg
  simp only [zero_mul,add_zero] at both
  exact avg.trans (add_le_add both.1 (le_refl _))

variable {S : Type} [DecidableEq S] [Fintype S] {M : ℕ} (codec : Fin M ≃ S) {h : Hist S}
    {x : S} (fresh : x ∉ h.map Prod.fst) (free : Nonempty (Unused h))
    (read : Equiv.Perm S → Option V)

def probe (ref : Reference x (anchor codec h free).val h) (y : Unused h) :
    Option (Completion h × V) :=
  let q := (CheckpointFullOutput.split fresh (anchor codec h free)).symm (ref,y)
  (read q.val).map (fun v => (q,v))

def chosen (p : Completion h) (n slack : ℕ) (bits : Retry.Tape (Fin (InteractiveGame.sampleWidth (plan codec h).1 slack) → Bool) n) :=
  let ref := ((CheckpointFullOutput.split fresh (anchor codec h free)) p).1
  firstValue (probe codec fresh free read ref) n (mapTape (draw codec h free slack) n bits)

theorem shared {p q : Completion h}
    (same : ((CheckpointFullOutput.split fresh (anchor codec h free)) p).1 = ((CheckpointFullOutput.split fresh (anchor codec h free)) q).1)
    (n slack : ℕ) (bits) : chosen codec fresh free read p n slack bits = chosen codec fresh free read q n slack bits := by
  simp only [chosen,same]

theorem hit_report {p : Completion h} {n slack : ℕ} {bits} {q : Completion h} {v : V}
    (hit : (chosen codec fresh free read p n slack bits).1 = some (q,v)) : read q.val = some v := by
  obtain ⟨y,hy⟩ := found _ hit
  exact (Option.map_eq_some_iff.mp hy).elim fun v' ⟨got,eq⟩ => by
    obtain ⟨eqQ,rfl⟩ := Prod.mk.inj eq
    simpa only [←eqQ] using got

def failure (bad : Completion h × V → S → Bool) (p : Completion h) (n slack : ℕ) (bits) :=
  (read p.val).isSome && ((chosen codec fresh free read p n slack bits).1.elim true fun alt => bad alt (p.val x))

theorem finite_loss (bad : Completion h × V → S → Bool) (p₀ : Completion h) (n slack : ℕ) (δ : ℝ)
    (δpos : 0 ≤ δ)
    (small : ∀ q v, read q.val = some v → (𝔼 old : Unused h, flag (bad (q,v) old.val)) ≤ δ) :
    (𝔼 p : Completion h, 𝔼 bits, flag (failure codec fresh free read bad p n slack bits)) ≤
      1/((n:ℝ)+1) + n*(1/2^slack) + δ := by
  let : Nonempty (Unused h) := free
  let base := anchor codec h free
  let e := CheckpointFullOutput.split fresh base
  let : Nonempty (Reference x base.val h) := ⟨(e p₀).1⟩
  rw [independent fresh base]
  apply expect_le univ_nonempty
  intro ref _
  let check := probe codec fresh free read ref
  let score (old : Unused h) (ys : Retry.Tape (Unused h) n) :=
    flag (missed (check old) (fun alt y => bad alt y.val) old (firstValue check n ys).1)
  have oldOutput (old : Unused h) : (e.symm (ref,old)).val x = old.val := replace_at ..
  have translate (old : Unused h) (bits) :
      flag (failure codec fresh free read bad (e.symm (ref,old)) n slack bits) =
        score old (mapTape (draw codec h free slack) n bits) := by
    unfold failure chosen
    change flag ((read _).isSome && (firstValue (probe codec fresh free read (e (e.symm (ref,old))).1) _ _).1.elim true _) = _
    rw [e.apply_symm_apply,oldOutput]
    simp [score,missed,check,probe,e,base]
  have finite (old : Unused h) :
      (𝔼 bits, flag (failure codec fresh free read bad (e.symm (ref,old)) n slack bits)) ≤
        (𝔼 ys, score old ys) + n*(1/2^slack) := by
    simp_rw [translate]
    have gap := sample_retries (draw codec h free slack) (1/2^slack) (draw_bias codec h free slack) n
      (score old) (fun _ => flag_lo _) (fun _ => flag_hi _)
    linarith [(abs_le.mp gap).2]
  have rare (alt : Completion h × V) (hit : ∃ y, check y = some alt) :
      (𝔼 old : Unused h, flag (bad alt old.val)) ≤ δ := by
    obtain ⟨y,hy⟩ := hit
    obtain ⟨v,got,eq⟩ := Option.map_eq_some_iff.mp hy
    subst alt
    exact small _ v got
  have exactLaw := ideal_loss check (fun alt (old : Unused h) => bad alt old.val) n δ δpos rare
  have comparison := expect_le_expect (s := univ) fun old _ => finite old
  rw [expect_add_distrib,Fintype.expect_const] at comparison
  change (𝔼 old, 𝔼 ys, score old ys) ≤ _ at exactLaw
  linarith

def pairRun (p : Completion h) (n slack : ℕ) (bits : Retry.Tape (Fin (InteractiveGame.sampleWidth (plan codec h).1 slack) → Bool) n) : Option (V × Completion h × V) × ℕ :=
  match read p.val with
  | none => (none,0)
  | some v =>
    let alt := chosen codec fresh free read p n slack bits
    (alt.1.map (fun q => (v,q)),alt.2)

theorem pair_result {p : Completion h} {n slack : ℕ} {bits} {q : Completion h} {v w : V}
    (got : (pairRun codec fresh free read p n slack bits).1 = some (v,q,w)) :
    read p.val = some v ∧ read q.val = some w ∧ RoK.Agrees q.val h := by
  unfold pairRun at got
  cases orig : read p.val with
  | none => simp [orig] at got
  | some u =>
    rw [orig] at got
    obtain ⟨alt,found,eq⟩ := Option.map_eq_some_iff.mp got
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
    exact ⟨rfl,hit_report codec fresh free read found,q.property⟩

theorem failure_pair (bad : Completion h × V → S → Bool) (p : Completion h) (n slack : ℕ) (bits) :
    failure codec fresh free read bad p n slack bits =
      ((read p.val).isSome && ((pairRun codec fresh free read p n slack bits).1.elim true fun pair => bad pair.2 (p.val x))) := by
  cases orig : read p.val with
  | none => simp [pairRun,failure,orig]
  | some v =>
    cases alt : (chosen codec fresh free read p n slack bits).1 <;> simp [pairRun,failure,orig,alt]

theorem pair_calls (p : Completion h) (n slack : ℕ) (bits) :
    ((pairRun codec fresh free read p n slack bits).2 : ℝ) =
      flag (read p.val).isSome * ((chosen codec fresh free read p n slack bits).2 : ℝ) := by
  cases got : read p.val <;> simp [pairRun,got,flag]

theorem calls_at_ref {R : Type} [Fintype R] [Nonempty R]
    (sample : R → T) (slack n : ℕ) (check : T → Option V)
    (law : ∀ f : T → ℝ, (∀ y, 0 ≤ f y) → (∀ y, f y ≤ 1) → |(𝔼 z, f (sample z)) - (𝔼 y, f y)| ≤ 1/2^slack) :
    (𝔼 old : T, 𝔼 bits : Retry.Tape R n, flag (check old).isSome *
      ((firstValue check n (mapTape sample n bits)).2 : ℝ)) ≤ 1+workBias n slack := by
  let accept := fun y => (check y).isSome
  let reject := fun y => if accept y then (0:ℝ) else 1
  have lo y : 0 ≤ reject y := by dsimp [reject]; split <;> norm_num
  have hi y : reject y ≤ 1 := by dsimp [reject]; split <;> norm_num
  let P := 𝔼 old, flag (accept old)
  let r := 𝔼 old, reject old
  let s := 𝔼 bit, reject (sample bit)
  have total : P + r = 1 := by
    unfold P r
    rw [←expect_add_distrib,←Fintype.expect_const (ι := T) (1:ℝ)]
    exact expect_congr rfl (fun y _ => by cases h : accept y <;> norm_num [flag,reject,h])
  have P0 : 0 ≤ P := expect_nonneg fun y _ => flag_lo _
  have r0 : 0 ≤ r := expect_nonneg fun y _ => lo y
  have s0 : 0 ≤ s := expect_nonneg fun z _ => lo (sample z)
  have shift := calls_change s0 (expect_le univ_nonempty fun z _ => hi (sample z)) r0
    (expect_le univ_nonempty fun y _ => hi y) slack n (abs_le.mp (law reject lo hi)).2
  have baseline := (HistoryJointOracle.weighted_retries P0 r0 (by linarith : P ≤ 1-r) (le_refl (0:ℝ)) n).2
  have scale := mul_le_mul_of_nonneg_right (show P ≤ 1 by linarith) (workBias_nonneg n slack)
  have calls (bits : Retry.Tape R n) : (firstValue check n (mapTape sample n bits)).2 = (Retry.search (accept ∘ sample) n bits).2 :=
    (stats _ _ _).2.trans (search_mapped sample accept n bits)
  simp_rw [calls,← mul_expect,Retry.cost,←expect_mul]
  change P * Retry.calls s n ≤ _
  have h := mul_le_mul_of_nonneg_left shift P0
  rw [mul_add] at h
  linarith

theorem finite_work (p₀ : Completion h) (n slack : ℕ) :
    (𝔼 p : Completion h, 𝔼 bits, ((pairRun codec fresh free read p n slack bits).2 : ℝ)) ≤ 1+workBias n slack := by
  let : Nonempty (Unused h) := free
  let base := anchor codec h free
  let e := CheckpointFullOutput.split fresh base
  let : Nonempty (Reference x base.val h) := ⟨(e p₀).1⟩
  rw [independent fresh base]
  apply expect_le univ_nonempty
  intro ref _
  let check := probe codec fresh free read ref
  have one (old : Unused h) (bits) : ((pairRun codec fresh free read (e.symm (ref,old)) n slack bits).2 : ℝ) =
      flag (check old).isSome * ((firstValue check n (mapTape (draw codec h free slack) n bits)).2 : ℝ) := by
    rw [pair_calls]
    unfold chosen
    change _ * ((firstValue (probe codec fresh free read (e (e.symm (ref,old))).1) _ _).2 : ℝ) = _
    simp only [e.apply_symm_apply,check,probe,Option.isSome_map,e,base]
  change (𝔼 old : Unused h, 𝔼 bits, ((pairRun codec fresh free read (e.symm (ref,old)) n slack bits).2 : ℝ)) ≤ _
  simp_rw [one]
  exact calls_at_ref (draw codec h free slack) slack n check (draw_bias codec h free slack)

end ProtogaLattice.Exec.IVC.CheckpointFullRetry
