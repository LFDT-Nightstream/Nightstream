import ProtogaLattice.Proofs.History.Extraction.Adaptive.HistorySelection

/-!
# Adaptive history extraction at a fixed witness output length

HyperNova Definition 29. The experiment measures whether any valid execution
history fits the declared number of output bits for the decoded application.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryCapacity

open Protocols.IVC OutputSupport

attribute [local instance] Circuit.fact_nonSquare_v1

def noFittingHistory (depth bits : ℕ) (wire : Wire) (seed : List UInt8) (raw : List Bool) : Prop :=
  ∃ a c, (wire.statement seed).decode raw = some ⟨a,c⟩ ∧ c.steps ≤ depth ∧
    (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧
    ¬ ∃ ws, ((wire.history seed a).encode ws).length ≤ bits ∧
      (Extraction.history ws).Valid (a.lane seed).scheme (a.relation seed) c

theorem missing_of_short {d w : ℕ} {wire : Wire} {seed : List UInt8} {raw out : List Bool}
    (h : noFittingHistory d w wire seed raw) (size : out.length ≤ w) : missingHistory wire d seed raw out := by
  obtain ⟨a,c,read,depth,accepted,absent⟩ := h
  refine ⟨a,c,read,depth,accepted,?_⟩
  rintro ⟨ws,decoded,valid⟩
  rw [← ((wire.history seed a).canonical out ws).mp decoded] at size
  exact absent ⟨ws,size,valid⟩

/-- Every extractor pays for capacity-limited failures either by missing a history
or by returning a longer output on that run. -/
theorem lower_bound (d w : ℕ) (wire : Wire) {b e : ℕ → ℕ} (A : Run b) (E : Run e) :
    evidenceChance 32 A (noFittingHistory d w wire) ≤ advantage 32 (missingHistory wire d) A E +
      advantage 32 (fun _ _ out => w < out.length) A E := by
  rw [← FoldSelection.ignores_extractor A E]
  apply (advantage_mono 32 A E _).trans (advantage_union 32 A E (missingHistory wire d) (fun _ _ out => w < out.length))
  intro seed raw out h
  exact (le_or_gt out.length w).imp (missing_of_short h) id

def FitsOutputs (width : ℕ) (attackBits : ℕ → ℕ) {e : ℕ → ℕ} (E : Run e) : Prop :=
  ∀ (z : Seed) (r : Coins (attackBits (seedBits (List.ofFn z)).length)) v,
    (E (extractorInput (seedBits (List.ofFn z)) (List.ofFn r)) v).length ≤ width

theorem optimal (d w : ℕ) (wire : Wire) {b e : ℕ → ℕ} (A : Run b) (E : Run e)
    (fits : FitsOutputs w b E) :
    evidenceChance 32 A (noFittingHistory d w wire) ≤ advantage 32 (missingHistory wire d) A E := by
  classical
  have row (z : Seed) (r : Coins (b (seedBits (List.ofFn z)).length)) :
      loss (fun _ _ out => w < out.length) A E (List.ofFn z) r = 0 := by
    simp [loss,fun v => Nat.not_lt.mpr (fits z r v)]
  have zero : advantage 32 (fun _ _ out => w < out.length) A E = 0 := by
    simp only [advantage,row,Finset.sum_const_zero,zero_div]
  simpa only [zero,add_zero] using lower_bound d w wire A E

theorem long_output_loss (p : MachineProfile) {b e : ℕ → ℕ} (A : Run b) (E : Run e)
    (efficient : p.Admits e E) (w : ℕ) :
    advantage 32 (fun _ _ out => w < out.length) A E ≤
      (meanOutputBudget p (framedLength 256 (b 256)) : ℚ) / (w+1) := by
  classical
  let limit : ℚ := (meanOutputBudget p (framedLength 256 (b 256)) : ℚ) / (w+1)
  have row (z : Seed) (r : Coins (b (seedBits (List.ofFn z)).length)) :
      loss (fun _ _ out => w < out.length) A E (List.ofFn z) r ≤ limit := by
    let x := extractorInput (seedBits (List.ofFn z)) (List.ofFn r)
    let long := Finset.univ.filter fun v => w < (E x v).length
    have total : long.card * (w+1) ≤ ∑ v, (E x v).length := calc
      _ = ∑ _ ∈ long, (w+1) := by simp
      _ ≤ ∑ v ∈ long, (E x v).length := Finset.sum_le_sum fun v hv => (Finset.mem_filter.mp hv).2
      _ ≤ _ := Finset.sum_le_univ_sum_of_nonneg fun _ => Nat.zero_le _
    have sum := total.trans (output_sum_le efficient x)
    have len : x.length = framedLength 256 (b 256) := by simp [x,extractorInput_length,seedBits_length]
    have rate : (long.card : ℚ) / 2^e x.length ≤ limit := by
      unfold limit
      rw [← len]
      apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
      exact_mod_cast sum
    convert rate using 1
    simp only [loss,long,x]
  change (∑ z : Seed, _) / _ ≤ limit
  apply (div_le_iff₀ (by positivity)).mpr
  calc
    _ ≤ ∑ _ : Seed, limit := Finset.sum_le_sum fun z _ => by
      apply (div_le_iff₀ (by positivity)).mpr
      exact (Finset.sum_le_sum fun r _ => row z r).trans_eq (by simp [mul_comm])
    _ = _ := by rw [Finset.sum_const,Finset.card_univ,nsmul_eq_mul,mul_comm]

theorem budget_loss (d w : ℕ) (wire : Wire) (p : MachineProfile) {b e : ℕ → ℕ} (A : Run b) (E : Run e)
    (efficient : p.Admits e E) :
    evidenceChance 32 A (noFittingHistory d w wire) ≤ advantage 32 (missingHistory wire d) A E +
      (meanOutputBudget p (framedLength 256 (b 256)) : ℚ) / (w+1) :=
  calc
    _ ≤ _ + advantage 32 (fun _ _ out => w < out.length) A E := lower_bound d w wire A E
    _ ≤ _ := add_le_add_right (long_output_loss p A E efficient w) _

open Classical in
noncomputable def choose (d w : ℕ) (wire : Wire) (seed : List UInt8) (raw : List Bool) : List Bool :=
  if h : ∃ out : List Bool, out.length ≤ w ∧ HistorySelection.Reports d wire seed raw out then h.choose else []

theorem length_le (d w : ℕ) (wire : Wire) (seed : List UInt8) (raw : List Bool) :
    (choose d w wire seed raw).length ≤ w := by
  unfold choose
  split
  · rename_i existsOut
    exact existsOut.choose_spec.1
  · exact Nat.zero_le _

theorem exact_event (d w : ℕ) (wire : Wire) (seed : List UInt8) (raw : List Bool) :
    missingHistory wire d seed raw (choose d w wire seed raw) ↔ noFittingHistory d w wire seed raw := by
  classical
  refine ⟨?_,fun h => missing_of_short h (length_le ..)⟩
  rintro ⟨a,c,read,depth,accepted,miss⟩
  refine ⟨a,c,read,depth,accepted,?_⟩
  rintro ⟨ws,size,valid⟩
  have fits : ∃ out : List Bool, out.length ≤ w ∧ HistorySelection.Reports d wire seed raw out :=
    ⟨_,size,a,c,ws,read,depth,accepted,valid,rfl⟩
  obtain ⟨b,v,history,decoded,_,_,ok,output⟩ := fits.choose_spec.2
  cases Option.some.inj (read.symm.trans decoded)
  refine miss ⟨history,?_,ok⟩
  rw [choose,dite_eq_left fits,output]
  exact ((wire.history seed a).canonical ..).mpr rfl

theorem machine (d w : ℕ) (wire : Wire) (attack : MachineProfile) {b : ℕ → ℕ} (A : Run b) (adm : attack.Admits b A) :
    ∃ E : Run (fun _ => 0), (TerminalTable.extractProfile attack 0 w).Admits (fun _ => 0) E ∧
      FitsOutputs w b E ∧
      advantage 32 (missingHistory wire d) A E = evidenceChance 32 A (noFittingHistory d w wire) := by
  classical
  let f : TerminalTable.Renderer b 0 := fun z r _ => choose d w wire (List.ofFn z) (A (seedBits (List.ofFn z)) r)
  obtain ⟨E,cost,_,agree⟩ := TerminalTable.machines attack A adm 0 w f (fun _ _ _ => length_le ..)
  refine ⟨E,cost,?_,?_⟩
  · intro z r v
    rw [agree]
    exact length_le ..
  have row (z : Seed) (r : Coins (b (seedBits (List.ofFn z)).length)) :
      loss (missingHistory wire d) A E (List.ofFn z) r =
        if noFittingHistory d w wire (List.ofFn z) (A (seedBits (List.ofFn z)) r) then 1 else 0 := by
    simp only [loss,agree,f,exact_event,pow_zero,div_one,Finset.filter_const]
    split <;> simp
  simp only [advantage,evidenceChance,row,Finset.sum_boole]

theorem best (d w : ℕ) (wire : Wire) (attack : MachineProfile) {b : ℕ → ℕ} (A : Run b) (adm : attack.Admits b A) :
    ∃ E : Run (fun _ => 0), (TerminalTable.extractProfile attack 0 w).Admits (fun _ => 0) E ∧
      FitsOutputs w b E ∧ advantage 32 (missingHistory wire d) A E = evidenceChance 32 A (noFittingHistory d w wire) ∧
      ∀ {e : ℕ → ℕ} (other : Run e), FitsOutputs w b other →
        advantage 32 (missingHistory wire d) A E ≤ advantage 32 (missingHistory wire d) A other := by
  obtain ⟨E,cost,fits,rate⟩ := machine d w wire attack A adm
  exact ⟨E,cost,fits,rate,fun other bounded => rate.le.trans (optimal d w wire A other bounded)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryCapacity
