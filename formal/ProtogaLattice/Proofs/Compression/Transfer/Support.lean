import ProtogaLattice.Proofs.Compression.Transfer.Statement.Transfer
import ProtogaLattice.Proofs.Compression.Transcript.QueryFloor
import ProtogaLattice.Implementation.Machines.Tapes.ConstantOutput
import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport

/-!
# Pointwise consequences of compressed opening transfer at a registered setup

DR-028 §7 fixes the seed before the submission. A single tape of a budgeted machine
then has mass at least the reciprocal of the number of tapes permitted on that seed.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedTransferSupport

open Compression.Game Protocols.IVC AdaptiveFoldGame Circuit

attribute [local instance] fact_nonSquare_v1

theorem atom {Ω : Type} [Fintype Ω] [Nonempty Ω] (event : Ω → Prop) {r : Ω} (win : event r) :
    1 / (Fintype.card Ω : ℝ) ≤ chance event := by
  classical
  let good := Finset.univ.filter event
  have pos : 0 < good.card := Finset.card_pos.mpr ⟨r, Finset.mem_filter.mpr ⟨Finset.mem_univ r,win⟩⟩
  have mass : chance event = (good.card : ℝ) / Fintype.card Ω := by
    rw [← expect_mem Ω good]
    unfold chance
    simp only [good, Finset.mem_filter, Finset.mem_univ, true_and]
  rw [mass]
  exact div_le_div_of_nonneg_right (by exact_mod_cast pos) (by positivity)

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (seed : Fin 32 → UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Exec.Span)
variable (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans)) (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans))) (c : Fin k)
  (budget : MachineProfile) (queries : ℕ) (ε : ℝ)

/-- Each accepted submission must also be accepted by the model, on the same input
bits and with the same step count and public endpoints for the selected run. -/
def CoversStatements (reference model : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans))) (c : Fin k) : Prop :=
  ∀ raw runs, reference raw = some runs → ∃ other, model raw = some other ∧
    (other c).steps = (runs c).steps ∧ (other c).z0 = (runs c).z0 ∧ (other c).zn = (runs c).zn

theorem chance_le_of_coverage (reference model : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (covers : CoversStatements h8 seed B spans reference model c)
    {Ω : Type} [Fintype Ω] (output : Ω → List Bool) :
    chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans reference c (output r)) ≤
      chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans model c (output r)) := by
  classical
  apply Finset.expect_le_expect
  intro r _
  let raw := output r
  by_cases bad : verifiedFalseHistory h8 (List.ofFn seed) B spans reference c raw
  · obtain ⟨runs, ok, absent⟩ := bad
    obtain ⟨other, found, steps, start, finish⟩ := covers raw runs ok
    have badModel : verifiedFalseHistory h8 (List.ofFn seed) B spans model c raw :=
      ⟨other, found, by simpa only [steps, start, finish] using absent⟩
    simp only [raw] at badModel
    simp only [ite_eq_left badModel]
    split <;> norm_num
  · simp [raw] at bad
    simp [bad]
    split <;> norm_num

theorem transfer_of_coverage (reference model : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (covers : CoversStatements h8 seed B spans reference model c)
    (transfer : CompressedOpeningTransfer h8 seed B spans S model c budget queries ε) :
    CompressedOpeningTransfer h8 seed B spans S reference c budget queries ε := by
  intro bits A adm
  obtain ⟨st, bound⟩ := transfer bits A adm
  exact ⟨st, (chance_le_of_coverage h8 seed B spans c reference model covers _).trans bound⟩

theorem reject_all_fails_coverage (reference : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (raw : List Bool) (runs : Runs (v1Runs h8 (List.ofFn seed) B spans)) (accepted : reference raw = some runs) :
    ¬ CoversStatements h8 seed B spans reference (fun _ => none) c := by
  intro covers
  obtain ⟨_, impossible, _⟩ := covers raw runs accepted
  cases impossible

theorem on_tape (transfer : CompressedOpeningTransfer h8 seed B spans S verify c budget queries ε)
    {bits : ℕ → ℕ} {A : Run bits} (adm : budget.Admits bits A)
    (r : Fin (bits (seedBits (List.ofFn seed)).length) → Bool)
    (win : verifiedFalseHistory h8 (List.ofFn seed) B spans verify c (A (seedBits (List.ofFn seed)) r)) :
    ∃ st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)), 1 / (2 : ℝ)^(budget.tape.eval 256) ≤ prob st (restore S.game queries []) (FalseHistory c) + ε := by
  obtain ⟨st,bound⟩ := transfer bits A adm
  have mass := atom (fun t => verifiedFalseHistory h8 (List.ofFn seed) B spans verify c
    (A (seedBits (List.ofFn seed)) t)) win
  rw [Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,Nat.cast_pow,Nat.cast_ofNat] at mass
  refine ⟨st,le_trans ?_ (mass.trans bound)⟩
  rw [seedBits_length,List.length_ofFn]
  exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_right₀ (by norm_num) (adm.1 256))

theorem on_file (transfer : CompressedOpeningTransfer h8 seed B spans S verify c budget queries ε)
    (raw : List Bool) (space : raw.length + 14 ≤ budget.control) (time : ∀ n, n+2 ≤ budget.time.eval n)
    (win : verifiedFalseHistory h8 (List.ofFn seed) B spans verify c raw) :
    ∃ st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)), 1 ≤ prob st (restore S.game queries []) (FalseHistory c) + ε := by
  obtain ⟨st,bound⟩ := transfer _ _ (ConstantOutput.admitted_within raw budget space time)
  exact ⟨st,by simpa [chance,win] using bound⟩

theorem of_pointwise
    (sound : ∀ raw : List Bool, raw.length ≤ OutputSupport.cap budget →
      ¬verifiedFalseHistory h8 (List.ofFn seed) B spans verify c raw) :
    CompressedOpeningTransfer h8 seed B spans S verify c budget queries 0 := by
  intro bits A adm
  let st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)) := fun _ _ _ => Classical.choice inferInstance
  refine ⟨st,?_⟩
  have no (r : Fin (bits (seedBits (List.ofFn seed)).length) → Bool) :=
    sound _ (OutputSupport.output_le adm _ List.length_ofFn r)
  simp only [chance, ite_eq_right (no _), Finset.expect_const_zero, add_zero]
  exact ScheduledFile.prob_nonnegative st (restore S.game queries []) (FalseHistory c)

theorem reject_all_transfer :
    CompressedOpeningTransfer h8 seed B spans S (fun _ => none) c budget queries 0 :=
  of_pointwise h8 seed B spans S _ c budget queries fun _ _ => by simp [verifiedFalseHistory]

theorem ideal_below_floor (st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)))
    (short : queries < k * 27 + 9) : prob st (restore S.game queries []) (FalseHistory c) = 0 :=
  S.false_history_below_query_floor 0 (fun _ _ => Nat.zero_le _) c st queries short

theorem below_floor_iff (short : queries < k * 27 + 9) :
    CompressedOpeningTransfer h8 seed B spans S verify c budget queries ε ↔
      ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
        chance (fun t => verifiedFalseHistory h8 (List.ofFn seed) B spans verify c (A (seedBits (List.ofFn seed)) t)) ≤ ε := by
  constructor
  · intro transfer bits A adm
    obtain ⟨st,loss⟩ := transfer bits A adm
    rwa [ideal_below_floor h8 seed B spans S c queries st short,zero_add] at loss
  · intro bound bits A adm
    let st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)) := fun _ _ _ => Classical.choice inferInstance
    exact ⟨st,by simpa only [ideal_below_floor h8 seed B spans S c queries st short,zero_add] using bound bits A adm⟩

theorem below_floor_pointwise (short : queries < k * 27 + 9) (small : ε < 1 / (2 : ℝ)^(budget.tape.eval 256))
    (transfer : CompressedOpeningTransfer h8 seed B spans S verify c budget queries ε)
    {bits : ℕ → ℕ} {A : Run bits} (adm : budget.Admits bits A)
    (r : Fin (bits (seedBits (List.ofFn seed)).length) → Bool) :
    ¬verifiedFalseHistory h8 (List.ofFn seed) B spans verify c (A (seedBits (List.ofFn seed)) r) := by
  intro win
  obtain ⟨st,loss⟩ := on_tape h8 seed B spans S verify c budget queries ε transfer adm r win
  rw [ideal_below_floor h8 seed B spans S c queries st short,zero_add] at loss
  exact small.not_ge loss

theorem below_floor_file (short : queries < k * 27 + 9) (small : ε < 1)
    (transfer : CompressedOpeningTransfer h8 seed B spans S verify c budget queries ε)
    (raw : List Bool) (space : raw.length + 14 ≤ budget.control) (time : ∀ n, n+2 ≤ budget.time.eval n)
    {runs : Runs (v1Runs h8 (List.ofFn seed) B spans)} (accepted : verify raw = some runs) :
    ∃ ws : List ((v1Runs h8 (List.ofFn seed) B spans) c).types.Witness, ws.length = (runs c).steps ∧ ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.ValidRun (runs c).z0 ws ∧
      ws.foldl ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.step (runs c).z0 = (runs c).zn := by
  by_contra absent
  obtain ⟨st,loss⟩ := on_file h8 seed B spans S verify c budget queries ε transfer raw space time ⟨runs,accepted,absent⟩
  rw [ideal_below_floor h8 seed B spans S c queries st short,zero_add] at loss
  exact small.not_ge loss

/-- At one fixed registration and subunit nonnegative loss, transfer for every machine
budget and query allowance is equivalent to validity of the selected run in every
accepted file. The forward direction needs only zero queries and constant submissions. -/
theorem all_budgets_iff (nonneg : 0 ≤ ε) (small : ε < 1) :
    (∀ p q, CompressedOpeningTransfer h8 seed B spans S verify c p q ε) ↔
      ∀ raw runs, verify raw = some runs →
        ∃ ws : List ((v1Runs h8 (List.ofFn seed) B spans) c).types.Witness, ws.length = (runs c).steps ∧
          ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.ValidRun (runs c).z0 ws ∧
          ws.foldl ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.step (runs c).z0 = (runs c).zn := by
  constructor
  · intro all raw runs accepted
    exact below_floor_file h8 seed B spans S verify c (ConstantOutput.profile raw.length) 0 ε (by omega) small
      (all _ 0) raw (by rfl) (fun n => by simp [ConstantOutput.profile]) accepted
  · intro valid p q bits A adm
    have sound (raw : List Bool) : ¬ verifiedFalseHistory h8 (List.ofFn seed) B spans verify c raw := by
      rintro ⟨runs,ok,absent⟩
      exact absent (valid raw runs ok)
    obtain ⟨st,zero⟩ := of_pointwise h8 seed B spans S verify c p q (fun raw _ => sound raw) bits A adm
    exact ⟨st,zero.trans (add_le_add_right nonneg _)⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedTransferSupport
