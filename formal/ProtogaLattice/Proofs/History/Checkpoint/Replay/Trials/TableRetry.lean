import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.EntryRetry
import ProtogaLattice.Proofs.Security.StateHash.Table

/-! # Adaptive stage selection in a finite independent-entry byte oracle -/

namespace ProtogaLattice.Exec.IVC.CheckpointTableRetry

open Finset Fintype OracleComp AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryByteSubmission
  HistoryAddressResume HistoryJointOracle CheckpointSupport CheckpointEntryRetry
open scoped BigOperators

variable {S : Type} [Fintype S] [Nonempty S] (keys : Finset Transcript) (base : Oracle)
  (entry : ↥keys → S → ℕ → List UInt8)

def oracle (t : ↥keys → S) : Oracle := fun tr n =>
  if h : tr ∈ keys then entry ⟨tr,h⟩ (t ⟨tr,h⟩) n else base tr n

omit [Fintype S] [Nonempty S] in
theorem stored (t : ↥keys → S) (k : ↥keys) :
    replaceEntry k.val (oracle keys base entry t) (entry k) (t k) = oracle keys base entry t := by
  funext tr n
  by_cases hit : tr = k.val
  · subst tr; simp [replaceEntry,oracle,k.property]
  · simp [replaceEntry,hit]

omit [Fintype S] [Nonempty S] in
theorem outside (t u : ↥keys → S) (k : ↥keys) (eq : ∀ j, j ≠ k → t j = u j) (x : S) :
    replaceEntry k.val (oracle keys base entry t) (entry k) x =
    replaceEntry k.val (oracle keys base entry u) (entry k) x := by
  funext tr n
  by_cases hit : tr = k.val
  · simp [replaceEntry,hit]
  · by_cases mem : tr ∈ keys
    · have ne : (⟨tr,mem⟩ : ↥keys) ≠ k := fun h => hit (congrArg Subtype.val h)
      simp [replaceEntry,oracle,hit,mem,eq _ ne]
    · simp [replaceEntry,oracle,hit,mem]

variable (a : Application) (seed : List UInt8) (A : Submitter a seed) (i : Fin 33)

theorem charge (stat : (↥keys → S) → ↥keys → S → ℝ) {c : ℝ} (positive : 0 ≤ c)
    (blind : ∀ k x t u, (∀ j, j ≠ k → t j = u j) → stat t k x = stat u k x)
    (zero : ∀ t k x, selected a seed A i k.val (oracle keys base entry t) (entry k) x = false →
      stat t k x = 0)
    (bound : ∀ t k, (𝔼 x, stat t k x) ≤ c) :
    (𝔼 t, ∑ k, stat t k (t k)) ≤
      ((𝔼 t, ((atDepth (stageDepth a seed i) (reads (oracle keys base entry t) A)).length : ℝ))+1)*c := by
  classical
  let supp t := support a seed (oracle keys base entry t) A i
  have per (t : ↥keys → S) (k : ↥keys) :
      (𝔼 x, stat t k x) ≤ if k.val ∈ supp t then c else 0 := by
    split
    · exact bound t k
    · rename_i miss
      have each (x : S) : stat t k x = 0 := by
        apply zero
        cases h : selected a seed A i k.val (oracle keys base entry t) (entry k) x with
        | false => rfl
        | true =>
          exact (miss (((index_support a seed _ A i).1 _).mpr (selected_support a seed A i _ _ _ x h))).elim
      simp [each]
  have num (t : ↥keys → S) : (∑ k : ↥keys, if k.val ∈ supp t then c else 0) ≤ ((supp t).card : ℝ)*c := by
    rw [← sum_filter, sum_const, nsmul_eq_mul]
    apply mul_le_mul_of_nonneg_right _ positive
    exact_mod_cast Finset.card_le_card_of_injOn Subtype.val (fun _ hk => (Finset.mem_filter.mp hk).2)
      Subtype.val_injective.injOn
  calc
    _ = ∑ k : ↥keys, 𝔼 t, stat t k (t k) := by rw [expect_sum_comm]
    _ = ∑ k : ↥keys, 𝔼 t, 𝔼 x, stat t k x := by
      apply Finset.sum_congr rfl
      intro k _
      exact (StateHashTable.fresh_expect k (fun x t => stat t k x) (blind k)).trans (expect_comm _ _ _)
    _ = 𝔼 t, ∑ k : ↥keys, 𝔼 x, stat t k x := by rw [expect_sum_comm]
    _ ≤ 𝔼 t, ((supp t).card : ℝ)*c :=
      expect_le_expect fun t _ => (sum_le_sum fun k _ => per t k).trans (num t)
    _ ≤ _ := by
      rw [← expect_mul]
      exact mul_le_mul_of_nonneg_right (mean_support a seed (oracle keys base entry) (fun _ => A) i) positive

noncomputable def picked (H : Oracle) (key : Transcript) : Bool :=
  ((evalWithAnswerFn (answer H) (checked a seed A)).bind
    fun row => (HistoryRawRoute.addresses a seed row.1)[i.val]?) == some key

variable {D : Type} [DecidableEq D] (decode : ↥keys → S → D) (n : ℕ)

noncomputable def failure (t : ↥keys → S) (k : ↥keys) (x : S) : ℝ :=
  let test := selected a seed A i k.val (oracle keys base entry t) (entry k)
  if test x then 𝔼 ys : Retry.Tape S n,
    Retry.miss (fun y => decide (decode k y = decode k x)) (Retry.search test n ys).1 else 0

noncomputable def runs (t : ↥keys → S) (k : ↥keys) (x : S) : ℝ :=
  let test := selected a seed A i k.val (oracle keys base entry t) (entry k)
  if test x then 𝔼 ys : Retry.Tape S n, ((Retry.search test n ys).2 : ℝ) else 0

omit [Fintype S] [Nonempty S] in
theorem original_pick (t : ↥keys → S) (k : ↥keys) :
    selected a seed A i k.val (oracle keys base entry t) (entry k) (t k) =
    picked a seed A i (oracle keys base entry t) k.val := by
  simp only [CheckpointEntryRetry.selected,picked,stored]

theorem adaptive (bucket : ℝ) (b0 : 0 ≤ bucket)
    (atom : ∀ k x, (𝔼 y, if decode k y = decode k x then (1 : ℝ) else 0) ≤ bucket) :
    let readsBound := (𝔼 t, ((atDepth (stageDepth a seed i) (reads (oracle keys base entry t) A)).length : ℝ))+1
    (𝔼 t, ∑ k, failure keys base entry a seed A i decode n t k (t k)) ≤ readsBound*(1/((n:ℝ)+1)+bucket) ∧
    (𝔼 t, ∑ k, runs keys base entry a seed A i n t k (t k)) ≤ readsBound := by
  intro readsBound
  have same (k : ↥keys) (t u : ↥keys → S) (agree : ∀ j, j ≠ k → t j = u j) :
      selected a seed A i k.val (oracle keys base entry t) (entry k) =
      selected a seed A i k.val (oracle keys base entry u) (entry k) := by
    funext x
    simp only [CheckpointEntryRetry.selected,outside keys base entry t u k agree x]
  have localBound (t : ↥keys → S) (k : ↥keys) := retry a seed A i k.val (oracle keys base entry t)
    (entry k) (decode k) n bucket (atom k)
  constructor
  · apply charge keys base entry a seed A i _ (by positivity)
    · intro k x t u eq
      simp only [failure,same k t u eq]
    · intro t k x miss
      simp [failure,miss]
    · exact fun t k => (localBound t k).1
  · simpa only [mul_one] using charge keys base entry a seed A i (runs keys base entry a seed A i n)
      zero_le_one (fun k x t u eq => by simp only [runs,same k t u eq])
      (fun t k x miss => by simp [runs,miss]) (fun t k => (localBound t k).2)

end ProtogaLattice.Exec.IVC.CheckpointTableRetry
