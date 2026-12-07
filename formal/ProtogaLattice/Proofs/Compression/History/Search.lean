import ProtogaLattice.Proofs.History.Extraction.Block.Game
import ProtogaLattice.Proofs.Compression.Transfer.Support
import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Loss

/-!
# Computing the real false-history event for a registered compressed verifier

DR-028 §7 and HyperNova Definition 29. Use the step count and endpoints
returned by the verifier for the selected run. A rejected byte string cannot win.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedHistorySearch

open Compression.Game Protocols.IVC AdaptiveFoldGame Circuit BlockHistorySearch
attribute [local instance] fact_nonSquare_v1

open CompressedOneStepLoss

def HasBlockHistory (B : Block Params.v1Modulus 4) (st : CompressedPrefix.Statement) : Prop :=
  ∃ ws : List (Witness B), ws.length = st.steps ∧ BlockHistorySearch.Path B st.z0 ws st.zn

theorem registered_history {e k : ℕ} (K : Registry e k) (i : Fin k) :
    K.HasHistory i ↔ HasBlockHistory (K.blocks i) (K.statements i) := by
  unfold Registry.HasHistory HasBlockHistory
  apply exists_congr
  intro ws
  exact and_congr_right fun _ =>
    (BlockHistoryGame.lane_path (v1Runs K.h8 K.seed K.blocks K.spans i)
      (K.statements i).z0 (K.statements i).zn ws).symm

theorem across_registrations {k : ℕ} (nonempty : 0 < k) (B : Fin k → Block Params.v1Modulus 4)
    (st : Fin k → CompressedPrefix.Statement) :
    ∃ c : Fin k, ∀ {e} (K : Registry e k), K.blocks = B → K.statements = st → ∀ raw,
      (∃ i, verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify i raw) ↔
        verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c raw := by
  classical
  have pick : ∃ c : Fin k, (∃ i, ¬ HasBlockHistory (B i) (st i)) → ¬ HasBlockHistory (B c) (st c) := by
    by_cases bad : ∃ i, ¬ HasBlockHistory (B i) (st i)
    · exact ⟨bad.choose,fun _ => bad.choose_spec⟩
    · exact ⟨⟨0,nonempty⟩,fun h => (bad h).elim⟩
  obtain ⟨c,select⟩ := pick
  refine ⟨c,fun {_} K blocks statements raw => ⟨?_,fun h => ⟨c,h⟩⟩⟩
  rintro ⟨i,hit⟩
  simp only [K.false_history_iff,registered_history,blocks,statements] at hit ⊢
  exact ⟨hit.1,select ⟨i,hit.2⟩⟩

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Exec.Span)

abbrev Files := List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans))

def bad (verify : Files h8 seed B spans) (c : Fin k) (raw : List Bool) : Bool :=
  (verify raw).any fun runs => (search (B c) (runs c).z0 (runs c).zn (runs c).steps).isNone

theorem path_iff (c : Fin k) (x y : State Params.v1Modulus 4) (ws : List (Witness (B c))) :
    BlockHistorySearch.Path (B c) x ws y ↔
    ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.ValidRun x ws ∧
      ws.foldl ((v1Runs h8 (List.ofFn seed) B spans) c).scheme.step x = y :=
  BlockHistoryGame.lane_path (v1Runs h8 (List.ofFn seed) B spans c) x y ws

theorem bad_iff (verify : Files h8 seed B spans) (c : Fin k) (raw : List Bool) :
    bad h8 seed B spans verify c raw = true ↔ verifiedFalseHistory h8 (List.ofFn seed) B spans verify c raw := by
  cases hit : verify raw with
  | none => simp [bad,verifiedFalseHistory,hit]
  | some runs =>
    simp only [bad,verifiedFalseHistory,hit,Option.any_some,Option.isNone_iff_eq_none,Option.some.injEq,exists_eq_left']
    let proof := correct (B c) (runs c).z0 (runs c).zn (runs c).steps
    constructor
    · rintro absent ⟨ws,len,valid,last⟩
      exact proof.complete ws len ((path_iff ..).mpr ⟨valid,last⟩) absent
    · intro missing
      cases found : search (B c) (runs c).z0 (runs c).zn (runs c).steps with
      | none => rfl
      | some ws =>
        obtain ⟨len,path⟩ := proof.sound ws found
        exact (missing ⟨ws,len,(path_iff ..).mp path⟩).elim

variable (verify : Files h8 seed B spans) (c : Fin k)

def count {bits : ℕ → ℕ} (A : Run bits) : ℕ :=
  (Finset.univ.filter fun r => bad h8 seed B spans verify c (A (seedBits (List.ofFn seed)) r)).card

theorem count_law {bits : ℕ → ℕ} (A : Run bits) :
    chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans verify c (A (seedBits (List.ofFn seed)) r)) =
      (count h8 seed B spans verify c A : ℝ) / 2^(bits 256) := by
  classical
  let tapes := Finset.univ.filter fun r => bad h8 seed B spans verify c (A (seedBits (List.ofFn seed)) r) = true
  have mem (r) : r ∈ tapes ↔ verifiedFalseHistory h8 (List.ofFn seed) B spans verify c (A (seedBits (List.ofFn seed)) r) := by
    simp [tapes,bad_iff]
  unfold chance
  simp_rw [← mem]
  change _ = (tapes.card : ℝ) / _
  rw [← show (Fintype.card (Fin (bits (seedBits (List.ofFn seed)).length) → Bool) : ℝ) = (2 : ℝ)^bits 256 by
    simp [seedBits_length]]
  rw [← expect_mem _ tapes]
  apply Finset.expect_congr rfl
  intro r _
  by_cases h : r ∈ tapes <;> simp [h]

theorem below_floor (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans)) (budget : MachineProfile)
    (queries : ℕ) (ε : ℝ) (short : queries < k*27+9) :
    CompressedOpeningTransfer h8 seed B spans S verify c budget queries ε ↔ ∀ (bits : ℕ → ℕ) (A : Run bits),
      budget.Admits bits A → (count h8 seed B spans verify c A : ℝ) ≤ ε * 2^(bits 256) := by
  rw [CompressedTransferSupport.below_floor_iff h8 seed B spans S verify c budget queries ε short]
  simp_rw [count_law h8 seed B spans verify c, div_le_iff₀ (by positivity : (0:ℝ) < 2^(_ : ℕ))]

def certified (width : ℕ) : Bool := decide (∀ raw ∈ OutputSupport.strings width, bad h8 seed B spans verify c raw = false)

theorem certified_iff (width : ℕ) : certified h8 seed B spans verify c width = true ↔
    ∀ raw, raw.length ≤ width → ¬ verifiedFalseHistory h8 (List.ofFn seed) B spans verify c raw := by
  simp only [certified,decide_eq_true_eq,OutputSupport.mem_strings,← bad_iff]
  simp

theorem transfer_of_certified (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans)) (budget : MachineProfile)
    (queries width : ℕ) (cap : OutputSupport.cap budget ≤ width)
    (checked : certified h8 seed B spans verify c width = true) :
    CompressedOpeningTransfer h8 seed B spans S verify c budget queries 0 :=
  CompressedTransferSupport.of_pointwise h8 seed B spans S verify c budget queries
    (fun raw length => (certified_iff h8 seed B spans verify c width).mp checked raw (length.trans cap))

theorem certified_of_transfer (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans)) (budget : MachineProfile)
    (queries width : ℕ) (ε : ℝ) (short : queries < k*27+9) (small : ε < 1) (space : width+14 ≤ budget.control)
    (time : ∀ n, n+2 ≤ budget.time.eval n) (transfer : CompressedOpeningTransfer h8 seed B spans S verify c budget queries ε) :
    certified h8 seed B spans verify c width = true := by
  apply (certified_iff h8 seed B spans verify c width).mpr
  intro raw length badFile
  obtain ⟨runs,accepted,absent⟩ := badFile
  exact absent (CompressedTransferSupport.below_floor_file h8 seed B spans S verify c budget queries ε
    short small transfer raw (by omega) time accepted)

end ProtogaLattice.Exec.IVC.Lane.CompressedHistorySearch
