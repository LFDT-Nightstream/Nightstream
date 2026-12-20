import K30ScheduleAll
import ProtogaLattice.Proofs.Compression.Akita.Registered.Layout
import ProtogaLattice.Proofs.Compression.Akita.Setup.ScheduleCapacity

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Layout

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.Lane
open Circuit CompressedSchedule CompressedTranscript Compression.Verifier Compression.Algebra
open RegisteredLayout (layout widths witness_fits counts_fit running_fits span_le span_bound)
open NightstreamFPrime.Spec.Compression.Akita.K30Schedule (Registered)
attribute [local instance] fact_nonSquare_v1

variable {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8)
  (B : Fin k → Block ProtogaLattice.Params.v1Modulus 4) (spans : Fin k → List Span)

noncomputable def setup : CompressSetup (v1Runs h8 seed B spans) where
  A := deriveKey Params.v1Modulus 64 17 (2^19) seed
  key _ := rfl
  idx _ := rfl
  lookups := 4
  rowVars := 5
  layout := layout
  columnVars _ := 2
  zeros steps := (widths (List.ofFn steps)).2 - tableSpan (List.ofFn steps) - 2

theorem well_formed (steps : Fin k → ℕ) :
    WellFormed ((setup h8 seed B spans).argParams steps) := by
  refine ⟨witness_fits steps, counts_fit steps,
    fun _ => (by change 2^6 * 2^19 ≤ (2:ℕ)^25; decide), fun _ => Nat.zero_le _,
    fun i _ => ?_, fun i hr => (running_fits steps i hr).2, span_le steps⟩
  change 2 * runBound (v1Runs h8 seed B spans) steps (claimAt steps i).1 + 1 ≤
    tableWidth (steps (claimAt steps i).1)
  rw [running_table h8 seed B spans steps]
  exact Nat.le_pow_clog (by decide) _

theorem premises (hk32 : k ≤ 32) : (setup h8 seed B spans).Premises (1/2^120) := by
  have hk : k ≤ 64 := by omega
  refine CompressSetup.premises_v1 h8 _ hk rfl rfl fun steps _ => ?_
  exact ⟨well_formed h8 seed B spans steps, rfl, fun _ => le_rfl, span_bound steps hk, fun _ => le_rfl⟩

theorem setup_pinned :
    setup h8 ScheduledFile.pinnedSeed B spans = RegisteredLayout.setup h8 B spans := rfl

def Selected (r : Registered) (steps : Fin k → ℕ) : Prop :=
  pick (List.ofFn steps) = some (r.wVars, r.vVars)

def Eligible (steps : Fin k → ℕ) : Prop :=
  0 < k ∧ (if (longRuns (List.ofFn steps)).length = 0 then k ≤ 32
    else claimCount steps ≤ 31 ∧ (longRuns (List.ofFn steps)).length ≤ 8)

theorem selection_iff (steps : Fin k → ℕ) (legal : ∀ i, 0 < steps i ∧ steps i ≤ 64) :
    (∃ r, Selected r steps) ↔ Eligible steps := by
  unfold Eligible
  rw [← runs_capacity steps legal]
  constructor
  · rintro ⟨r, picked⟩
    exact Option.isSome_iff_exists.mpr ⟨_, picked⟩
  · intro picked
    obtain ⟨⟨w, v⟩, hp⟩ := Option.isSome_iff_exists.mp picked
    have mem : (w, v) ∈ rows := by
      unfold pick at hp
      split at hp
      · contradiction
      exact List.mem_of_find?_eq_some hp
    obtain ⟨r, found⟩ := (Registered.registered_iff w v).mp mem
    exact ⟨r, hp.trans (congrArg some ((Registered.ofWidths_iff r w v).mp found).symm)⟩

variable {r : Registered} {steps : Fin k → ℕ}

theorem Selected.unique {other : Registered} (h : Selected r steps) (h' : Selected other steps) :
    r = other := by
  have eq := Option.some.inj (h.symm.trans h')
  exact Option.some.inj (((Registered.ofWidths_iff r _ _).mpr eq).symm.trans
    ((Registered.ofWidths_iff other _ _).mpr rfl))

theorem Selected.size (h : Selected r steps) (legal : ∀ i, 0 < steps i ∧ steps i ≤ 64) :
    0 < k ∧ k ≤ 32 := by
  obtain ⟨positive, fit⟩ := (selection_iff steps legal).mp ⟨r, h⟩
  refine ⟨positive, ?_⟩
  rw [claim_count] at fit
  split at fit <;> omega

theorem Selected.widths (h : Selected r steps) :
    RegisteredLayout.widths (List.ofFn steps) = (r.wVars, r.vVars) := by
  unfold Selected at h
  rw [RegisteredLayout.widths, h]
  rfl

theorem Selected.fits (h : Selected r steps) :
    tableSpan (List.ofFn steps) + 2 ≤ r.vVars := by
  unfold Selected pick at h
  split at h
  · contradiction
  have ok := List.find?_some h
  have fit : 4 * max 1 ((longRuns (List.ofFn steps)).length * 2^25) ≤ 2^r.vVars :=
    (of_decide_eq_true ok).2
  have hv : 2 ≤ r.vVars := by cases r <;> decide
  have hv' : 2 ^ r.vVars = 2 ^ (r.vVars - 2) * 4 := by
    conv_lhs => rw [show r.vVars = r.vVars - 2 + 2 by omega, pow_add]
    rfl
  rw [hv'] at fit
  change Nat.clog 2 ((longRuns (List.ofFn steps)).length * 2^25) + 2 ≤ _
  have := Nat.clog_le_of_le_pow (by omega :
    (longRuns (List.ofFn steps)).length * 2^25 ≤ 2^(r.vVars - 2))
  omega

local notation "S" => setup h8 seed B spans
local notation "P" => CompressSetup.argParams S steps
local notation "V" => CompressSetup.vf S steps

theorem Selected.witness (h : Selected r steps) : (P).witnessVars = r.wVars :=
  congrArg Prod.fst h.widths

theorem Selected.table (h : Selected r steps) :
    (P).spanVars + (V).columnVars + (V).zeros = r.vVars := by
  change tableSpan (List.ofFn steps) + 2 +
    ((RegisteredLayout.widths (List.ofFn steps)).2 - tableSpan (List.ofFn steps) - 2) = _
  rw [h.widths]
  have := h.fits
  omega

theorem Selected.span (h : Selected r steps) : (P).spanVars ≤ 30 := by
  have bound : r.wVars ≤ 30 := by cases r <;> decide
  exact (span_le steps).trans (le_trans (le_of_eq (congrArg Prod.fst h.widths)) bound)

theorem Selected.claims (h : Selected r steps) : (P).claims ≤ 32 := by
  have room := RegisteredLayout.room steps
  have bound : r.wVars ≤ 30 := by cases r <;> decide
  have fit : claimCount steps * 2^25 ≤ 2^30 :=
    room.trans (Nat.pow_le_pow_right (by decide)
      (le_trans (le_of_eq (congrArg Prod.fst h.widths)) bound))
  change claimCount steps ≤ 32
  omega

variable (steps)

theorem columnVars : (V).columnVars = 2 := rfl

theorem lookups : (P).lookups = 4 := rfl

theorem key_rounds : (P).laneVars + (P).keyBlockVars = 25 := rfl

theorem key_arity : (P).laneVars + (P).keyBlockVars + (P).rowVars = 30 := rfl

theorem keyTable_zero (i : ℕ) (hi : 2^30 ≤ i) :
    keyTable (P).lanes (P).keyBlockVars (P).rows (P).key i = 0 := by
  have outside : ¬ i / ((P).lanes * 2 ^ (P).keyBlockVars) < (P).rows := by
    change ¬ i / (64 * 2^19) < 17
    omega
  rw [keyTable, ite_eq_right outside]

theorem keyTable_independent (other : Fin k → ℕ) :
    keyTable (P).lanes (P).keyBlockVars (P).rows (P).key =
      keyTable ((S).argParams other).lanes ((S).argParams other).keyBlockVars
        ((S).argParams other).rows ((S).argParams other).key := rfl

#audit_axioms ProtogaLattice.Akita.K30.Layout.well_formed
#audit_axioms ProtogaLattice.Akita.K30.Layout.premises
#audit_axioms ProtogaLattice.Akita.K30.Layout.setup_pinned
#audit_axioms ProtogaLattice.Akita.K30.Layout.selection_iff
#audit_axioms ProtogaLattice.Akita.K30.Layout.Selected.unique
#audit_axioms ProtogaLattice.Akita.K30.Layout.Selected.size
#audit_axioms ProtogaLattice.Akita.K30.Layout.Selected.widths
#audit_axioms ProtogaLattice.Akita.K30.Layout.Selected.fits
#audit_axioms ProtogaLattice.Akita.K30.Layout.Selected.witness
#audit_axioms ProtogaLattice.Akita.K30.Layout.Selected.table
#audit_axioms ProtogaLattice.Akita.K30.Layout.Selected.span
#audit_axioms ProtogaLattice.Akita.K30.Layout.Selected.claims
#audit_axioms ProtogaLattice.Akita.K30.Layout.columnVars
#audit_axioms ProtogaLattice.Akita.K30.Layout.lookups
#audit_axioms ProtogaLattice.Akita.K30.Layout.key_rounds
#audit_axioms ProtogaLattice.Akita.K30.Layout.key_arity
#audit_axioms ProtogaLattice.Akita.K30.Layout.keyTable_zero
#audit_axioms ProtogaLattice.Akita.K30.Layout.keyTable_independent

end ProtogaLattice.Akita.K30.Layout
