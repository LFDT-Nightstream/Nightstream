import ProtogaLattice.Proofs.Compression.Argument.ScheduledLayout
import ProtogaLattice.Proofs.IVC.Scheme.SevenGame
import ProtogaLattice.Proofs.FPrime.Key28Circuit
import ProtogaLattice.Proofs.Parameters.Adps16Gate
import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge
import ProtogaLattice.Proofs.IVC.Scheme.Lemma17
import ProtogaLattice.Proofs.Compression.Key.Binding

/-! # Radix-7 compression and transfer from opening knowledge -/

namespace ProtogaLattice.Exec.IVC.Key28

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane

set_option maxRecDepth 20000

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "K" => Fq2 Q 2
attribute [local instance] Circuit.fact_nonSquare_v1

variable {ℓz n : ℕ}
variable (A : Matrix (Fin 16) (Fin (2 ^ 18)) (NegaQ Q (2 ^ 6)))
  (L : Fin n → SpanLayout ℓz (2 ^ 18) (2 ^ 6))
  (cs : Fin n → FieldCCS (ZMod Q) (6 + 18) ℓz 4) (bound : Fin n → ℕ)
  (table : Fin n → Bool) (layout : Layout n)

noncomputable def withForm (p : ProtogaLattice.Compression.Verifier.Params (ZMod Q) K)
    (form : Fin p.claims → List K → ℕ → ℕ → ℕ → K) :=
  { p with matrixForm := form }

theorem error_withForm (p : ProtogaLattice.Compression.Verifier.Params (ZMod Q) K)
    (form : Fin p.claims → List K → ℕ → ℕ → ℕ → K) (vf : VerifierData (withForm p form)) :
    error vf = error (P := p) ⟨fun _ _ _ => 0, vf.columnVars, vf.zeros⟩ := by
  cases p
  unfold error tauError challengeError maxPublic
  rfl

noncomputable def compression :=
  Seven.params (E := K) A L cs bound table 4 4 layout

local notation "P" => compression A L cs bound table layout

def Fits (vf : VerifierData P) : Prop :=
  vf.columnVars = 2 ∧ (∀ c, (layout.witness c).vars ≤ 24) ∧
    (∀ c, bound c ≤ 24576) ∧ n ≤ 128 ∧ layout.spanVars ≤ 31

theorem error_le (vf : VerifierData P) (fit : Fits A L cs bound table layout vf) :
    error vf ≤ 1 / 2 ^ 120 := by
  let ref : VerifierData (params (E := K) A L cs bound table 4 4 layout) :=
    ⟨fun _ _ _ => 0, vf.columnVars, vf.zeros⟩
  obtain ⟨cv, cells, bounds, claims, span⟩ := fit
  have same : error vf = error ref := error_withForm (params (E := K) A L cs bound table 4 4 layout)
    (Seven.laneForm L cs) vf
  rw [same]
  exact v2Key28_compress_error_128 A L cs bound table 4 4 layout ref rfl (Fq2.card _ _)
    rfl rfl rfl rfl cv cells bounds claims span

open Circuit Lane Lane.CompressionKey Lane.CompressedArgument Lane.CompressedTranscript
attribute [local instance high] neZero_64

structure Config where
  commitment : Bytes
  setupPrefixes : Bytes
  layout : (steps : Fin 1 → ℕ) → Layout (claimCount steps)
  zeros : (Fin 1 → ℕ) → ℕ
  commitmentBytes : ℕ

def Config.key (cfg : Config) : KeyRecord :=
  ⟨2 ^ 18, 16, .recursive, cfg.commitment, cfg.setupPrefixes⟩

structure Wire where
  key : KeyRecord
  rank : ℕ
  commitment : Bytes
  kind : Word

abbrev Shape (n : ℕ) := LaneIVC Q 2 (2 ^ 6) (2 ^ 6) 16 6 18 n 4 3 1

variable (X : Shape ℓz) (cfg : Config) (wire : Wire)

abbrev lanes := fun _ : Fin 1 => X

def Gate : Prop :=
  cfg.key.Fits ∧ wire.key.Fits ∧ encodeVK2 wire.key = encodeVK2 cfg.key ∧
  checkKappa wire.key.kappa [wire.rank] = true ∧ wire.commitment.length = cfg.commitmentBytes ∧
  wire.kind = 15

def Bound : Prop :=
  wire.key = cfg.key ∧ wire.rank = 16 ∧ wire.kind = 15

theorem gate_bound (h : Gate cfg wire) : Bound cfg wire := by
  obtain ⟨hc, hw, he, hk, _, kind⟩ := h
  have key := encodeVK2_injective hw hc he
  rw [key] at hk
  exact ⟨key, (checkKappa_eq_true_iff _ _).mp hk _ (by simp), kind⟩

def setup (idx : X.idx = binEquiv 6) : SevenSetup (lanes X) where
  A := X.key
  key := fun _ => rfl
  idx := fun _ => idx
  gate := fun _ => Gate cfg wire
  lookups := 4
  rowVars := 4
  layout := cfg.layout
  columnVars := fun _ => 2
  zeros := cfg.zeros

variable (idx : X.idx = binEquiv 6)
local notation "G" => setup X cfg wire idx

structure LayoutFits (steps : Fin 1 → ℕ) : Prop where
  wf : WellFormed ((G).argParams steps)
  cells : ∀ i, ((cfg.layout steps).witness i).vars ≤ 24
  span : (cfg.layout steps).spanVars ≤ 31
  key : ∀ i, ((cfg.layout steps).witness i).vars - 6 ≤ (cfg.layout steps).keyBlockVars

def ReadyLayout : Prop :=
  ∀ steps : Fin 1 → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ 64) → LayoutFits X cfg wire idx steps

/-- Recursive rows of `crates/protogalattice/src/compress/akita.rs::PROTO_V2_SCHEDULES`. -/
def registeredRows : List (ℕ × ℕ) := [(26, 27), (27, 28), (28, 28)]

def registeredLayout (vars : ℕ) (steps : Fin 1 → ℕ) : Layout (claimCount steps) where
  witness i := ⟨i.val * 2^24, 24⟩
  counts i := ⟨2^25, Nat.clog 2 (2 * ((steps (claimAt steps i).1 - 1) * 384) + 1)⟩
  witnessVars := vars
  spanVars := Nat.clog 2 ((CompressedSchedule.longRuns (List.ofFn steps)).length * 2^24)
  keyBlockVars := 18

def registered (row : ℕ × ℕ) (commitment prefixes : Bytes) (size : ℕ) : Config where
  commitment := commitment
  setupPrefixes := prefixes
  commitmentBytes := size
  layout := registeredLayout row.1
  zeros steps := row.2 - (registeredLayout row.1 steps).spanVars - 2

theorem readyLayout_registered (hb : X.b = 4) (row : ℕ × ℕ) (hr : row ∈ registeredRows)
    (commitment prefixes : Bytes) (size : ℕ) :
    ReadyLayout X (registered row commitment prefixes size) wire idx := by
  intro steps hs
  have lower : 26 ≤ row.1 := by
    simp only [registeredRows, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl <;> decide
  have cap := Nat.pow_le_pow_right (n := 2) (by decide) lower
  have claims : claimCount steps ≤ 2 := by
    have := List.length_filter_le (fun c => decide (2 ≤ steps c)) (List.finRange 1)
    simp only [claimCount, claimList, List.length_append, List.length_map, List.length_finRange] at this ⊢
    omega
  let long := CompressedSchedule.longRuns (List.ofFn steps)
  have span : Nat.clog 2 (long.length * 2^24) ≤ 24 := by
    have len : long.length ≤ 1 := (List.length_filter_le _ _).trans (List.length_ofFn.le)
    apply Nat.clog_le_of_le_pow
    omega
  refine ⟨?_, fun _ => le_rfl, span.trans (by decide), fun _ => le_rfl⟩
  refine ⟨?_, ?_, fun _ => (by change 2^6 * 2^18 ≤ (2:ℕ)^24; decide), fun _ => Nat.zero_le _, ?_, ?_, span.trans (show 24 ≤ row.1 by omega)⟩
  · intro i
    apply CompressedSchedule.fits_of_inside (dvd_mul_left _ _)
    change i.val * 2^24 + 2^24 ≤ 2^row.1
    have hi : i.val < claimCount steps := i.isLt
    omega
  · intro i _
    let width := Nat.clog 2 (2 * ((steps (claimAt steps i).1 - 1) * 384) + 1)
    have hwidth : width ≤ 16 := by
      have := (hs (claimAt steps i).1).2
      apply Nat.clog_le_of_le_pow
      omega
    change Slice.Fits ⟨2^25, width⟩ row.1
    apply CompressedSchedule.fits_of_inside (pow_dvd_pow 2 (by change width ≤ 25; omega))
    change 2^25 + 2^width ≤ 2^row.1
    have := Nat.pow_le_pow_right (n := 2) (by decide) hwidth
    omega
  · intro i _
    change 2 * ((steps (claimAt steps i).1 - 1) * 128 * (X.b - 1)) + 1 ≤
      2 ^ Nat.clog 2 (2 * ((steps (claimAt steps i).1 - 1) * 384) + 1)
    rw [hb, Nat.mul_assoc _ 128]
    exact Nat.le_pow_clog (by decide) _
  · intro i tab
    obtain ⟨hi, _⟩ := List.getElem?_eq_some_iff.mp (CompressedSchedule.running_at steps i tab)
    have fit : (Slice.mk (i.val * 2^24) 24).Fits (Nat.clog 2 (long.length * 2^24)) := by
      apply CompressedSchedule.fits_of_inside (dvd_mul_left _ _)
      change i.val * 2^24 + 2^24 ≤ _
      rw [← Nat.succ_mul]
      exact (Nat.mul_le_mul_right _ hi).trans (Nat.le_pow_clog (by decide) _)
    exact fit.2

theorem premises (hb : X.b = 4) (hl : X.L = 64) (hd : X.dk.cs.degree = 7)
    (ready : ReadyLayout X cfg wire idx) : (G).Premises (1 / 2 ^ 120) := by
  refine ⟨by positivity, ?_⟩
  intro steps h
  have hs : ∀ c, 0 < steps c ∧ steps c ≤ 64 := fun c => ⟨(h c).1, (h c).2.trans hl.le⟩
  have fit := ready steps hs
  refine ⟨fit.wf, ?_, le_rfl, le_rfl, fit.key, ?_, ?_⟩
  · intro c _ count positive le zero
    have small : 2 ^ ((cfg.layout steps).witness c).vars < Q :=
      lt_of_le_of_lt (Nat.pow_le_pow_right (by decide) (fit.cells c)) (by decide)
    change count ≤ 2 ^ ((cfg.layout steps).witness c).vars at le
    exact (Nat.not_le.mpr (le.trans_lt small))
      (Nat.le_of_dvd positive ((ZMod.natCast_eq_zero_iff _ _).mp zero))
  · apply error_le (X.key.map RqC.toRq)
      (fun i => layOf (lanes X) (claimAt steps i).1)
      (fun i => privOf (lanes X) (claimAt steps i).1)
      (fun i => sevenBound (lanes X) steps (claimAt steps i).1)
      (fun i => (claimAt steps i).2) (cfg.layout steps)
    refine ⟨rfl, fit.cells, ?_, ?_, fit.span⟩
    · intro i
      have := (hs (claimAt steps i).1).2
      simp only [sevenBound, lanes, hb]
      omega
    · simp only [claimCount, claimList, List.length_append, List.length_map, List.length_finRange]
      have := List.length_filter_le (fun c => decide (2 ≤ steps c)) (List.finRange 1)
      rw [List.length_finRange] at this
      omega
  · intro c
    simp only [freshDegree, lanes, FqCCS.degree_toSpec, hb, hd, Fq2.card]
    norm_num [ProtogaLattice.Params.v1Modulus]

end ProtogaLattice.Exec.IVC.Key28
