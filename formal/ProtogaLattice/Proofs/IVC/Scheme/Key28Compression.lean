import ProtogaLattice.Proofs.Compression.Argument.ScheduledLayout
import ProtogaLattice.Proofs.IVC.Scheme.SevenGame
import ProtogaLattice.Proofs.FPrime.Key28Circuit
import ProtogaLattice.Proofs.Parameters.Adps16Gate
import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge
import ProtogaLattice.Proofs.IVC.Scheme.Lemma17
import ProtogaLattice.Proofs.Compression.Transcript.Key28SendFile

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

structure Config (k : ℕ) where
  st : Fin k → Key28File.Statement
  commitment : Bytes
  setupPrefixes : Bytes
  layout : (steps : Fin k → ℕ) → Layout (claimCount steps)
  zeros : (Fin k → ℕ) → ℕ
  commitmentBytes : ℕ

abbrev Shape (n : ℕ) := LaneIVC Q 2 (2 ^ 6) (2 ^ 6) 16 6 18 n 4 3 1

variable {k : ℕ} (X : Shape ℓz) (cfg : Config k) (wire : Bytes)

def Config.key (config : Config k) : Key28File.Key :=
  ⟨config.commitment, config.setupPrefixes, config.commitmentBytes,
    (config.layout (fun i => (config.st i).steps)).witnessVars⟩

abbrev lanes (count : ℕ) := fun _ : Fin count => X

def Gate (runs : Runs (lanes X k)) : Prop :=
  ∃ f, Key28File.read cfg.st cfg.key (fun _ => X.ppElems) wire = some f ∧
    ∀ i, (runs i).steps = (cfg.st i).steps ∧
      List.ofFn (runs i).z0 = List.ofFn (cfg.st i).z0 ∧
      List.ofFn (runs i).zn = List.ofFn (cfg.st i).zn ∧
      (runs i).running = (f.parts i).running ∧ (runs i).fresh.1 = (f.parts i).commitment ∧
      (List.ofFn (runs i).fresh.2).take 4 = List.ofFn (f.parts i).input

def Bound : Prop :=
  ∃ f, Key28File.read cfg.st cfg.key (fun _ => X.ppElems) wire = some f ∧
    decodeVK2 f.vk.2.val = some cfg.key.record ∧ checkKappa 16 f.ranks = true ∧
    f.witness.2.val.length = cfg.commitmentBytes ∧ f.inverse.2.val.length = cfg.commitmentBytes ∧
    wire[3]? = some 15

theorem gate_bound {runs : Runs (lanes X k)} (h : Gate X cfg wire runs) : Bound X cfg wire := by
  obtain ⟨f, ok, _⟩ := h
  exact ⟨f, ok, Key28File.read_gate _ _ _ ok⟩

def setup (idx : X.idx = binEquiv 6) : SevenSetup (lanes X k) where
  A := X.key
  key := fun _ => rfl
  idx := fun _ => idx
  gate := Gate X cfg wire
  lookups := 4
  rowVars := 4
  layout := cfg.layout
  columnVars := fun _ => 2
  zeros := cfg.zeros

variable (idx : X.idx = binEquiv 6)
local notation "G" => setup X cfg wire idx

structure LayoutFits (steps : Fin k → ℕ) : Prop where
  wf : WellFormed ((G).argParams steps)
  cells : ∀ i, ((cfg.layout steps).witness i).vars ≤ 24
  span : (cfg.layout steps).spanVars ≤ 31
  key : ∀ i, ((cfg.layout steps).witness i).vars - 6 ≤ (cfg.layout steps).keyBlockVars

structure ReadyLayout : Prop where
  positive : 1 ≤ k
  limit : k ≤ 64
  fits : ∀ steps : Fin k → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ 64) → LayoutFits X cfg wire idx steps

/-- Recursive rows of `crates/protogalattice/src/compress/akita.rs::PROTO_V2_SCHEDULES`. -/
def registeredRows : List (ℕ × ℕ) := [(26, 27), (27, 28), (28, 28)]

def runningCount (steps : Fin k → ℕ) :=
  (CompressedSchedule.longRuns (List.ofFn steps)).length

def registeredLayout (vars : ℕ) (steps : Fin k → ℕ) : Layout (claimCount steps) where
  witness i := ⟨i.val * 2^24, 24⟩
  counts i := ⟨claimCount steps * 2^24 + i.val * 2^16, 16⟩
  witnessVars := max vars (Nat.clog 2 (claimCount steps * 2^24 + runningCount steps * 2^16))
  spanVars := Nat.clog 2 (runningCount steps * 2^24)
  keyBlockVars := 18

def registered (st : Fin k → Key28File.Statement) (row : ℕ × ℕ)
    (commitment prefixes : Bytes) (size : ℕ) : Config k where
  st := st
  commitment := commitment
  setupPrefixes := prefixes
  commitmentBytes := size
  layout := registeredLayout row.1
  zeros steps := row.2 - (registeredLayout row.1 steps).spanVars - 2

theorem claims_le (steps : Fin k → ℕ) (hk : k ≤ 64) : claimCount steps ≤ 128 := by
  rw [CompressedSchedule.claim_count]
  have h := List.length_filter_le (fun n => decide (2 ≤ n)) (List.ofFn steps)
  rw [List.length_ofFn] at h
  exact Nat.add_le_add hk (h.trans hk)

theorem readyLayout_registered_multi (hb : X.b = 4) (lo : 1 ≤ k) (hi : k ≤ 64)
    (st : Fin k → Key28File.Statement) (row : ℕ × ℕ) (commitment prefixes : Bytes) (size : ℕ) :
    ReadyLayout X (registered st row commitment prefixes size) wire idx := by
  refine ⟨lo, hi, ?_⟩
  intro steps hs
  let vars := (registeredLayout row.1 steps).witnessVars
  have cap : claimCount steps * 2^24 + runningCount steps * 2^16 ≤ 2^vars :=
    (Nat.le_pow_clog (by decide : 1 < 2) _).trans (Nat.pow_le_pow_right (by decide) (le_max_right _ _))
  have len : runningCount steps ≤ k := (List.length_filter_le _ _).trans List.length_ofFn.le
  have span : Nat.clog 2 (runningCount steps * 2^24) ≤ 30 := by
    apply Nat.clog_le_of_le_pow
    exact Nat.mul_le_mul_right (2^24) (len.trans hi)
  have inside : Nat.clog 2 (runningCount steps * 2^24) ≤ vars := by
    have count : claimCount steps = k + runningCount steps := CompressedSchedule.claim_count steps
    apply Nat.clog_le_of_le_pow
    have le : runningCount steps ≤ claimCount steps := count.symm ▸ Nat.le_add_left _ _
    exact (Nat.mul_le_mul_right _ le).trans ((Nat.le_add_right _ _).trans cap)
  refine ⟨?_, fun _ => le_rfl, span.trans (by decide), fun _ => le_rfl⟩
  refine ⟨?_, ?_, fun _ => (by change 2^6 * 2^18 ≤ (2:ℕ)^24; decide), fun _ => Nat.zero_le _, ?_, ?_, inside⟩
  · intro i
    apply CompressedSchedule.fits_of_inside (dvd_mul_left _ _)
    change i.val * 2^24 + 2^24 ≤ 2^vars
    rw [← Nat.succ_mul]
    exact (Nat.mul_le_mul_right _ i.isLt).trans ((Nat.le_add_right _ _).trans cap)
  · intro i tab
    obtain ⟨h, _⟩ := List.getElem?_eq_some_iff.mp (CompressedSchedule.running_at steps i tab)
    change i.val < runningCount steps at h
    change Slice.Fits ⟨claimCount steps * 2^24 + i.val * 2^16, 16⟩ vars
    apply CompressedSchedule.fits_of_inside
    · exact dvd_add (dvd_mul_of_dvd_right (pow_dvd_pow 2 (by decide : 16 ≤ 24)) _) (dvd_mul_left _ _)
    · change claimCount steps * 2^24 + i.val * 2^16 + 2^16 ≤ 2^vars
      rw [Nat.add_assoc, ← Nat.succ_mul]
      exact (Nat.add_le_add_left (Nat.mul_le_mul_right _ h) _).trans cap
  · intro i _
    change 2 * ((steps (claimAt steps i).1 - 1) * 128 * (X.b - 1)) + 1 ≤ 2^16
    have := (hs (claimAt steps i).1).2
    rw [hb]
    omega
  · intro i tab
    obtain ⟨h, _⟩ := List.getElem?_eq_some_iff.mp (CompressedSchedule.running_at steps i tab)
    change i.val < runningCount steps at h
    suffices fit : (Slice.mk (i.val * 2^24) 24).Fits (Nat.clog 2 (runningCount steps * 2^24)) from fit.2
    apply CompressedSchedule.fits_of_inside (dvd_mul_left _ _)
    change i.val * 2^24 + 2^24 ≤ 2 ^ Nat.clog 2 (runningCount steps * 2^24)
    rw [← Nat.succ_mul]
    exact (Nat.mul_le_mul_right _ h).trans (Nat.le_pow_clog (by decide) _)

theorem premises (hb : X.b = 4) (hl : X.L = 64) (hd : X.dk.cs.degree = 7)
    (ready : ReadyLayout X cfg wire idx) : (G).Premises (1 / 2 ^ 120) := by
  refine ⟨by positivity, ?_⟩
  intro steps h
  have hs : ∀ c, 0 < steps c ∧ steps c ≤ 64 := fun c => ⟨(h c).1, (h c).2.trans hl.le⟩
  have fit := ready.fits steps hs
  refine ⟨fit.wf, ?_, le_rfl, le_rfl, fit.key, ?_, ?_⟩
  · intro c _ count positive le zero
    have small : 2 ^ ((cfg.layout steps).witness c).vars < Q :=
      lt_of_le_of_lt (Nat.pow_le_pow_right (by decide) (fit.cells c)) (by decide)
    change count ≤ 2 ^ ((cfg.layout steps).witness c).vars at le
    exact (Nat.not_le.mpr (le.trans_lt small))
      (Nat.le_of_dvd positive ((ZMod.natCast_eq_zero_iff _ _).mp zero))
  · apply error_le (X.key.map RqC.toRq)
      (fun i => layOf (lanes X k) (claimAt steps i).1)
      (fun i => privOf (lanes X k) (claimAt steps i).1)
      (fun i => sevenBound (lanes X k) steps (claimAt steps i).1)
      (fun i => (claimAt steps i).2) (cfg.layout steps)
    refine ⟨rfl, fit.cells, ?_, ?_, fit.span⟩
    · intro i
      have := (hs (claimAt steps i).1).2
      simp only [sevenBound, lanes, hb]
      omega
    · exact claims_le steps ready.limit
  · intro c
    simp only [freshDegree, lanes, FqCCS.degree_toSpec, hb, hd, Fq2.card]
    norm_num [ProtogaLattice.Params.v1Modulus]

end ProtogaLattice.Exec.IVC.Key28
