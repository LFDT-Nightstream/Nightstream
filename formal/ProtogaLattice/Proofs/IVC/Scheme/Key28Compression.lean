import ProtogaLattice.Implementation.Compression.Files.Key28Schedule
import ProtogaLattice.Implementation.IVC.Verifier.Final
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
  paramsBase 7 (E := K) A L cs bound table 4 4 layout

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
    (laneFormBase 7 L cs) vf
  rw [same]
  exact v2Key28_compress_error_128 A L cs bound table 4 4 layout ref rfl (Fq2.card _ _)
    rfl rfl rfl rfl cv cells bounds claims span

open Circuit Lane Lane.CompressionKey Lane.CompressedArgument Lane.CompressedTranscript
attribute [local instance high] neZero_64

structure Config (k : ℕ) where
  st : Fin k → Key28File.Statement
  vkBytes : Bytes
  ranks : Fin k → ℕ
  pp : Fin k → Key28File.State
  commitment : Bytes
  setupPrefixes : Bytes
  layout : (steps : Fin k → ℕ) → Layout (claimCount steps)
  zeros : (Fin k → ℕ) → ℕ
  commitmentBytes : ℕ

variable {k : ℕ} (X : Shape ℓz) (cfg : Config k) (wire : Bytes)

def Config.key (config : Config k) : Key28File.Key :=
  ⟨config.commitment, config.setupPrefixes, config.commitmentBytes,
    (config.layout (fun i => (config.st i).steps)).witnessVars⟩

def Gate (runs : Runs (lanes X k)) : Prop :=
  ∃ f, Key28File.read cfg.st cfg.key cfg.vkBytes cfg.ranks cfg.pp wire = some f ∧
    (∀ i, cfg.pp i = X.ppElems) ∧
    ∀ i, (runs i).steps = (cfg.st i).steps ∧
      List.ofFn (runs i).z0 = List.ofFn (cfg.st i).z0 ∧
      List.ofFn (runs i).zn = List.ofFn (cfg.st i).zn ∧
      (runs i).running = (f.parts i).running ∧ (runs i).fresh.1 = (f.parts i).commitment ∧
      (List.ofFn (runs i).fresh.2).take 4 = List.ofFn (f.parts i).input

def Bound : Prop :=
  ∃ f, Key28File.read cfg.st cfg.key cfg.vkBytes cfg.ranks cfg.pp wire = some f ∧
    (∀ i, cfg.pp i = X.ppElems) ∧
    decodeVK2 cfg.vkBytes = some cfg.key.record ∧ checkKappa 16 (List.ofFn cfg.ranks) = true ∧
    f.witness.2.val.length = cfg.commitmentBytes ∧ f.inverse.2.val.length = cfg.commitmentBytes ∧
    wire[3]? = some 15

theorem gate_bound {runs : Runs (lanes X k)} (h : Gate X cfg wire runs) : Bound X cfg wire := by
  obtain ⟨f, ok, pp, _⟩ := h
  exact ⟨f, ok, pp, Key28File.read_gate _ _ _ _ _ ok⟩

def Config.pinned (config : Config k) (Y : Shape ℓz) : Config k :=
  { config with vkBytes := Key28Transcript.key28Bytes, pp := fun _ => Y.ppElems }

section

variable (h8 : 4 + 4 < 2^ℓz) (seed : Bytes) (B : Block Q 4) (spans : List Span)
local notation "Y" => v2Key28LaneIVC h8 seed B spans

theorem verifyRegisteredBits_gate (S : RadixCompressSetup 7 (lanes Y k)) (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ cfg.st)).spanVars =
      Key28Schedule.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ cfg.st)))
    (verifyOpening : Key28File.VerifyOpening) (raw : List Bool) (runs : Runs (lanes Y k))
    (ok : Key28File.verifyRegisteredBits cfg.st cfg.key Key28Transcript.key28Bytes cfg.ranks
      h8 seed B spans S four span verifyOpening raw = some runs) :
    Gate Y (cfg.pinned Y) ((AdaptiveFoldGame.readOctets raw).getD []) runs := by
  obtain ⟨bs, octets, parsed⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨rf, checked, result⟩ := Option.bind_eq_some_iff.mp parsed
  have replayed := (Option.filter_eq_some_iff.mp checked).1
  have read := ((Key28File.replayRead_iff _ _ _ _ _ _ _).mp replayed).1
  cases result
  rw [octets]
  refine ⟨rf.file, read, fun _ => rfl, fun i => ⟨rfl, rfl, rfl, rfl, rfl, ?_⟩⟩
  let p := rf.file.parts i
  let st := cfg.st i
  let digest := Key28Transcript.key28StateHash (Y).ppElems st.steps st.z0 st.zn p.running
  change (List.ofFn (Fin.append p.input digest)).take 4 = List.ofFn p.input
  rw [List.ofFn_fin_append, List.take_left' (List.length_ofFn (f := p.input))]

end

def runningBound (steps : Fin k → ℕ) (c : Fin k) : ℕ :=
  (steps c - 1) * 128 * (X.b - 1)

def setup (idx : X.idx = binEquiv 6) : RadixCompressSetup 7 (lanes X k) where
  A := X.key
  key := fun _ => rfl
  idx := fun _ => idx
  boundFn := runningBound X
  gate := Gate X cfg wire
  lookups := 4
  rowVars := 4
  layout := cfg.layout
  columnVars := fun _ => 2
  zeros := cfg.zeros

section

variable (h8 : 4 + 4 < 2^ℓz) (B : Block Q 4) (spans : List Span) (raw : List Bool)
local notation "Y" => v2Key28LaneIVC h8 ScheduledFile.pinnedSeed B spans

def registeredSetup : RadixCompressSetup 7 (lanes Y k) :=
  setup Y (cfg.pinned Y) ((AdaptiveFoldGame.readOctets raw).getD []) rfl

theorem registeredSetup_lookups : (registeredSetup cfg h8 B spans raw).lookups = 4 := rfl

end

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
  legal : ∀ c, 0 < (cfg.st c).steps ∧ (cfg.st c).steps ≤ 64
  fits : LayoutFits X cfg wire idx (fun c => (cfg.st c).steps)

/-- Recursive rows of `crates/protogalattice/src/compress/akita.rs::PROTO_V2_SCHEDULES`. -/
abbrev registeredRows := Key28Schedule.registeredRows

def runningCount (steps : Fin k → ℕ) :=
  (CompressedSchedule.longRuns (List.ofFn steps)).length

def StockFits (row : ℕ × ℕ) (steps : Fin k → ℕ) : Prop :=
  row ∈ registeredRows ∧
  Key28Schedule.witnessLen (List.ofFn steps) ≤ 2^row.1 ∧
  Key28Schedule.tableSpan (List.ofFn steps) + 2 ≤ row.2

theorem pick_stockFits {steps : Fin k → ℕ} {row : ℕ × ℕ}
    (selected : Key28Schedule.pick (List.ofFn steps) = some row) : StockFits row steps := by
  unfold Key28Schedule.pick at selected
  split at selected
  · have ok := List.find?_some selected
    obtain ⟨w,v⟩ := of_decide_eq_true ok
    exact ⟨List.mem_of_find?_eq_some selected, (Nat.clog_le_iff_le_pow (by decide)).mp w, v⟩
  · contradiction

abbrev registeredLayout (row : ℕ × ℕ) (steps : Fin k → ℕ) := Key28Schedule.placedLayout row steps

def registered (st : Fin k → Key28File.Statement) (row : ℕ × ℕ)
    (commitment prefixes : Bytes) (size : ℕ) (vkBytes : Bytes) (ranks : Fin k → ℕ)
    (pp : Fin k → Key28File.State) : Config k where
  st := st
  vkBytes := vkBytes
  ranks := ranks
  pp := pp
  commitment := commitment
  setupPrefixes := prefixes
  commitmentBytes := size
  layout := registeredLayout row
  zeros steps := row.2 - (registeredLayout row steps).spanVars - 2

theorem claims_le (steps : Fin k → ℕ) (hk : k ≤ 64) : claimCount steps ≤ 128 := by
  rw [CompressedSchedule.claim_count]
  have h := List.length_filter_le (fun n => decide (2 ≤ n)) (List.ofFn steps)
  rw [List.length_ofFn] at h
  exact Nat.add_le_add hk (h.trans hk)

theorem stockFits_batch (steps : Fin k → ℕ) (row : ℕ × ℕ)
    (legal : ∀ i, steps i ≤ 64)
    (batch : (row = (26, 27) ∧ k = 1) ∨ (row = (27, 28) ∧ k ≤ 3) ∨
      (row = (28, 28) ∧ k ≤ 4) ∨ (row = (28, 28) ∧ k ≤ 16 ∧ ∀ i, steps i = 1)) :
    StockFits row steps := by
  have count : claimCount steps = k + runningCount steps := CompressedSchedule.claim_count steps
  have cap : Key28Schedule.witnessLen (List.ofFn steps) ≤ claimCount steps * 2^24 + runningCount steps * 2^17 :=
    Key28Schedule.witnessLen_le steps legal
  have len : runningCount steps ≤ k := (List.length_filter_le _ _).trans List.length_ofFn.le
  have span (h : runningCount steps ≤ 4) : Nat.clog 2 (runningCount steps * 2^24) + 2 ≤ 28 :=
    Nat.add_le_add_right (Nat.clog_le_of_le_pow (show runningCount steps * 2^24 ≤ 2^26 by omega)) 2
  rcases batch with ⟨rfl, hk⟩ | ⟨rfl, hk⟩ | ⟨rfl, hk⟩ | ⟨rfl, hk, one⟩
  · refine ⟨by decide, ?_, ?_⟩
    · change _ ≤ 2^26
      omega
    · have h : Nat.clog 2 (runningCount steps * 2^24) ≤ 25 := Nat.clog_le_of_le_pow (by omega)
      exact Nat.add_le_add_right h 2
  · exact ⟨by decide, show _ ≤ 2^27 by omega, span (by omega)⟩
  · exact ⟨by decide, show _ ≤ 2^28 by omega, span (by omega)⟩
  · have none : runningCount steps = 0 := by
      simp [runningCount, CompressedSchedule.longRuns, funext one]
    exact ⟨by decide, show _ ≤ 2^28 by omega, span (by omega)⟩

theorem readyLayout_stock (hb : X.b = 4) (lo : 1 ≤ k) (hi : k ≤ 64)
    (st : Fin k → Key28File.Statement) (row : ℕ × ℕ) (commitment prefixes : Bytes) (size : ℕ)
    (vkBytes : Bytes) (ranks : Fin k → ℕ) (pp : Fin k → Key28File.State)
    (hs : ∀ c, 0 < (st c).steps ∧ (st c).steps ≤ 64)
    (stock : StockFits row (fun c => (st c).steps)) :
    ReadyLayout X (registered st row commitment prefixes size vkBytes ranks pp) wire idx := by
  refine ⟨lo, hi, hs, ?_⟩
  let steps := fun c => (st c).steps
  let vars := row.1
  obtain ⟨mem, cap, inverse⟩ := stock
  have rowBound : row.2 ≤ 28 := by
    simp only [registeredRows, Key28Schedule.registeredRows, List.mem_cons, List.not_mem_nil, or_false] at mem
    rcases mem with rfl | rfl | rfl <;> decide
  have span : Nat.clog 2 (runningCount steps * 2^24) ≤ 31 := by
    change Nat.clog 2 (runningCount steps * 2^24) + 2 ≤ row.2 at inverse
    omega
  change Key28Schedule.witnessLen (List.ofFn steps) ≤ 2^vars at cap
  have base : claimCount steps * 2^24 ≤ 2^vars := by
    apply le_trans _ cap
    rw [Key28Schedule.witnessLen_eq]
    exact Key28Schedule.place_ge _ _
  have inside : Nat.clog 2 (runningCount steps * 2^24) ≤ vars := by
    have count : claimCount steps = k + runningCount steps := CompressedSchedule.claim_count steps
    apply Nat.clog_le_of_le_pow
    have le : runningCount steps ≤ claimCount steps := count.symm ▸ Nat.le_add_left _ _
    exact (Nat.mul_le_mul_right _ le).trans base
  refine ⟨?_, fun _ => le_rfl, span, fun _ => le_rfl⟩
  refine ⟨?_, ?_, fun _ => (by change 2^6 * 2^18 ≤ (2:ℕ)^24; decide), fun _ => Nat.zero_le _, ?_, ?_, inside⟩
  · intro i
    apply CompressedSchedule.fits_of_inside (dvd_mul_left _ _)
    change i.val * 2^24 + 2^24 ≤ 2^vars
    rw [← Nat.succ_mul]
    exact (Nat.mul_le_mul_right _ i.isLt).trans base
  · intro i tab
    apply CompressedSchedule.fits_of_inside (Key28Schedule.histogram_aligned _ _)
    exact (Key28Schedule.cursor_next steps i tab).le.trans ((Key28Schedule.cursor_le steps _).trans cap)
  · intro i _
    let n := steps (claimAt steps i).1
    change 2 * ((n - 1) * 128 * (X.b - 1)) + 1 ≤ 2 ^ Key28Schedule.countVars ((n - 1) * 384)
    rw [hb, Nat.mul_assoc]
    exact Nat.le_pow_clog (by decide) _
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
  intro runs gate h
  obtain ⟨_, _, _, parts⟩ := gate
  let steps := stepsOf runs
  have hs : ∀ c, 0 < steps c ∧ steps c ≤ 64 := fun c => ⟨(h c).1, (h c).2.trans hl.le⟩
  have eq : steps = fun i => (cfg.st i).steps := funext fun i => (parts i).1
  have fit : LayoutFits X cfg wire idx steps := eq.symm ▸ ready.fits
  refine ⟨fit.wf, ?_, le_rfl, le_rfl, fit.key, ?_, ?_⟩
  · exact fun c => lt_of_le_of_lt (Nat.pow_le_pow_right (by decide) (fit.cells c)) (by decide)
  · apply error_le (X.key.map RqC.toRq)
      (fun i => layOf (lanes X k) (claimAt steps i).1)
      (fun i => privOf (lanes X k) (claimAt steps i).1)
      (fun i => runningBound X steps (claimAt steps i).1)
      (fun i => (claimAt steps i).2) (cfg.layout steps)
    refine ⟨rfl, fit.cells, ?_, ?_, fit.span⟩
    · intro i
      have := (hs (claimAt steps i).1).2
      simp only [runningBound, hb]
      omega
    · exact claims_le steps ready.limit
  · intro c
    simp only [freshDegree, lanes, FqCCS.degree_toSpec, hb, hd, Fq2.card]
    norm_num [ProtogaLattice.Params.v1Modulus]

end ProtogaLattice.Exec.IVC.Key28
