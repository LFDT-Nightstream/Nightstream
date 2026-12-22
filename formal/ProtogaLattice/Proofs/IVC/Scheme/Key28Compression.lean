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

open Circuit Lane Lane.CompressionKey Lane.DirectFile Lane.CompressedArgument Lane.CompressedTranscript
attribute [local instance high] neZero_64

structure Config where
  commitment : Bytes
  setupPrefixes : Bytes
  layout : (steps : Fin 1 → ℕ) → Layout (claimCount steps)
  zeros : (Fin 1 → ℕ) → ℕ
  commitmentBytes : ℕ
  factored : Bool

def Config.key (cfg : Config) : KeyRecord :=
  ⟨2 ^ 18, 16, .recursive, cfg.commitment, cfg.setupPrefixes⟩

structure Wire where
  key : KeyRecord
  rank : ℕ
  commitment : Bytes
  kind : Word
  start : Sponge

abbrev Shape (n : ℕ) := LaneIVC Q 2 (2 ^ 6) (2 ^ 6) 16 6 18 n 4 3 1

variable (X : Shape ℓz) (cfg : Config) (wire : Wire)

abbrev lanes := fun _ : Fin 1 => X

def key28RunWords (p : RunProof X) : List Word :=
  List.ofFn X.ppElems ++ [Fin.ofNat Q p.steps, 2^18, 4] ++
    (if 2 ≤ p.steps then laneAccElems 2 p.running else []) ++
    vecElems p.fresh.1 ++ List.ofFn p.fresh.2

def Config.profile (steps : Fin 1 → ℕ) : Profile :=
  ⟨[24], (cfg.layout steps).witnessVars, cfg.commitmentBytes⟩

def Config.kind : Word := Fin.ofNat Q (if cfg.factored then 17 else 16)

def Gate (runs : Runs (lanes X)) : Prop :=
  cfg.key.Fits ∧ wire.key.Fits ∧ encodeVK2 wire.key = encodeVK2 cfg.key ∧
  checkKappa wire.key.kappa [wire.rank] = true ∧ wire.commitment.length = cfg.commitmentBytes ∧
  ((runs 0).steps = 1 → wire.kind = cfg.kind ∧
    wire.start = freshOnlyStart (cfg.profile (stepsOf runs)) wire.key
      [key28RunWords X (runs 0)] wire.kind wire.commitment)

def Bound (runs : Runs (lanes X)) : Prop :=
    wire.key = cfg.key ∧ wire.rank = 16 ∧
    ((runs 0).steps = 1 → ∀ k : Word, k ≠ cfg.kind → ∀ ops,
      Diverged (runFrom wire.start ops).2
        (runFrom (freshOnlyStart (cfg.profile (stepsOf runs)) cfg.key
          [key28RunWords X (runs 0)] k wire.commitment) ops).2)

theorem gate_bound (runs : Runs (lanes X)) (h : Gate X cfg wire runs) :
    Bound X cfg wire runs := by
  obtain ⟨hc, hw, he, hk, _, hs⟩ := h
  have key := encodeVK2_injective hw hc he
  refine ⟨key, ?_, ?_⟩
  · rw [key] at hk
    exact (checkKappa_eq_true_iff _ _).mp hk _ (by simp)
  · intro one k ne ops
    rw [(hs one).2, key, (hs one).1]
    exact freshOnly_never_merges _ _ _ (Ne.symm ne) _ _

def setup (idx : X.idx = binEquiv 6) : SevenSetup (lanes X) where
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

structure LayoutFits (steps : Fin 1 → ℕ) : Prop where
  wf : WellFormed ((G).argParams steps)
  cells : ∀ i, ((cfg.layout steps).witness i).vars ≤ 24
  span : (cfg.layout steps).spanVars ≤ 31
  key : ∀ i, ((cfg.layout steps).witness i).vars - 6 ≤ (cfg.layout steps).keyBlockVars

def ReadyLayout : Prop :=
  ∀ steps : Fin 1 → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ 64) → LayoutFits X cfg wire idx steps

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
