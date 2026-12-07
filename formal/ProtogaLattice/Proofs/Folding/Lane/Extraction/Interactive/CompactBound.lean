import ProtogaLattice.Proofs.Folding.Lane.Extraction.Scan.Time
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.BoundedInputs
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Machine.Cost

/-!
# Table-free public-coin fold extractor bounds over the sequential scan

Eliminates `TapeTable`'s exponential lookup-table finite control from `FoldMachine.profile`
for any compact TM2 driver executing `ShortScan` over an admitted prover's replay machine.
Proves both:
- `interactive_fold` with table-free finite control `play.control + driverControl` at the
  per-input worst-case step factor `Replay.maxCalls`, and
- `ExperimentInteractiveFold` with the same table-free finite control `play.control + driverControl`
  and experiment-averaged expected step count `≤ 29,772 * (replayBudget + shifted perCall) + shifted overhead`
  over `(y ∈ paths, b ∈ Coins)`, matching `ShortScan.mean_calls ≤ 29,772` (ACK21).
-/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.CompactBound

open Protocols.IVC AdaptiveFoldGame Finset Fintype
open scoped BigOperators

attribute [local irreducible] paths Replay.maxCalls ShortExtraction.width

/-- A supplied TM2 computing the short-scan output within pointwise and trace-based time bounds. -/
structure CompactDriver {bits : ℕ → ℕ} (wire : Wire) (choose play : MachineProfile)
    (A : Prover bits) (driverControl : ℕ) (perCall overhead : Polynomial ℕ) where
  replay : Run (fun _ => 0)
  replayCert : ExpectedTime play.time (fun _ => 0) replay
  replayControl : controlSize replayCert.machine.tm ≤ play.control
  replayExact : ∀ seed r (y : ↥paths),
    Replay.read (bits := bits) wire replay seed r y.val = some (transcript (A.strategy seed r) y.val)
  extract : Run (fun _ => ShortExtraction.width)
  machine : Turing.TM2ComputableAux (Option Bool) Bool
  finiteAlphabet : ∀ k, Finite (machine.tm.Γ k)
  control : controlSize machine.tm ≤ play.control + driverControl
  steps : List Bool → ShortExtraction.Coins → ℕ
  computes : ∀ x b, Nonempty (Turing.TM2OutputsInTime machine.tm
    ((machineInput x (List.ofFn b)).map machine.inputAlphabet.symm)
    (some ((extract x b).map machine.outputAlphabet.symm)) (steps x b))
  agrees : ∀ x, x.length ≤ BoundedInputs.cap wire choose → ∀ b,
    extract x b = ShortExtraction.extract wire A x b
  perInputSteps : ∀ x b,
    steps x b ≤
      Replay.maxCalls * ((Replay.replayBudget (Replay.pathWidth wire) play + perCall).eval x.length) +
      overhead.eval x.length
  traceSteps : ∀ (seed : List UInt8) (r : Fin (bits (seedBits seed).length) → Bool)
      (y : ↥paths) (b : ShortExtraction.Coins),
    let x := Replay.input (bits := bits) wire seed r y.val
    steps x b ≤
      Replay.transitions wire A (play := play) replayCert seed r y b +
      (Replay.traceFor A seed r y b).length * perCall.eval x.length +
      overhead.eval x.length

/-- Table-free per-input `MachineProfile` for `CompactDriver`: finite control is
`play.control + driverControl` (free of `TapeTable`), while per-input time retains `Replay.maxCalls`
because fixed rare accepting paths can trigger up to `maxCalls` retries. -/
noncomputable def worstCaseProfile (wire : Wire) (play : MachineProfile)
    (driverControl : ℕ) (perCall overhead : Polynomial ℕ) : MachineProfile where
  control := play.control + driverControl
  tape := Polynomial.C ShortExtraction.width
  time :=
    Polynomial.C Replay.maxCalls * (Replay.replayBudget (Replay.pathWidth wire) play + perCall) +
      overhead

/-- Experiment-averaged expected-time polynomial over `(y ∈ paths, b ∈ Coins)` for a
`CompactDriver`, achieving the proved `29,772` expected-query coefficient of `ShortScan.mean_calls`. -/
noncomputable def experimentTimePoly (wire : Wire) (play : MachineProfile)
    (perCall overhead : Polynomial ℕ) : Polynomial ℕ :=
  Polynomial.C 29772 *
      (Replay.replayBudget (Replay.pathWidth wire) play +
        perCall.comp (Polynomial.X + Polynomial.C (Replay.pathWidth wire))) +
    overhead.comp (Polynomial.X + Polynomial.C (Replay.pathWidth wire))

/-- Experiment-averaged public-coin fold extraction: a single TM2 extractor with finite control
`≤ control` and coin tape `ShortExtraction.width` achieves extraction loss `≤ ε` and expected
machine transitions over `(y ∈ paths, b ∈ Coins)` bounded by `meanTime` at every setup and prover tape. -/
def ExperimentInteractiveFold (wire : Wire) (choose play : MachineProfile)
    (control : ℕ) (meanTime : Polynomial ℕ) (ε : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Prover bits), A.admitted wire choose play →
    ∃ (E : Run (fun _ => ShortExtraction.width))
      (M : Turing.TM2ComputableAux (Option Bool) Bool)
      (steps : List Bool → ShortExtraction.Coins → ℕ),
      (∀ k, Finite (M.tm.Γ k)) ∧
      controlSize M.tm ≤ control ∧
      (∀ x b, Nonempty (Turing.TM2OutputsInTime M.tm
        ((machineInput x (List.ofFn b)).map M.inputAlphabet.symm)
        (some ((E x b).map M.outputAlphabet.symm)) (steps x b))) ∧
      advantage wire A E ≤ ε ∧
      ∀ (seed : List UInt8) (r : Fin (bits (seedBits seed).length) → Bool) (reference : Path),
        (𝔼 y : ↥paths, 𝔼 b : ShortExtraction.Coins,
          (steps (Replay.input (bits := bits) wire seed r y.val) b : ℝ)) ≤
          ((meanTime.eval (Replay.input (bits := bits) wire seed r reference).length : ℕ) : ℝ)

theorem worstCaseProfile_control (wire : Wire) (play : MachineProfile)
    (driverControl : ℕ) (perCall overhead : Polynomial ℕ) :
    (worstCaseProfile wire play driverControl perCall overhead).control =
      play.control + driverControl := rfl

theorem replay_list_steps_le {bits : ℕ → ℕ} (wire : Wire) {play : MachineProfile}
    {replay : Run (fun _ => 0)} (cert : ExpectedTime play.time (fun _ => 0) replay)
    (seed : List UInt8) (r : Fin (bits (seedBits seed).length) → Bool)
    (reference : Path) (queries : List ↥paths) :
    (queries.map (fun q => cert.steps (Replay.input (bits := bits) wire seed r q.val) Fin.elim0)).sum ≤
      queries.length *
        (Replay.replayBudget (Replay.pathWidth wire) play).eval
          (Replay.input (bits := bits) wire seed r reference).length := by
  have single (q : ↥paths) :
      cert.steps (Replay.input (bits := bits) wire seed r q.val) Fin.elim0 ≤
        (Replay.replayBudget (Replay.pathWidth wire) play).eval
          (Replay.input (bits := bits) wire seed r reference).length := by
    have h1 := Replay.one_tape (profile := play) cert (Replay.input (bits := bits) wire seed r q.val)
    have h2 := BytePipeline.monotone_eval play.time (Replay.path_input_le wire seed r reference q)
    simpa only [Replay.replayBudget, Polynomial.eval_comp, Polynomial.eval_add,
      Polynomial.eval_X, Polynomial.eval_C] using h1.trans h2
  induction queries with
  | nil => simp
  | cons q qs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
      simpa only [Nat.add_comm] using Nat.add_le_add (single q) ih

theorem driver_admits_worstCase {bits : ℕ → ℕ} {wire : Wire} {choose play : MachineProfile}
    {A : Prover bits} {driverControl : ℕ} {perCall overhead : Polynomial ℕ}
    (d : CompactDriver wire choose play A driverControl perCall overhead) :
    (worstCaseProfile wire play driverControl perCall overhead).Admits
      (fun _ => ShortExtraction.width) d.extract := by
  refine ⟨fun _ => by simp only [worstCaseProfile, Polynomial.eval_C]; exact le_rfl, ?_⟩
  refine ⟨⟨d.machine, d.finiteAlphabet, d.steps, d.computes, ?_⟩, d.control⟩
  intro x
  have hbound (b : ShortExtraction.Coins) :
      d.steps x b ≤ (worstCaseProfile wire play driverControl perCall overhead).time.eval x.length := by
    simpa only [worstCaseProfile, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C] using
      d.perInputSteps x b
  calc
    ∑ b : ShortExtraction.Coins, d.steps x b
        ≤ ∑ _b : ShortExtraction.Coins,
            (worstCaseProfile wire play driverControl perCall overhead).time.eval x.length :=
          Finset.sum_le_sum fun b _ => hbound b
    _ = Fintype.card ShortExtraction.Coins *
          (worstCaseProfile wire play driverControl perCall overhead).time.eval x.length := by
          rw [Finset.sum_const, Finset.card_univ, smul_eq_mul]
    _ = (worstCaseProfile wire play driverControl perCall overhead).time.eval x.length *
          2 ^ ShortExtraction.width := by
          rw [Nat.mul_comm]
          congr 1
          change Fintype.card (Fin ShortExtraction.width → Bool) = 2 ^ ShortExtraction.width
          rw [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]

theorem driver_experiment_mean_steps {bits : ℕ → ℕ} {wire : Wire} {choose play : MachineProfile}
    {A : Prover bits} {driverControl : ℕ} {perCall overhead : Polynomial ℕ}
    (d : CompactDriver wire choose play A driverControl perCall overhead)
    (seed : List UInt8) (r : Fin (bits (seedBits seed).length) → Bool) (reference : Path) :
    (𝔼 y : ↥paths, 𝔼 b : ShortExtraction.Coins,
      (d.steps (Replay.input (bits := bits) wire seed r y.val) b : ℝ)) ≤
      (((experimentTimePoly wire play perCall overhead).eval
        (Replay.input (bits := bits) wire seed r reference).length : ℕ) : ℝ) := by
  have : Nonempty ↥paths := paths_nonempty.to_subtype
  let refLen := (Replay.input (bits := bits) wire seed r reference).length
  let unit : ℕ :=
    (Replay.replayBudget (Replay.pathWidth wire) play +
      perCall.comp (Polynomial.X + Polynomial.C (Replay.pathWidth wire))).eval refLen
  let oh : ℕ := (overhead.comp (Polynomial.X + Polynomial.C (Replay.pathWidth wire))).eval refLen
  have per (y : ↥paths) (b : ShortExtraction.Coins) :
      d.steps (Replay.input (bits := bits) wire seed r y.val) b ≤
        (Replay.traceFor A seed r y b).length * unit + oh := by
    have ht := d.traceSteps seed r y b
    have htr : Replay.transitions wire A (play := play) d.replayCert seed r y b ≤
        (Replay.traceFor A seed r y b).length *
          (Replay.replayBudget (Replay.pathWidth wire) play).eval refLen :=
      replay_list_steps_le wire d.replayCert seed r reference (Replay.traceFor A seed r y b)
    have hlen := Replay.path_input_le wire seed r reference y
    have hpc : perCall.eval (Replay.input (bits := bits) wire seed r y.val).length ≤
        (perCall.comp (Polynomial.X + Polynomial.C (Replay.pathWidth wire))).eval refLen := by
      simpa only [refLen, Polynomial.eval_comp, Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_C] using
        BytePipeline.monotone_eval perCall hlen
    have hoh : overhead.eval (Replay.input (bits := bits) wire seed r y.val).length ≤ oh := by
      simpa only [oh, refLen, Polynomial.eval_comp, Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_C] using
        BytePipeline.monotone_eval overhead hlen
    have hunit : unit =
        (Replay.replayBudget (Replay.pathWidth wire) play).eval refLen +
          (perCall.comp (Polynomial.X + Polynomial.C (Replay.pathWidth wire))).eval refLen := by
      simp only [unit, Polynomial.eval_add]
    have hmul : (Replay.traceFor A seed r y b).length *
          perCall.eval (Replay.input (bits := bits) wire seed r y.val).length ≤
        (Replay.traceFor A seed r y b).length *
          (perCall.comp (Polynomial.X + Polynomial.C (Replay.pathWidth wire))).eval refLen :=
      Nat.mul_le_mul_left _ hpc
    rw [hunit, Nat.mul_add]
    exact ht.trans (Nat.add_le_add (Nat.add_le_add htr hmul) hoh)
  have hmean : (𝔼 y : ↥paths, 𝔼 b : ShortExtraction.Coins,
      (d.steps (Replay.input (bits := bits) wire seed r y.val) b : ℝ)) ≤
      29772 * (unit : ℝ) + (oh : ℝ) := by
    calc
      (𝔼 y : ↥paths, 𝔼 b : ShortExtraction.Coins,
          (d.steps (Replay.input (bits := bits) wire seed r y.val) b : ℝ))
          ≤ 𝔼 y : ↥paths, 𝔼 b : ShortExtraction.Coins,
              (((Replay.traceFor A seed r y b).length : ℝ) * (unit : ℝ) + (oh : ℝ)) :=
            expect_le_expect fun y _ => expect_le_expect fun b _ => by
              exact_mod_cast per y b
      _ = (𝔼 y : ↥paths, 𝔼 b : ShortExtraction.Coins,
            ((Replay.traceFor A seed r y b).length : ℝ)) * (unit : ℝ) + (oh : ℝ) := by
            simp_rw [expect_add_distrib, ← Finset.expect_mul, Fintype.expect_const]
      _ ≤ 29772 * (unit : ℝ) + (oh : ℝ) :=
            add_le_add (mul_le_mul_of_nonneg_right (Replay.trace_mean A seed r) (Nat.cast_nonneg _)) le_rfl
  have heval :
      (((experimentTimePoly wire play perCall overhead).eval refLen : ℕ) : ℝ) =
        29772 * (unit : ℝ) + (oh : ℝ) := by
    simp only [experimentTimePoly, unit, oh, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C,
      Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat]
  rw [heval]
  exact hmean

/-- Any uniform `CompactDriver` family over admitted provers yields both:
1. table-free `interactive_fold` with finite control `play.control + driverControl` (replacing
   `FoldMachine.profile`'s exponential `TapeTable` control), and
2. `ExperimentInteractiveFold` achieving the `29,772`-call expected-time polynomial
   `experimentTimePoly` over `(y ∈ paths, b ∈ Coins)` with loss `ShortExtraction.loss < 1 / 2^119`. -/
theorem interactive_fold_compact (wire : Wire) (choose play : MachineProfile)
    (driverControl : ℕ) (perCall overhead : Polynomial ℕ)
    (driver : ∀ (bits : ℕ → ℕ) (A : Prover bits), A.admitted wire choose play →
      CompactDriver wire choose play A driverControl perCall overhead) :
    interactive_fold wire choose play
      (worstCaseProfile wire play driverControl perCall overhead) ShortExtraction.loss ∧
    ExperimentInteractiveFold wire choose play (play.control + driverControl)
      (experimentTimePoly wire play perCall overhead) ShortExtraction.loss ∧
    ShortExtraction.loss < 1 / 2 ^ 119 := by
  refine ⟨?_, ?_, ShortExtraction.loss_lt⟩
  · intro bits A admitted
    let d := driver bits A admitted
    exact ⟨_, d.extract, driver_admits_worstCase d,
      BoundedInputs.short_loss wire choose play A admitted d.extract d.agrees⟩
  · intro bits A admitted
    let d := driver bits A admitted
    exact ⟨d.extract, d.machine, d.steps, d.finiteAlphabet, d.control, d.computes,
      BoundedInputs.short_loss wire choose play A admitted d.extract d.agrees,
      driver_experiment_mean_steps d⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.CompactBound
