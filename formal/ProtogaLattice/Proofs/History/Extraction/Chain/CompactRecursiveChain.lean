import ProtogaLattice.Proofs.History.Extraction.Adaptive.ChildStage
import ProtogaLattice.Proofs.Security.StateHash.SplitStateHash

/-!
# Table-free n-step recursive extraction chain with bounded width composition

Iterates `AdaptiveChildStage.successor_bounded` across `n` recursive extraction stages using
a deterministic polynomial output-length bound derived from `AdaptiveChildStage.computes`.
The resulting `n`-step `TapeMachine` profile avoids `Fintype.card τ`, coin-count `2^k`, and
per-seed lookup tables, with additive control growth from `StageProduct.parentProfile`.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactRecursiveChain

open Protocols.IVC LaneCost PhysicalBitProgram PhysicalRecursiveStage
open AdaptiveChildStage
open Polynomial (C X)

/-- Deterministic polynomial bounding `(bits (advance x)).length` in terms of `(bits x.1).length`. -/
noncomputable def stepWidthPoly (stepControl : ℕ) (stepTime : Polynomial ℕ) : Polynomial ℕ :=
  (X + 1 + stepTime * C stepControl).comp (2 * X + C (1 + maxOpeningBits))

theorem advance_bits_le {m : PhysicalPolynomial.Machine} {q : Polynomial ℕ}
    (run : ∀ x : Step, PhysicalPolynomial.Runs m (input x) (bits (advance x)) (q.eval (input x).length))
    (x : Step) :
    (bits (advance x)).length ≤ (stepWidthPoly (controlSize m.tm) q).eval (bits x.1).length := by
  have hlen : (bits (advance x)).length ≤ (PhysicalPolynomial.size m q).eval (input x).length :=
    PhysicalPolynomial.length_le (run x)
  have hin_raw := input_length_le x
  have hin : (input x).length ≤ (2 * X + C (1 + maxOpeningBits)).eval (bits x.1).length := by
    simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_X, Polynomial.eval_C]
    omega
  have hmono : (PhysicalPolynomial.size m q).eval (input x).length ≤
      (PhysicalPolynomial.size m q).eval ((2 * X + C (1 + maxOpeningBits)).eval (bits x.1).length) :=
    BytePipeline.monotone_eval (PhysicalPolynomial.size m q) hin
  rw [stepWidthPoly, Polynomial.eval_comp]
  exact hlen.trans hmono

/-- One-step control recurrence of `AdaptiveChildStage.boundedProfile`. -/
theorem boundedProfile_control (p ext : MachineProfile) (w : Polynomial ℕ)
    (stepControl : ℕ) (stepTime : Polynomial ℕ) :
    (boundedProfile p ext w stepControl stepTime).control =
      p.control + ext.control + stepControl + 154 := by
  dsimp only [boundedProfile, AdaptiveUpdateStage.boundedProfile,
    PhysicalChildFanout.childProfile, PhysicalChildFanout.profile,
    PhysicalTapeFanoutCost.profile, StageProduct.parentProfile,
    PhysicalExtractorReplay.profile]
  omega

/-- A finite-tape record producer state for recursive chain composition. -/
structure TapeState where
  Tape : Type
  fintype : Fintype Tape
  nonempty : Nonempty Tape
  enc : Encoding Tape
  record : Tape → Record

attribute [instance] TapeState.fintype TapeState.nonempty

/-- Advance a `TapeState` by one recursive fold extractor call on `k` coins. -/
noncomputable def TapeState.child (s : TapeState) (k : ℕ)
    (answer : s.Tape → (Fin k → Bool) → Opening (2^19)) : TapeState where
  Tape := s.Tape × (Fin k → Bool)
  fintype := inferInstance
  nonempty := inferInstance
  enc := childTape s.enc k
  record := fun u => advance (s.record u.1, answer u.1 u.2)

/-- An `n`-step chain of compact fold extractors starting from a `TapeState`. -/
inductive Chain : TapeState → ℕ → Type 1
  | nil (s : TapeState) : Chain s 0
  | cons {s : TapeState} {n : ℕ}
      (k : ℕ) (ext : MachineProfile) (run : Run (fun _ => k))
      (answer : s.Tape → (Fin k → Bool) → Opening (2^19))
      (admitted : ext.Admits (fun _ => k) run)
      (correct : ∀ t c, run (s.enc.encode t) c = openingEncoding.encode (answer t c))
      (rest : Chain (s.child k answer) n) :
      Chain s (n + 1)

namespace Chain

/-- Final `TapeState` reached after `n` recursive stages. -/
noncomputable def finalState : {s : TapeState} → {n : ℕ} → Chain s n → TapeState
  | s, _, .nil _ => s
  | _, _, .cons _ _ _ _ _ _ rest => rest.finalState

/-- Deterministic polynomial bound on encoded record length after `n` stages, independent of
tape cardinality and coin counts. -/
noncomputable def finalWidth (w : Polynomial ℕ) (stepControl : ℕ) (stepTime : Polynomial ℕ) :
    {s : TapeState} → {n : ℕ} → Chain s n → Polynomial ℕ
  | _, _, .nil _ => w
  | _, _, .cons _ _ _ _ _ _ rest =>
      rest.finalWidth ((stepWidthPoly stepControl stepTime).comp w) stepControl stepTime

/-- Table-free, tape-count-independent `MachineProfile` after `n` recursive stages. -/
noncomputable def finalProfile (base : MachineProfile) (w : Polynomial ℕ)
    (stepControl : ℕ) (stepTime : Polynomial ℕ) :
    {s : TapeState} → {n : ℕ} → Chain s n → MachineProfile
  | _, _, .nil _ => base
  | _, _, .cons _ ext _ _ _ _ rest =>
      rest.finalProfile (boundedProfile base ext w stepControl stepTime)
        ((stepWidthPoly stepControl stepTime).comp w) stepControl stepTime

/-- Sum of stage extractor controls plus step overhead across the `n` stages. -/
noncomputable def stageControlWeight (stepControl : ℕ) : {s : TapeState} → {n : ℕ} → Chain s n → ℕ
  | _, _, .nil _ => 0
  | _, _, .cons _ ext _ _ _ _ rest =>
      ext.control + stepControl + 154 + rest.stageControlWeight stepControl

/-- Exact finite control of the `n`-step table-free chain profile:
`base.control + ∑_{i<n} (ext_i.control + stepControl + 154)`,
with zero `Fintype.card`, zero `2^k`, and zero lookup-table terms. -/
theorem finalProfile_control (base : MachineProfile) (w : Polynomial ℕ)
    (stepControl : ℕ) (stepTime : Polynomial ℕ) :
    {s : TapeState} → {n : ℕ} → (ch : Chain s n) →
    (ch.finalProfile base w stepControl stepTime).control =
      base.control + ch.stageControlWeight stepControl
  | _, _, .nil _ => by
      simp [finalProfile, stageControlWeight]
  | _, _, .cons _ ext _ _ _ _ rest => by
      rw [finalProfile, rest.finalProfile_control, boundedProfile_control, stageControlWeight]
      ring

/-- Encoded record length after `n` stages remains bounded by the deterministic `finalWidth`
polynomial without depending on tape cardinality or coin counts. -/
theorem finalWidth_le {m : PhysicalPolynomial.Machine} {q : Polynomial ℕ}
    (step : ∀ x : Step, PhysicalPolynomial.Runs m (input x) (bits (advance x)) (q.eval (input x).length))
    (w : Polynomial ℕ) {s : TapeState} {n : ℕ} (ch : Chain s n)
    (sized : ∀ t, (bits (s.record t)).length ≤ w.eval (s.enc.encode t).length) :
    ∀ t, (bits (ch.finalState.record t)).length ≤
      (ch.finalWidth w (controlSize m.tm) q).eval (ch.finalState.enc.encode t).length := by
  induction ch generalizing w with
  | nil s =>
      exact sized
  | @cons s m' k ext run answer admitted correct rest ih =>
      apply ih ((stepWidthPoly (controlSize m.tm) q).comp w)
      intro u
      have hchild : (s.enc.encode u.1).length ≤ ((childTape s.enc k).encode u).length := by
        rcases u with ⟨t, c⟩
        rw [child_bytes, FramedMSIS.frame_length]; dsimp only; omega
      have h1 := advance_bits_le step (s.record u.1, answer u.1 u.2)
      have h2 : (bits (s.record u.1)).length ≤ w.eval ((childTape s.enc k).encode u).length :=
        (sized u.1).trans (BytePipeline.monotone_eval w hchild)
      have h3 := BytePipeline.monotone_eval (stepWidthPoly (controlSize m.tm) q) h2
      rw [Polynomial.eval_comp]
      exact h1.trans h3

theorem run_step {m : PhysicalPolynomial.Machine} {q : Polynomial ℕ}
    (fin : ∀ k, Finite (m.tm.Γ k))
    (step : ∀ x : Step, PhysicalPolynomial.Runs m (input x) (bits (advance x)) (q.eval (input x).length))
    (base : MachineProfile) (w : Polynomial ℕ)
    {s : TapeState} {n : ℕ} (ch : Chain s n)
    (sized : ∀ t, (bits (s.record t)).length ≤ w.eval (s.enc.encode t).length)
    (start : TapeMachine base s.enc raw (bits ∘ s.record)) :
    Nonempty (TapeMachine (ch.finalProfile base w (controlSize m.tm) q)
      ch.finalState.enc raw (bits ∘ ch.finalState.record)) := by
  induction ch generalizing base w with
  | nil s =>
      exact ⟨start⟩
  | @cons s m' k ext run answer admitted correct rest ih =>
      obtain ⟨l⟩ := inherit_tape s.nonempty k start
      obtain ⟨a⟩ := PhysicalExtractorReplay.replay_answer admitted correct
      obtain ⟨both⟩ := PhysicalChildFanout.pair l a
      let choose (u : s.Tape × (Fin k → Bool)) : Step := (s.record u.1, answer u.1 u.2)
      have producer : TapeMachine (PhysicalChildFanout.childProfile base ext) (childTape s.enc k) raw (input ∘ choose) :=
        ⟨both.machine, both.finiteAlphabet, both.control, both.steps, both.computes, both.expected⟩
      have hchild (u : s.Tape × (Fin k → Bool)) : (s.enc.encode u.1).length ≤ ((childTape s.enc k).encode u).length := by
        rcases u with ⟨t, c⟩
        rw [child_bytes, FramedMSIS.frame_length]; dsimp only; omega
      obtain ⟨nextMachine⟩ := AdaptiveUpdateStage.compose_bounded fin step
        (2 * w + C (1 + maxOpeningBits)) (fun u => by
          have hmono : w.eval (s.enc.encode u.1).length ≤ w.eval ((childTape s.enc k).encode u).length :=
            BytePipeline.monotone_eval w (hchild u)
          have hin := input_length_le (choose u)
          have hrec := sized u.1
          dsimp only [choose] at hin ⊢
          simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_C]
          omega) producer
      have nextSized (u : (s.child k answer).Tape) :
          (bits ((s.child k answer).record u)).length ≤
            ((stepWidthPoly (controlSize m.tm) q).comp w).eval ((s.child k answer).enc.encode u).length := by
        have h1 := advance_bits_le step (s.record u.1, answer u.1 u.2)
        have h2 : (bits (s.record u.1)).length ≤ w.eval ((childTape s.enc k).encode u).length :=
          (sized u.1).trans (BytePipeline.monotone_eval w (hchild u))
        have h3 := BytePipeline.monotone_eval (stepWidthPoly (controlSize m.tm) q) h2
        rw [Polynomial.eval_comp]
        exact h1.trans h3
      exact ih (boundedProfile base ext w (controlSize m.tm) q)
        ((stepWidthPoly (controlSize m.tm) q).comp w) nextSized nextMachine

end Chain

/-- Table-free `n`-step adaptive recursive extraction: one fixed step control and step time
polynomial suffice for every finite tape, every initial width bound `w`, and every `n`-step chain
of compact fold extractors, with zero `Fintype.card` or `2^k` multipliers, exact control formula,
and deterministic output-width bound `ch.finalWidth`. -/
theorem compact_chain : ∃ (stepControl : ℕ) (stepTime : Polynomial ℕ),
    ∀ (base : MachineProfile) (w : Polynomial ℕ) {s : TapeState} {n : ℕ} (ch : Chain s n),
      (∀ t, (bits (s.record t)).length ≤ w.eval (s.enc.encode t).length) →
      TapeMachine base s.enc raw (bits ∘ s.record) →
      Nonempty (TapeMachine (ch.finalProfile base w stepControl stepTime)
        ch.finalState.enc raw (bits ∘ ch.finalState.record)) ∧
      (∀ t, (bits (ch.finalState.record t)).length ≤
        (ch.finalWidth w stepControl stepTime).eval (ch.finalState.enc.encode t).length) ∧
      (ch.finalProfile base w stepControl stepTime).control =
        base.control + ch.stageControlWeight stepControl := by
  obtain ⟨m, q, fin, step⟩ := AdaptiveChildStage.computes
  refine ⟨controlSize m.tm, q, ?_⟩
  intro base w s n ch sized start
  exact ⟨ch.run_step fin step base w sized start,
    ch.finalWidth_le step w sized,
    ch.finalProfile_control base w (controlSize m.tm) q⟩

/-- Plugging a table-free `n`-step chain profile into `SplitStateHash.compact_split_recovery`
yields primitive reporter control `2 * (base.control + stageControlWeight + 2*k + 274) + 6`,
independent of tape cardinality and free of `2^256` or `3^256` seed tables. -/
theorem compact_split_chain_reporter_control
    (base : MachineProfile) (w : Polynomial ℕ) (stepControl : ℕ) (stepTime : Polynomial ℕ)
    {s : TapeState} {n : ℕ} (ch : Chain s n) (k : ℕ) :
    let ext := ch.finalProfile base w stepControl stepTime
    let reporter := CompactReporter.Repack.profile ext 257 k
    (FoldProjectionMachine.profileWithTape reporter reporter.tape).control =
      2 * (base.control + ch.stageControlWeight stepControl + 2 * k + 274) + 6 := by
  dsimp only
  rw [CompactKeyedHistory.primitive_control, ch.finalProfile_control]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.CompactRecursiveChain
