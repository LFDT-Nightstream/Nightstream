import ProtogaLattice.Implementation.IVC.Scheme.Update.Adaptive.Stage

/-! # Carrying the selected setup through a recursive extractor call
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveChildStage

open Protocols.IVC LaneCost PhysicalBitProgram PhysicalRecursiveStage
open FoldProjectionMachine (frame)
open Polynomial (C)

abbrev Record := (setup : KeyInput) × StageProjection.Result (ComputedRecursiveUpdate.T setup.app (List.ofFn setup.seed))

def bits (r : Record) := frame (seedBits r.1.bytes) ((CanonicalStageWire.stage r.1.app (List.ofFn r.1.seed)).encode r.2)

abbrev Step := Record × Opening (2^19)
def input (x : Step) := frame (bits x.1) (openingEncoding.encode x.2)
def row (x : Step) : AdaptiveUpdateMachine.Input := ⟨x.1.1,x.1.2,x.2⟩
noncomputable def advance (x : Step) : Record :=
  ⟨x.1.1,PhysicalPendingUpdate.recordUpdate (x.1.1.app.scheme (List.ofFn x.1.1.seed))
    (x.1.1.app.relation (List.ofFn x.1.1.seed)) (x.1.2,x.2)⟩

def packet := Expr.input.fst.fst.frame (Expr.input.fst.snd.frame Expr.input.snd)

theorem packet_eval (x : Step) : packet.eval (input x) = AdaptiveUpdateMachine.source (row x) := by
  simp only [packet,Expr.eval,input,bits,Split.fst_frame,Split.snd_frame]
  rfl

theorem setup_eval (x : Step) : Expr.input.fst.fst.eval (input x) = seedBits x.1.1.bytes := by
  simp only [Expr.eval,input,bits,Split.fst_frame]

attribute [local irreducible] PhysicalPolynomial.Computes in
theorem computes : PhysicalPolynomial.Computes input (bits ∘ advance) := by
  have expr (e : Expr) : PhysicalPolynomial.Computes input (fun x => e.eval (input x)) :=
    PhysicalPolynomial.affine e.compileAtCost input
  have prep := (funext packet_eval) ▸ expr packet
  exact ((funext setup_eval) ▸ expr Expr.input.fst.fst).frame
    (prep.follow (AdaptiveUpdateMachine.computes.on row))

def maxOpeningBits : ℕ := 4294967304

theorem opening_length {n : ℕ} (o : Opening n) :
    (openingEncoding.encode o).length ≤ (2 * (n * (8 * 64)) + 1) * 8 := by
  cases o with
  | inl pair =>
    simp only [openingEncoding, openingBytes, seedBits_length, List.length_cons,
      List.length_append, RqC.length_encodeVec]
    omega
  | inr b =>
    simp only [openingEncoding, openingBytes, seedBits_length, List.length_cons,
      RqC.length_encodeVec]
    omega

theorem opening_bits_le (o : Opening (2^19)) : (openingEncoding.encode o).length ≤ maxOpeningBits :=
  opening_length o

theorem input_length_le (x : Step) : (input x).length ≤ 2 * (bits x.1).length + 1 + maxOpeningBits := by
  simp only [input, FramedMSIS.frame_length]
  have ho := opening_bits_le x.2
  omega

/-- Expected-time profile for a width-bounded child stage, independent of `Fintype.card τ * 2^k`. -/
noncomputable def boundedProfile (parent extractor : MachineProfile) (width : Polynomial ℕ)
    (control : ℕ) (time : Polynomial ℕ) :=
  AdaptiveUpdateStage.boundedProfile (PhysicalChildFanout.childProfile parent extractor)
    (2 * width + C (1 + maxOpeningBits)) control time

noncomputable def profile (parent extractor : MachineProfile) (tapes control : ℕ) (time : Polynomial ℕ) :=
  AdaptiveUpdateStage.profile (PhysicalChildFanout.childProfile parent extractor) tapes control time

/-- Tape-count-independent child-stage composition: given a deterministic polynomial bound `width`
on the encoded setup-and-record length, expected time avoids multiplying by `Fintype.card τ * 2^k`. -/
theorem successor_bounded : ∃ (control : ℕ) (time : Polynomial ℕ), ∀ {τ : Type} [Fintype τ] [Nonempty τ]
    (p ext : MachineProfile) (width : Polynomial ℕ) (tape : Encoding τ) (k : ℕ) (r : τ → Record)
    (run : Run (fun _ => k)) (answer : τ → (Fin k → Bool) → Opening (2^19)),
    (∀ t, (bits (r t)).length ≤ width.eval (tape.encode t).length) →
    TapeMachine p tape raw (bits ∘ r) → ext.Admits (fun _ => k) run →
    (∀ t c, run (tape.encode t) c = openingEncoding.encode (answer t c)) →
    Nonempty (TapeMachine (boundedProfile p ext width control time)
      (childTape tape k) raw (fun u => bits (advance (r u.1,answer u.1 u.2)))) := by
  obtain ⟨m,q,fin,step⟩ := computes
  refine ⟨controlSize m.tm,q,?_⟩
  intro τ _ _ p ext width tape k r run answer sized par admitted correct
  obtain ⟨l⟩ := inherit_tape ‹Nonempty τ› k par
  obtain ⟨a⟩ := PhysicalExtractorReplay.replay_answer admitted correct
  obtain ⟨both⟩ := PhysicalChildFanout.pair l a
  let choose (u : τ × (Fin k → Bool)) : Step := (r u.1,answer u.1 u.2)
  have producer : TapeMachine (PhysicalChildFanout.childProfile p ext) (childTape tape k) raw (input ∘ choose) :=
    ⟨both.machine,both.finiteAlphabet,both.control,both.steps,both.computes,both.expected⟩
  refine AdaptiveUpdateStage.compose_bounded fin step (2 * width + C (1 + maxOpeningBits)) (fun u => ?_) producer
  have hchild : (tape.encode u.1).length ≤ ((childTape tape k).encode u).length := by
    rcases u with ⟨t, c⟩
    rw [child_bytes, FramedMSIS.frame_length]; dsimp only; omega
  have hmono : width.eval (tape.encode u.1).length ≤ width.eval ((childTape tape k).encode u).length :=
    BytePipeline.monotone_eval width hchild
  have hin : (input (choose u)).length ≤ 2 * (bits (r u.1)).length + 1 + maxOpeningBits :=
    input_length_le (choose u)
  have hrec := sized u.1
  dsimp only [choose] at hin ⊢
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_ofNat, Polynomial.eval_C]
  omega

theorem successor : ∃ (control : ℕ) (time : Polynomial ℕ), ∀ {τ : Type} [Fintype τ] [Nonempty τ]
    (p ext : MachineProfile) (tape : Encoding τ) (k : ℕ) (r : τ → Record)
    (run : Run (fun _ => k)) (answer : τ → (Fin k → Bool) → Opening (2^19)),
    TapeMachine p tape raw (bits ∘ r) → ext.Admits (fun _ => k) run →
    (∀ t c, run (tape.encode t) c = openingEncoding.encode (answer t c)) →
    Nonempty (TapeMachine (profile p ext (Fintype.card τ * 2^k) control time)
      (childTape tape k) raw (fun u => bits (advance (r u.1,answer u.1 u.2)))) := by
  obtain ⟨m,q,fin,step⟩ := computes
  refine ⟨controlSize m.tm,q,?_⟩
  intro τ _ _ p ext tape k r run answer par admitted correct
  obtain ⟨l⟩ := inherit_tape ‹Nonempty τ› k par
  obtain ⟨a⟩ := PhysicalExtractorReplay.replay_answer admitted correct
  obtain ⟨both⟩ := PhysicalChildFanout.pair l a
  let choose (u : τ × (Fin k → Bool)) : Step := (r u.1,answer u.1 u.2)
  have producer : TapeMachine (PhysicalChildFanout.childProfile p ext) (childTape tape k) raw (input ∘ choose) :=
    ⟨both.machine,both.finiteAlphabet,both.control,both.steps,both.computes,both.expected⟩
  exact AdaptiveUpdateStage.compose fin step _ (by simp) producer

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveChildStage
