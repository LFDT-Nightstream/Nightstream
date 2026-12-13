import W24TerminalNonce
import W24TerminalStages
import W24LinkPass
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentPage

/-! W24 terminal bridge adapted from Replay.JoinSlots,
SuperNeo #296 (`68b0b0d`, Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000
namespace ProtogaLattice.Akita.Fresh24.W24Terminal

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Link

noncomputable section

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

variable {s : Replayer} {b : Last} {supply : Supply} {n : ℕ}

def Decodes (s : Replayer) (r : Reply (CodeSlot E)) : Prop :=
  ∀ i,
    CodeSlot.kept64 (r (some (indexL i))) =
      some (challengesOf terminal (terminalChallengesIn s 6) i)

def Answers (s : Replayer) (r : Reply (CodeSlot E)) : Prop :=
  r none ∈ workZeros (CodeSlot E) bits ∧ Decodes s r

omit [DecidableEq E] in
theorem answer (h : Record E pub s full z b) : ∃ r : Reply (CodeSlot E), Answers s r := by
  obtain ⟨bytes, drawn⟩ := h.sampled
  unfold foldChallenges at drawn
  obtain ⟨cs, sampled, mapped⟩ := Option.map_eq_some_iff.mp drawn
  have each : ∀ i : Fin terminal.blocks, ∃ slot : CodeSlot E,
      CodeSlot.kept64 slot = some (challengesOf terminal (terminalChallengesIn s 6) i) := by
    intro i
    have inside : (i : ℕ) < cs.length := by rw [(sample_mem sampled).1]; exact i.isLt
    show ∃ slot : CodeSlot E, CodeSlot.kept64 slot = some
      (Poly.toRq 64 (Poly.ofSparse 64 ((drawnIn s 6 0).getD i [])))
    rw [← mapped, terminal_drawn rfl (by decide) cs inside]
    exact exists_kept64_drawn sampled (List.getElem_mem inside)
  choose slots decoded using each
  have size : 2 ^ bits ≤ Fintype.card (CodeSlot E) := by
    let f : Fin (2 ^ 131) → CodeSlot E := fun i =>
      ((slots ⟨0, by decide⟩).1, i, (slots ⟨0, by decide⟩).2.2)
    have inj : Function.Injective f := fun _ _ h => congrArg (fun x => x.2.1) h
    have card := Fintype.card_le_of_injective _ inj
    rw [Fintype.card_fin] at card
    exact (by decide : 2 ^ bits ≤ 2 ^ 131).trans card
  have wk : (workZeros (CodeSlot E) bits).Nonempty := by
    rw [← Finset.card_pos, workZeros_card]
    exact Nat.div_pos size (by decide)
  obtain ⟨u, paid⟩ := wk
  refine ⟨foldAnswer indexL slots u (fun _ => u), paid, fun i => ?_⟩
  rw [foldAnswer_some indexL.injective]
  exact decoded i

variable {Wire : Type} {read : Reader Wire} {d : Wire → Data E}

omit [DecidableEq E] in
theorem checks {p : Path E Wire} {r : Reply (CodeSlot E)}
    (h : Record E pub s full z b) (same : Matches supply full)
    (reads : Reads s b (d (p.wire 567))) (payload : (d (p.wire 568)).response = zSource terminal z)
    (valid : read.nonce (p.wire 567) < responseTries)
    (got : p.reply 567 = some r) (ok : Answers s r) :
    W24Link.terminalChecks supply read d p := by
  have eq := statement_eq (x := p.wire 567) (d := d) same h.point reads
  unfold W24Link.terminalChecks
  dsimp only
  rw [eq, reads.partials, payload]
  exact ⟨valid, h.short, r, got, ok.1, _, ok.2, h.equations.inner,
    h.equations.evaluation, h.equations.value⟩

omit [DecidableEq E] in
theorem pass {x y : Wire} (h : Record E pub s full z b) (same : Matches supply full)
    (reads : Reads s b (d x)) (payload : (d y).response = zSource terminal z)
    (valid : read.nonce x < responseTries) :
    Pass 567 568 x y (W24Link.terminalChecks supply read d) := by
  obtain ⟨r, ok⟩ := answer h
  refine (Pass.single 567 x y r).map fun p first last got => ?_
  exact checks h same (first.symm ▸ reads) (last.symm ▸ payload) (first.symm ▸ valid) got ok

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.answer
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.checks
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.pass

end
end ProtogaLattice.Akita.Fresh24.W24Terminal
