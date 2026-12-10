import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Link
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Soundness

/-!
# The run link closed: a valid run and an accepted close are an accepted whole run

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. A valid IVC run from
the start words, of a relation that refines the whole-run step, ends at a state whose words a close
reads. When the close accepts those words with the statement's final state, timestamp and memory
root, and the public checks bound the steps by `S_max · N`, the run is `WholeRun.Accepts`, unless a
state digest collides or the close's own binding fails (`Close`).

* `accepts_or_collision`: the run and the close accepted, or a state digest collision along the
  run, or the close's failure on the words after it.
* `sound_or_collision`: composed with `WholeRun.soundness`: an execution of the program from the
  run's initial state to the claimed final state, timestamp and root, or a collision among the
  run's chain inputs, or a bad challenge, or one of the two failures above.
-/

namespace ProtogaLattice.Protocols.Memory.WholeRun

open ProtogaLattice.Protocols.IVC

variable {E Digest σ W : Type} [CommRing E] {T : Types} (S : Scheme T)

/-- A valid run from the start words of a relation that refines the whole-run step with `n ≥ 1`
calls a witness, within the index budget and with `1 ≤ steps ≤ S_max · N`, whose last state's words
the close accepts with `final`, `finalTs` and `finalRoot`, is accepted by the whole-run check on its
first call's proposal with the statement of `steps` steps from `initial`; or a witness opens its
input state to other words with one state digest; or the close fails on the words after the run. -/
theorem accepts_or_collision {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {b : Binding E Digest σ W T.State} {n bound : ℕ} {read : T.Witness → RunStep σ W Digest}
    {Reach : Carry E Digest → Prop} (ref : StepRefines ctx app b n bound S.valid S.step read Reach)
    {startWords : W} (startDecode : b.decode startWords = startCarry ctx) (hn : 0 < n)
    {ws : List T.Witness} {z0 : T.State} {initial final : σ} {finalTs : ℕ} {finalRoot : Digest}
    {scan : Scan} {Close : σ × W → Prop} (run : S.ValidRun z0 ws)
    (start : z0 = b.digest initial startWords) (budget : ws.length * n ≤ bound)
    (steps : 1 ≤ ws.length * n ∧ ws.length * n ≤ ctx.plan.sMax * ctx.plan.n)
    (closes : ∀ x : σ × W, ws.foldl S.step z0 = b.digest x.1 x.2 →
      (close ctx (b.decode x.2) scan = some (finalTs, finalRoot) ∧ x.1 = final) ∨ Close x) :
    (∃ proposal, proposalOf read ws = some proposal ∧
      Accepts ctx app ⟨ws.length * n, initial, final, finalTs, finalRoot⟩ proposal (runOf read ws)
        scan) ∨
    LinkCollision read b (initial, startWords) ws ∨
    Close (wordsAfter read (initial, startWords) ws) := by
  have nonempty : ws ≠ [] := by
    rintro rfl
    simp at steps
  rcases final_or_collision S ref startDecode hn nonempty run start budget with
    ⟨proposal, first, carry, thread, fold, length⟩ | collision
  · rcases closes _ fold with ⟨closed, finalEq⟩ | failed
    · exact Or.inl ⟨proposal, first, length, steps, ⟨_, carry, closed⟩, finalEq ▸ thread⟩
    · exact Or.inr (Or.inr failed)
  · exact Or.inr (Or.inl collision)

/-- On a valid plan, such a run is an execution of the program from `initial` and the plan's
images to `final`, `finalTs` and `finalRoot`, or two of the run's chain inputs collide, or its one
challenge passes the product test while its multisets are not balanced; or a state digest collides
along the run, or the close fails on the words after it. -/
theorem sound_or_collision {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {b : Binding E Digest σ W T.State} {n bound : ℕ} {read : T.Witness → RunStep σ W Digest}
    {Reach : Carry E Digest → Prop} (valid : ctx.plan.Valid)
    (ref : StepRefines ctx app b n bound S.valid S.step read Reach)
    {startWords : W} (startDecode : b.decode startWords = startCarry ctx) (hn : 0 < n)
    {ws : List T.Witness} {z0 : T.State} {initial final : σ} {finalTs : ℕ} {finalRoot : Digest}
    {scan : Scan} {Close : σ × W → Prop} (run : S.ValidRun z0 ws)
    (start : z0 = b.digest initial startWords) (budget : ws.length * n ≤ bound)
    (steps : 1 ≤ ws.length * n ∧ ws.length * n ≤ ctx.plan.sMax * ctx.plan.n)
    (closes : ∀ x : σ × W, ws.foldl S.step z0 = b.digest x.1 x.2 →
      (close ctx (b.decode x.2) scan = some (finalTs, finalRoot) ∧ x.1 = final) ∨ Close x) :
    (∃ proposal, proposalOf read ws = some proposal ∧
      (Attests ctx app ⟨ws.length * n, initial, final, finalTs, finalRoot⟩ (runOf read ws) ∨
        RunCollision ctx (view proposal (runOf read ws) scan) ∨
        BadChallenge ctx (view proposal (runOf read ws) scan))) ∨
    LinkCollision read b (initial, startWords) ws ∨
    Close (wordsAfter read (initial, startWords) ws) := by
  rcases accepts_or_collision S ref startDecode hn run start budget steps closes with
    ⟨proposal, first, accepted⟩ | failed
  · exact Or.inl ⟨proposal, first, soundness valid accepted⟩
  · exact Or.inr failed

end ProtogaLattice.Protocols.Memory.WholeRun
