import W24CouplingReplay
import W24ReplayCountPresentation
import W24TerminalAnswer

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Coupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer SparseCoupling
open Work.Law (Stage stage)

noncomputable section

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

private theorem noEarlier (level g : ℕ) (ops : List (Op × ℕ)) (s : Replayer)
    (missing : s.derived.drawn.find? (fun x => x.1 == level && x.2.1 == g) = none)
    (quiet : squeezeOf level g ops = none)
    (ran : (runFrom pub proof messages ops s).1 = .ok ()) :
    (runFrom pub proof messages ops s).2.derived.drawn.find?
      (fun x => x.1 == level && x.2.1 == g) = none := by
  induction ops generalizing s with
  | nil => exact missing
  | cons pair ops ih =>
    obtain ⟨op, i⟩ := pair
    obtain ⟨stepped, rest⟩ := (runFrom_cons_fst pub proof messages _ _ _).mp ran
    rw [runFrom_cons_snd pub proof messages _ _ _ stepped]
    simp only [squeezeOf] at quiet
    cases found : op.drawsGroup level g with
    | some G => rw [found] at quiet; cases quiet
    | none =>
      rw [found, Option.none_or] at quiet
      apply ih _ _ quiet rest
      by_cases squeeze : ∃ l h G, op = .squeeze l h G
      · obtain ⟨l,h,G,rfl⟩ := squeeze
        obtain ⟨_, push⟩ := step_squeeze_drawn pub proof messages i l h G s stepped
        have neq : ¬ (l = level ∧ h = g) := by simpa [Op.drawsGroup] using found
        have diff : (l == level && h == g) = false := by simpa [beq_iff_eq] using neq
        rw [push, Array.find?_push, missing]
        simp [diff]
      · rw [step_drawn pub proof messages i op
          (fun l h G e => squeeze ⟨l,h,G,e⟩) s]
        exact missing

def squeezeIndex (j : Fin 7) (g : Fin (count j)) := Work.index (Work.start j) + 1 + g.val

private theorem first (j : Fin 7) (g : Fin (count j)) :
    squeezeOf j g ((skeleton (layout24 0 0)).zipIdx.take (squeezeIndex j g)) = none := by
  fin_cases j <;> fin_cases g <;> decide +kernel

variable {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed in
theorem sparseDraw {j : Fin 7} {cs : Fin (count j) → List Sparse}
    (recorded : Recorded pub proof messages j cs) (g : Fin (count j)) {cut : ℕ}
    (later : squeezeIndex j g + 1 ≤ cut) :
    drawnIn (Work.state pub proof messages cut) j g = (cs g).map (ambient (group j g)) ∧
      (cs g).length = (group j g).coordinates := by
  let i := squeezeIndex j g
  let s := Work.state pub proof messages i
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have quiet : squeezeOf j g (pub.ops.zipIdx.toList.take i) = none := by
    rw [← squeezeOf_erase, take_erase erased]
    exact first j g
  have ok := runFrom_take_ok pub proof messages _ cut _
    ((replay_none_iff pub pub.ops proof messages).mp replayed)
  obtain ⟨ok', _, eq⟩ := stateBefore_le pub proof messages pub.ops later ok
  obtain ⟨stepOk, next⟩ := stateBefore_succ pub proof messages pub.ops
    (squeezeOp layout scripted j g) ok'
  have missing : s.derived.drawn.find? (fun x => x.1 == j.val && x.2.1 == g.val) = none :=
    noEarlier _ _ _ _ (by simp [channelStart]) quiet
      (replay_step_ok pub proof messages replayed (squeezeOp layout scripted j g)).1
  have push := recorded g
  dsimp only at push
  constructor
  · have seen : (stateBefore pub proof messages pub.ops (i + 1)).derived.drawn.find?
        (fun x => x.1 == j.val && x.2.1 == g.val) =
      some (j.val,g.val,(cs g).map (ambient (group j g))) := by
      dsimp only [i, squeezeIndex, s, Work.state] at *
      rw [next, push, Array.find?_push, missing]
      simp
    unfold Work.state drawnIn
    rw [eq, find_drawn_grows (runFrom_grows pub proof messages _ _).drawn seen]
    rfl
  · obtain ⟨drawn, result, written⟩ := step_squeeze_values pub proof messages _ _ _ _ _ stepOk
    unfold foldChallenges at result
    obtain ⟨actual, sampled, rfl⟩ := Option.map_eq_some_iff.mp result
    unfold Work.state at push
    have same := written.symm.trans push
    have lengths := congrArg (fun a => a.back?.map (fun x => x.2.2.length)) same
    have : NeZero (group j g).degree := ⟨by fin_cases j <;> fin_cases g <;> decide⟩
    simpa [(sample_mem sampled).1] using lengths.symm

def cutAt (pub : Public) (j : Fin 7) :=
  if j.val < 6 then fusedIndex pub.layout j.val else pub.ops.size - 1

include layout scripted in
theorem cutAfter (j : Fin 7) (g : Fin (count j)) : squeezeIndex j g + 1 ≤ cutAt pub j := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]; rfl
  have size : pub.ops.size = (skeleton (layout24 0 0)).length := by
    rw [← erased, List.length_map, Array.length_toList]
  unfold cutAt
  rw [layout, size]
  change _ ≤ if j.val < 6 then fusedIndex (layout24 0 0) j.val else
    (skeleton (layout24 0 0)).length - 1
  fin_cases j <;> fin_cases g <;> decide +kernel

variable {E Wire : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
    (p : Path E Wire)
    (complete : p.rest.length = 568)
    (decoded : ∀ i : Stage, ∀ reply, p.reply (stage i) = some reply →
      Decoded pub proof messages i reply)

include layout scripted replayed complete decoded in
theorem sparseDecoded (j : Fin 7) :
    ∃ reply cs, p.reply (Work.start j) = some reply ∧
      (draws j).decoded reply (samples j cs) ∧ ∀ g : Fin (count j),
        drawnIn (Work.state pub proof messages (cutAt pub j)) j g = (cs g).map (ambient (group j g)) ∧
        (cs g).length = (group j g).coordinates := by
  have lo : 75 ≤ Work.start j := by fin_cases j <;> decide
  have hi : Work.start j < 568 := by fin_cases j <;> decide
  obtain ⟨i, at_⟩ := Work.Law.covered (Work.start j) lo hi
  have answered : ∃ reply, p.reply (Work.start j) = some reply := by
    have h : Work.start j < p.rest.length := complete.symm ▸ hi
    exact ⟨p.rest[Work.start j].1, by rw [Extract.Prefix.reply, List.getElem?_eq_getElem h]; rfl⟩
  obtain ⟨reply, got⟩ := answered
  have ok := decoded i reply (by rw [at_]; exact got)
  unfold Decoded at ok
  rw [sparse at_] at ok
  obtain ⟨cs, read, recd⟩ := ok
  exact ⟨reply, cs, got, read, fun g => sparseDraw layout scripted replayed recd g
    (cutAfter layout scripted j g)⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.sparseDraw
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.cutAfter
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.sparseDecoded

end
end ProtogaLattice.Akita.Fresh24.W24Link.Coupling
