import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalTrace
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageCoupling
import NightstreamFPrime.Spec.Compression.Akita.Replay.PlanBits

/-! The readings of the pinned Akita code at each stage of the opening of `key20.aks` as functions
of the answers of an ideal sponge (Akita revision `d50f700`; ePrint 2026/1983, revision of
2026-11-23, Section 8.2 `[KECCAK]` and (146); `docs/akita-work/w20/design.md`, decision D3;
`Replay/CausalTrace.lean`, `Replay/JoinBits.lean`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Bits

/-- The work number `k` of a script of the layout `L`, at the index `i` of the skeleton, is a work
of the script at `i` with the entry `k` of the bits of the rule of the planner. -/
theorem work_of_scripted {L : Layout} {plan : Array Run} {ops : Array Op}
    (scripted : script L plan = .ok ops) {k i : ℕ}
    (found : (((skeleton L).zipIdx.filter fun x => isWork x.1).map (·.2))[k]? = some i) :
    ∃ site level bits, ops[i]? = some (.work site level bits) ∧ (planBits L)[k]? = some bits := by
  have same : (fun x : Op × ℕ => isWork x.1) = fun x => isWorkOp x.1 := by
    funext x
    cases x.1 <;> rfl
  rw [same, ← script_erase scripted, workIndices_erase] at found
  obtain ⟨-, site, level, bits, at_, entry⟩ := work_bits_at ops.toList 0 k i found
  rw [script_bits scripted] at entry
  rw [Nat.sub_zero, Array.getElem?_toList] at at_
  exact ⟨site, level, bits, at_, entry⟩

end Bits

section Skeleton

theorem Op.drawBytes_erase (op : Op) : op.erase.drawBytes = op.drawBytes := by cases op <;> rfl

theorem Op.erase_draw {op op' : Op} (draws : isDraw op' = true) (same : op.erase = op') :
    op = op' := by
  subst same
  cases op <;> first | rfl | cases draws

theorem poolBytes_ne_zero {len : ℕ} (positive : len ≠ 0) : poolBytes len ≠ 0 := by
  unfold poolBytes
  rw [ite_eq_right positive]
  exact Nat.mul_ne_zero (by decide)
    (Nat.ne_of_gt (Nat.lt_of_lt_of_le (Nat.pos_of_ne_zero positive) (Nat.le_add_right _ _)))

theorem slice_nil {α : Type} (l : List α) (c : ℕ) : (l.take c).drop c = [] :=
  List.drop_eq_nil_of_le (by rw [List.length_take]; exact Nat.min_le_left _ _)

end Skeleton

namespace Replayer

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- A step without a stop of a field draw: `decodePool` gives values on the squeezed bytes, and
the step appends them to the recorded values of the key and to the challenges. -/
theorem step_challenge_values (i : ℕ) (key : Key) (count : ℕ) (s : Replayer)
    (ran : (((step pub proof messages i (.challenge key count)).run).run s).1 = .ok ()) :
    ∃ values, decodePool (s.sponge.squeeze (poolBytes (2 * count))).1 count = some values ∧
      recordedIn (((step pub proof messages i (.challenge key count)).run).run s).2 key =
        recordedIn s key ++ values ∧
      (((step pub proof messages i (.challenge key count)).run).run s).2.derived.challenges =
        s.derived.challenges.push (key, values) := by
  simp only [step] at ran ⊢
  rw [run_bind, run_squeeze] at ran ⊢
  simp only at ran ⊢
  cases decoded : decodePool (s.sponge.squeeze (poolBytes (2 * count))).1 count with
  | none =>
      rw [decoded] at ran
      cases ran
  | some values =>
      refine ⟨values, rfl, ?_, ?_⟩
      · simp only [run_bind, run_record, run_modify]
        exact recordedIn_of_env rfl
      · simp only [run_bind, run_record, run_modify]

/-- A step without a stop of the draw of a fold group: `foldChallenges` gives challenges on the
squeezed message, and the step appends them to the drawn challenges. -/
theorem step_squeeze_values (i level group : ℕ) (G : FoldGroup) (s : Replayer)
    (ran : (((step pub proof messages i (.squeeze level group G)).run).run s).1 = .ok ()) :
    ∃ cs, foldChallenges G (s.sponge.squeeze G.messageBytes).1 = some cs ∧
      (((step pub proof messages i (.squeeze level group G)).run).run s).2.derived.drawn =
        s.derived.drawn.push (level, group, cs) := by
  rw [step_squeeze, run_bind, run_squeeze] at ran ⊢
  simp only at ran ⊢
  rw [draw_run] at ran ⊢
  cases found : foldChallenges G (s.sponge.squeeze G.messageBytes).1 with
  | none =>
      rw [found] at ran
      cases ran
  | some cs => exact ⟨cs, rfl, rfl⟩

end Replayer

section Later

variable {pub : Public} {proof : ByteArray} {messages : Array Message}

namespace Replayer

variable (pub proof messages) in
/-- A run without a stop of operations with no squeeze of the group `group` of `level` adds no
drawn challenges of this group. -/
theorem find_drawn_none (level group : ℕ) : ∀ (l : List (Op × ℕ)) (s : Replayer),
    s.derived.drawn.find? (fun x => x.1 == level && x.2.1 == group) = none →
    squeezeOf level group l = none → (runFrom pub proof messages l s).1 = .ok () →
    (runFrom pub proof messages l s).2.derived.drawn.find?
      (fun x => x.1 == level && x.2.1 == group) = none
  | [], _, missing, _, _ => missing
  | (op, i) :: l, s, missing, first, ran => by
      obtain ⟨stepped, rest⟩ := (runFrom_cons_fst pub proof messages _ _ _).mp ran
      rw [runFrom_cons_snd pub proof messages _ _ _ stepped]
      simp only [squeezeOf] at first
      by_cases squeezed : ∃ l' g' G', op = .squeeze l' g' G'
      · obtain ⟨l', g', G', rfl⟩ := squeezed
        obtain ⟨cs, pushed⟩ := step_squeeze_drawn pub proof messages i l' g' G' s stepped
        have here : ¬(l' = level ∧ g' = group) := by
          intro both
          simp [Op.drawsGroup, both] at first
        simp only [Op.drawsGroup, here, ↓reduceIte, Option.none_or] at first
        refine find_drawn_none level group l _ ?_ first rest
        rw [pushed, Array.find?_push, missing]
        have differ : (l' == level && g' == group) = false := by
          simpa [Bool.and_eq_true, beq_iff_eq] using here
        simp [differ]
      · have other : ∀ l' g' G', op ≠ .squeeze l' g' G' :=
          fun l' g' G' same => squeezed ⟨l', g', G', same⟩
        have quiet : op.drawsGroup level group = none := by
          cases op <;> first | rfl | exact absurd rfl (other _ _ _)
        rw [quiet, Option.none_or] at first
        refine find_drawn_none level group l _ ?_ first rest
        rw [step_drawn pub proof messages i op other s]
        exact missing

end Replayer

end Later

end NightstreamFPrime.Spec.Compression.Akita.Replay
