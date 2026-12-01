import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape

/-! Theorem B of the join, direction "→": the drawn fold challenges of a group (Akita revision
`d50f700`).

- `bind_draw_sampled`: a draw without a stop after a read of its message that keeps the drawn
  challenges appends `foldChallenges G bytes` of the message `bytes`.
- `drawnIn_sampled`: on the state of a run without a stop from a state with no drawn challenge of
  the group, when the first squeeze of the group has the family `G`, the drawn challenges of the
  group are `foldChallenges G bytes` of a message `bytes`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

namespace Replayer

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- A draw without a stop after a read of its message that keeps the drawn challenges appends
the challenges `foldChallenges G bytes` of the message. -/
theorem bind_draw_sampled (i level group : ℕ) (G : FoldGroup) {m : ReplayM ByteArray}
    (keep : KeepsDrawn m) (s : Replayer)
    (ran : (((m >>= fun bytes => draw i level group G bytes).run).run s).1 = .ok ()) :
    ∃ bytes cs, foldChallenges G bytes = some cs ∧
      (((m >>= fun bytes => draw i level group G bytes).run).run s).2.derived.drawn =
        s.derived.drawn.push (level, group, cs) := by
  rw [run_bind] at ran ⊢
  rcases found : (m.run).run s with ⟨_ | bytes, s₁⟩
  · rw [found] at ran
    cases ran
  · have kept : s₁.derived.drawn = s.derived.drawn := by
      have kept := keep s
      rw [found] at kept
      exact kept
    rw [found] at ran
    have drawOk : (((draw i level group G bytes).run).run s₁).1 = .ok () := ran
    rw [draw_run] at drawOk
    rcases challenged : foldChallenges G bytes with _ | cs
    · rw [challenged] at drawOk
      cases drawOk
    · refine ⟨bytes, cs, challenged, ?_⟩
      show (((draw i level group G bytes).run).run s₁).2.derived.drawn = _
      rw [draw_run, challenged, ← kept]
      rfl

/-- On the state of a run without a stop from a state with no drawn challenge of the group `group`
of `level`, when the first squeeze of this group in the operations has the family `G`, the drawn
challenges of the group are the challenges `foldChallenges G bytes` of a message `bytes`. -/
theorem drawnIn_sampled (level group : ℕ) (G : FoldGroup) :
    ∀ (l : List (Op × ℕ)) (s : Replayer),
      s.derived.drawn.find? (fun x => x.1 == level && x.2.1 == group) = none →
      squeezeOf level group l = some G → (runFrom pub proof messages l s).1 = .ok () →
      ∃ bytes, foldChallenges G bytes = some (drawnIn (runFrom pub proof messages l s).2 level group)
  | [], _, _, first, _ => by cases first
  | (op, i) :: l, s, missing, first, ran => by
      obtain ⟨stepped, rest⟩ := (runFrom_cons_fst pub proof messages _ _ _).mp ran
      rw [runFrom_cons_snd pub proof messages _ _ _ stepped]
      simp only [squeezeOf] at first
      by_cases squeezed : ∃ l' g' G', op = .squeeze l' g' G'
      · obtain ⟨l', g', G', rfl⟩ := squeezed
        have stepped' := stepped
        rw [step_squeeze] at stepped'
        obtain ⟨bytes, cs, sampled, pushed⟩ :=
          bind_draw_sampled i l' g' G' (keepsDrawn_squeeze _) s stepped'
        rw [← step_squeeze] at pushed
        by_cases here : l' = level ∧ g' = group
        · obtain ⟨atLevel, atGroup⟩ := here
          subst l' g'
          simp only [Op.drawsGroup, and_self, ↓reduceIte, Option.some_or,
            Option.some.injEq] at first
          subst G'
          have found : (((step pub proof messages i (.squeeze level group G)).run).run
              s).2.derived.drawn.find? (fun x => x.1 == level && x.2.1 == group) =
                some (level, group, cs) := by
            rw [pushed, Array.find?_push, missing]
            simp
          refine ⟨bytes, ?_⟩
          unfold drawnIn
          rw [find_drawn_grows (runFrom_grows pub proof messages l _).drawn found]
          exact sampled
        · simp only [Op.drawsGroup, here, ↓reduceIte, Option.none_or] at first
          refine drawnIn_sampled level group G l _ ?_ first rest
          rw [pushed, Array.find?_push, missing]
          have differ : (l' == level && g' == group) = false := by
            simpa [Bool.and_eq_true, beq_iff_eq] using here
          simp [differ]
      · have other : ∀ l' g' G', op ≠ .squeeze l' g' G' :=
          fun l' g' G' same => squeezed ⟨l', g', G', same⟩
        have quiet : op.drawsGroup level group = none := by
          cases op <;> first | rfl | exact absurd rfl (other _ _ _)
        rw [quiet, Option.none_or] at first
        refine drawnIn_sampled level group G l _ ?_ first rest
        rw [step_drawn pub proof messages i op other s]
        exact missing

end Replayer

end NightstreamFPrime.Spec.Compression.Akita.Replay
