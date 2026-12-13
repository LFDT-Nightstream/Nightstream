import Fresh24Queries

/-! Ordered replay observations. The one-step proof follows SuperNeo #296
`Verifier.go_tail` at `68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxHeartbeats 1000000
namespace ProtogaLattice.Akita.Fresh24.QueryOrder

open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Lib
open Replayer Verifier Sponge
open NightstreamFPrime.Spec.Compression.Akita

variable {L B C S D : ℕ}
variable (pub : Public) (proof : ByteArray) (messages : Array Message)
variable (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)

private def digestKey (L B C D : ℕ) (input : ByteArray) :
    List (Sponge.Base L B C ⊕ Sponge.Str D) :=
  if short : input.size ≤ D then [Sum.inr (strOf input short)] else []

private theorem trace_askDigest {Output : Type} (input : ByteArray)
    (next : ByteArray → Digest.Run (Sponge.Base L B C) (Sponge.Y S C)
      (Sponge.Str D) (Bytes 32) Output) :
    (askDigest input next).trace fs hash =
      digestKey L B C D input ++ (next (digestOf hash input)).trace fs hash := by
  unfold askDigest digestKey digestOf
  split <;> rfl

noncomputable def observed (op : Op) (s : Replayer) (known : List (Sponge.Base L B C)) :
    List (Sponge.Base L B C ⊕ Sponge.Str D) × List (Sponge.Base L B C) :=
  match op.terminalLevel with
  | some level =>
      match blocksIn pub s level with
      | none => ([], known)
      | some blocks =>
          (digestKey L B C D (eBytes pub.layout.terminal.shape blocks.1) ++
            digestKey L B C D (tBytes pub.layout.terminal.shape blocks.2), known)
  | none =>
      match baseOf L B C S (asks proof messages s op) with
      | none => ([], known)
      | some base => if base ∈ known then ([], known) else ([Sum.inl base], base :: known)

theorem go_trace_cons (x : Op × ℕ) (l : List (Op × ℕ)) (s : Replayer)
    (t : Sponge.Base L B C → Sponge.Y S C) (known : List (Sponge.Base L B C))
    (agree : ∀ base ∈ known, t base = fs base) {after : Replayer}
    (ran : ((step (pub.withDigest (digestOf hash)) proof messages x.2 x.1).run).run
      (reideal s (some (answerOf fs))) = (.ok (), after)) :
    ∃ (s₁ : Replayer) (t' : Sponge.Base L B C → Sponge.Y S C)
      (known' : List (Sponge.Base L B C)),
      after = reideal s₁ (some (answerOf fs)) ∧ (∀ base ∈ known', t' base = fs base) ∧
      (go (D := D) pub proof messages (x :: l) s t known).trace fs hash =
        (observed (S := S) pub proof messages x.1 s known).1 ++
        (go (D := D) pub proof messages l s₁ t' known').trace fs hash ∧
      known' = (observed (S := S) (D := D) pub proof messages x.1 s known).2 := by
  obtain ⟨op, i⟩ := x
  rw [go]
  dsimp only at ran ⊢
  cases terminal : op.terminalLevel with
  | some level =>
      obtain rfl := Op.terminalLevel_some terminal
      dsimp only
      have quiet : ∀ p, asks proof messages s (Op.terminal level) = some p →
          answerOf t p.1 p.2 = answerOf fs p.1 p.2 := fun p asked => by cases asked
      cases found : blocksIn pub s level with
      | none =>
          dsimp only
          obtain ⟨s₁, rfl, trace⟩ := trace_stepWith pub proof messages fs hash _
            (Op.terminal level, i) s t (fun s₁ => go (D := D) pub proof messages l s₁ t known)
            (step_digest_congr pub proof messages pub.digest (digestOf hash) i _ _
              fun level' term blocks' found' => by
                cases term
                have other : blocksIn pub s level = some blocks' := found'
                rw [found] at other
                cases other)
            quiet ran
          refine ⟨s₁, t, known, rfl, agree, ?_, ?_⟩
          · simpa [observed, Op.terminalLevel, found] using trace
          · simp [observed, Op.terminalLevel, found]
      | some blocks =>
          dsimp only
          obtain ⟨s₁, rfl, trace⟩ := trace_stepWith (pub.withDigest (patched
              (eBytes pub.layout.terminal.shape blocks.1)
              (tBytes pub.layout.terminal.shape blocks.2)
              (digestOf hash (eBytes pub.layout.terminal.shape blocks.1))
              (digestOf hash (tBytes pub.layout.terminal.shape blocks.2))))
            proof messages fs hash _ (Op.terminal level, i) s t
            (fun s₁ => go (D := D) pub proof messages l s₁ t known)
            (step_digest_congr pub proof messages _ (digestOf hash) i _ _
              fun level' term blocks' found' => by
                cases term
                have other : blocksIn pub s level = some blocks' := found'
                rw [found] at other
                cases other
                exact ⟨patched_e _ _ _, patched_t _ _ _ _⟩)
            quiet ran
          refine ⟨s₁, t, known, rfl, agree,
            ?_, ?_⟩
          · rw [trace_askDigest, trace_askDigest, trace]
            simp [observed, Op.terminalLevel, found, List.append_assoc]
          · simp [observed, Op.terminalLevel, found]
  | none =>
      dsimp only
      have free : ((step pub proof messages i op).run).run (reideal s (some (answerOf fs))) =
          ((step (pub.withDigest (digestOf hash)) proof messages i op).run).run
            (reideal s (some (answerOf fs))) := by
        rw [step_withDigest pub _ proof messages i (Op.terminalLevel_none terminal)]
      cases asked : baseOf L B C S (asks proof messages s op) with
      | none =>
          dsimp only
          obtain ⟨s₁, rfl, trace⟩ := trace_stepWith pub proof messages fs hash _ (op, i) s t
            (fun s₁ => go (D := D) pub proof messages l s₁ t known) free
            (answerOf_agree fun base found => by rw [asked] at found; cases found) ran
          refine ⟨s₁, t, known, rfl, agree, ?_, ?_⟩
          · simpa [observed, terminal, asked] using trace
          · simp [observed, terminal, asked]
      | some base =>
          dsimp only
          by_cases member : base ∈ known
          · rw [ite_eq_left member]
            obtain ⟨s₁, rfl, trace⟩ := trace_stepWith pub proof messages fs hash _ (op, i) s t
              (fun s₁ => go (D := D) pub proof messages l s₁ t known) free
              (answerOf_agree fun other found => by
                rw [asked] at found
                cases found
                exact agree base member) ran
            refine ⟨s₁, t, known, rfl, agree, ?_, ?_⟩
            · simpa [observed, terminal, asked, member] using trace
            · simp [observed, terminal, asked, member]
          · rw [ite_eq_right member]
            obtain ⟨s₁, rfl, trace⟩ := trace_stepWith pub proof messages fs hash _ (op, i) s
              (Function.update t base (fs base))
              (fun s₁ => go (D := D) pub proof messages l s₁ (Function.update t base (fs base))
                (base :: known)) free
              (answerOf_agree fun other found => by
                rw [asked] at found
                cases found
                exact Function.update_self _ _ _) ran
            refine ⟨s₁, Function.update t base (fs base), base :: known, rfl,
              fun other inside => ?_,
              ?_, ?_⟩
            · rcases List.mem_cons.mp inside with rfl | old
              · exact Function.update_self _ _ _
              · by_cases equal : other = base
                · rw [equal]
                  exact Function.update_self _ _ _
                · rw [Function.update_of_ne equal]
                  exact agree other old
            · change _ :: _ = _
              rw [trace]
              simp [observed, terminal, asked, member]
            · simp [observed, terminal, asked, member]


private theorem observed_reideal (op : Op) (s : Replayer)
    (known : List (Sponge.Base L B C)) (ideal : Option (List Duplex.Event → ℕ → ByteArray)) :
    observed (S := S) (D := D) pub proof messages op (reideal s ideal) known =
      observed (S := S) (D := D) pub proof messages op s known := by
  unfold observed
  rw [asks_reideal]
  cases op.terminalLevel with
  | none => rfl
  | some level => rfl

/-- Record the grouped oracle queries of each replay step in script order. -/
noncomputable def observeRun : List (Op × ℕ) → Replayer → List (Sponge.Base L B C) →
    List (Sponge.Base L B C ⊕ Sponge.Str D)
  | [], _, _ => []
  | x :: l, s, known =>
      let queries := observed (S := S) (D := D) pub proof messages x.1 s known
      let next := ((step (pub.withDigest (digestOf hash)) proof messages x.2 x.1).run).run
        (reideal s (some (answerOf fs)))
      queries.1 ++ match next.1 with
        | .ok () => observeRun l next.2 queries.2
        | .error _ => []

/-- Every successful replay step contributes its queries in chronological order. -/
theorem go_trace_eq : ∀ (l : List (Op × ℕ)) (s : Replayer)
    (t : Sponge.Base L B C → Sponge.Y S C) (known : List (Sponge.Base L B C)),
    (∀ base ∈ known, t base = fs base) →
    (runFrom (pub.withDigest (digestOf hash)) proof messages l
      (reideal s (some (answerOf fs)))).1 = .ok () →
    (go (D := D) pub proof messages l s t known).trace fs hash =
      observeRun pub proof messages fs hash l s known
  | [], _, _, _, _, _ => rfl
  | x :: l, s, t, known, agree, ran => by
      rw [runFrom_cons] at ran
      cases h : ((step (pub.withDigest (digestOf hash)) proof messages x.2 x.1).run).run
          (reideal s (some (answerOf fs))) with
      | mk result after =>
          rw [h] at ran
          cases result with
          | error e => cases ran
          | ok u =>
              cases u
              obtain ⟨s₁, t', known', hs, agree', trace, hk⟩ :=
                go_trace_cons pub proof messages fs hash x l s t known agree h
              rw [trace, observeRun, h, hk]
              dsimp only
              congr 1
              rw [hs] at ran ⊢
              rw [hk] at agree'
              rw [go_trace_eq l s₁ t' _ agree' ran]
              cases l with
              | nil => rfl
              | cons y rest =>
                  simp only [observeRun, observed_reideal]
                  rfl


/-- A completely replayed script yields its ordered observations as the verifier trace. -/
theorem verifier_trace_eq
    (shaped : pub.shaped = true) {ops : Array Op} {rest : ℕ}
    (scripted : script pub.layout pub.plan = .ok ops)
    (decoded : decode ops proof = .ok (messages, rest))
    (ran : (runFrom (pub.withOracles fs hash).sealed proof messages ops.zipIdx.toList
      (channelStart (pub.withOracles fs hash).sealed)).1 = .ok ()) :
    (verifierRun pub proof).trace fs hash =
      observeRun pub.sealed proof messages fs hash ops.zipIdx.toList
        (channelStart (pub.withSponge Duplex.empty)) [] := by
  rw [verifierRun, ite_eq_left shaped, scripted]
  dsimp only
  rw [decoded]
  rw [Digest.Run.trace_map]
  apply go_trace_eq
  · simp
  · rw [← runFrom_spongeOf]
    exact ran

#audit_axioms ProtogaLattice.Akita.Fresh24.QueryOrder.go_trace_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.QueryOrder.verifier_trace_eq
end ProtogaLattice.Akita.Fresh24.QueryOrder
