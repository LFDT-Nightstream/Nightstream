import W24ReplayCountLevels
import Fresh24Grinding

/-! Nonce widths through the script builder. Based on SuperNeo #296, 68b0b0d,
`Replay.PlanBits.script_bits` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay

noncomputable section

namespace NonceWidth
open Build

private def Width : Op → Prop
  | .foldNonce _ w => w = responseNonceBits
  | _ => True

private def Preserves {α : Type} (m : Build α) : Prop :=
  ∀ (s : ℕ × Array Op) (x : α) (t : ℕ × Array Op), m s = .ok (x, t) →
    (∀ op ∈ s.2, Width op) → ∀ op ∈ t.2, Width op

variable {α β : Type}

private theorem seq {m : Build α} {f : α → Build β}
    (h : Preserves m) (k : ∀ a, Preserves (f a)) : Preserves (m >>= f) := by
  intro s b t ok good
  change StateT.bind m f s = .ok (b, t) at ok
  unfold StateT.bind at ok
  rcases ran : m s with e | ⟨a, u⟩
  · rw [ran] at ok; cases ok
  · rw [ran] at ok
    exact k a u b t ok (h s a u ran good)

private theorem branch {c : Prop} [Decidable c] {a b : Build α}
    (left : c → Preserves a) (right : ¬c → Preserves b) :
    Preserves (if c then a else b) := by split <;> [exact left ‹_›; exact right ‹_›]

private theorem stop (e : String) : Preserves (throw e : Build α) := by
  intro _ _ _ h; cases h

private theorem skip (a : α) : Preserves (pure a : Build α) := by
  intro _ _ _ h; cases h; exact id

private theorem read : Preserves (get : Build (ℕ × Array Op)) := by
  intro _ _ _ h; cases h; exact id

private theorem push (op : Op) (h : Width op) : Preserves (emit op) := by
  rintro ⟨n, ops⟩ _ _ ok good a mem
  cases ok
  rcases Array.mem_push.mp mem with old | rfl
  · exact good a old
  · exact h

private theorem pull (plan : Array Run) (site : Site) (loss : ℕ) : Preserves (Build.take plan site loss) := by
  rintro ⟨n, ops⟩ a t ok good
  unfold Build.take at ok
  simp only [bind, StateT.bind, get, getThe, MonadStateOf.get, StateT.get, pure, Except.pure,
    Except.bind] at ok
  cases found : plan[n]? with
  | none => simp only [found] at ok; cases ok
  | some run =>
    simp only [found] at ok
    by_cases hs : (run.site == site.text) = true <;> by_cases hl : run.loss = loss <;>
      simp only [hs, hl, ↓reduceIte, Bool.false_eq_true] at ok <;> cases ok
    exact good

private theorem loop (xs : List α) (f : α → Unit → Build (ForInStep Unit))
    (each : ∀ x, Preserves (f x ())) : Preserves (forIn xs () f) := by
  induction xs with
  | nil => rw [List.forIn_nil]; exact skip _
  | cons a xs ih =>
    rw [List.forIn_cons]
    apply seq (each a)
    rintro (⟨⟩ | ⟨⟩)
    · exact skip _
    · exact ih

private theorem loopN (n : ℕ) (f : ℕ → Unit → Build (ForInStep Unit))
    (each : ∀ x, Preserves (f x ())) : Preserves (forIn [:n] () f) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  exact loop _ f each

private theorem grind (plan : Array Run) (level : ℕ) (site : Site) (loss bits : ℕ) :
    Preserves (Build.work plan level site loss bits) := by
  unfold Build.work
  refine seq (pull _ _ _) fun _ => branch (fun _ => branch (fun _ => push _ trivial) ?_) ?_
  all_goals intro _ _ _ _ h; cases h

private theorem challenges (plan : Array Run) (level : ℕ) (site : Site) (name : String) (n loss : ℕ) :
    Preserves (Build.challenges plan level site name n loss) := by
  unfold Build.challenges
  exact seq (grind _ _ _ _ _) fun _ => push _ trivial

private theorem sum (plan : Array Run) (level : ℕ) (name : String) (protocol : Protocol)
    (stage : ℕ) (claim : Value) (rounds degree : ℕ) (before : Before) :
    Preserves (Build.sumcheck plan level name protocol stage claim rounds degree before) := by
  unfold Build.sumcheck
  refine seq (push _ trivial) fun _ => seq (loopN _ _ ?_) fun _ => push _ trivial
  exact fun _ => seq (push _ trivial) fun _ => seq (challenges _ _ _ _ _ _) fun _ => skip _

private theorem response (plan : Array Run) (level : ℕ) (groups : List FoldGroup) :
    Preserves (Build.foldChallenges plan level groups) := by
  unfold Build.foldChallenges
  refine seq (pull _ _ _) fun _ => branch (fun width =>
    seq (push _ width) fun _ => seq (grind _ _ _ _ _) fun _ => seq (loop _ _ ?_) fun _ => skip _) ?_
  · rintro ⟨G, i⟩
    refine seq (push _ trivial) fun _ => seq (pull _ _ _) fun _ => branch (fun _ => skip _) ?_
    intro _ _ _ _ h; cases h
  · intro _ _ _ _ h; cases h

private theorem tensor (plan : Array Run) (level rounds : ℕ) (point opening : Replay.Key) :
    Preserves (Build.tensor plan level rounds point opening) := by
  unfold Build.tensor
  dsimp only
  exact seq (push _ trivial) fun _ => seq (push _ trivial) fun _ =>
    seq (challenges _ _ _ _ _ _) fun _ => seq (push _ trivial) fun _ =>
    seq (sum _ _ _ _ _ _ _ _ _) fun _ => seq (push _ trivial) fun _ => push _ trivial

private theorem range (plan : Array Run) (level : ℕ) (F : Fold) :
    Preserves (Build.range plan level F) := by
  unfold Build.range
  dsimp only
  refine seq (loop _ _ ?_) fun _ => ?_
  · rintro ⟨⟨a, b⟩, k⟩
    exact seq (sum _ _ _ _ _ _ _ _ _) fun _ => seq (push _ trivial) fun _ =>
      seq (push _ trivial) fun _ => seq (challenges _ _ _ _ _ _) fun _ => skip _
  · split
    · exact seq (push _ trivial) fun _ => seq (challenges _ _ _ _ _ _) fun _ =>
        seq (sum _ _ _ _ _ _ _ _ _) fun _ => seq (push _ trivial) fun _ =>
        seq (push _ trivial) fun _ => seq (push _ trivial) fun _ =>
        seq (push _ trivial) fun _ => challenges _ _ _ _ _ _
    · exact seq (sum _ _ _ _ _ _ _ _ _) fun _ => seq (push _ trivial) fun _ => push _ trivial

private theorem group (plan : Array Run) (level : ℕ) (F : Fold) :
    Preserves (Build.fold plan level F) := by
  unfold Build.fold
  by_cases h : 1 < F.groups.length <;> cases F.last <;> cases F.compressed <;>
    rcases F.stage3 with _ | rounds <;> rcases F.setup with _ | setup <;>
    simp only [h, ↓reduceIte, Bool.false_eq_true]
  all_goals repeat' (first
    | ((with_reducible refine push _ ?_); exact trivial)
    | with_reducible exact challenges _ _ _ _ _ _
    | with_reducible exact sum _ _ _ _ _ _ _ _ _
    | with_reducible exact response _ _ _
    | with_reducible exact range _ _ _
    | intro (_ : Unit)
    | with_reducible apply seq)

private theorem start (plan : Array Run) (level : ℕ) (F : Fold) (before : Option Fold) :
    Preserves (Build.prefix_ plan level F before) := by
  unfold Build.prefix_
  rcases before with _ | previous
  · dsimp only
    exact seq (loopN _ _ fun _ => seq (push _ trivial) fun _ => skip _) fun _ =>
      seq (loopN _ _ fun _ => seq (push _ trivial) fun _ => skip _) fun _ => push _ trivial
  · rcases F.trace with _ | ⟨rounds, degree⟩
    · dsimp only
      refine seq (loop _ _ ?_) fun _ => push _ trivial
      rintro ⟨_, _⟩
      exact seq (push _ trivial) fun _ => skip _
    · dsimp only
      refine branch (fun _ => seq (tensor _ _ _ _ _) fun _ => push _ trivial) ?_
      intro _ _ _ _ h; cases h

private theorem finish (plan : Array Run) (level : ℕ) (T : Replay.Terminal) :
    Preserves (Build.terminal plan level T) := by
  unfold Build.terminal
  dsimp only
  exact seq (tensor _ _ _ _ _) fun _ => seq (push _ trivial) fun _ =>
    seq (push _ trivial) fun _ => seq (push _ trivial) fun _ =>
    seq (response _ _ _) fun _ => seq (push _ trivial) fun _ => push _ trivial

theorem of_script {L : Layout} {plan : Array Run} {ops : Array Op}
    (scripted : script L plan = .ok ops) {i level width : ℕ}
    (found : ops[i]? = some (.foldNonce level width)) :
    width = responseNonceBits := by
  unfold script at scripted
  dsimp only at scripted
  obtain ⟨⟨⟨⟩, n, ops'⟩, ran, result⟩ := except_bind_ok scripted
  cases result
  have valid := (?_ : Preserves _) (0, #[]) () (n, ops') ran (by simp)
  · exact valid _ (Array.mem_of_getElem? found)
  refine seq (loop _ _ ?_) fun _ => seq (finish _ _ _) fun _ => seq read ?_
  · rintro ⟨⟨_, _⟩, _⟩
    exact seq (start _ _ _ _) fun _ => seq (group _ _ _) fun _ => skip _
  · rintro ⟨_, _⟩
    exact branch (fun _ => skip _) fun _ => stop _

end NonceWidth

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.NonceWidth.of_script

end
end ProtogaLattice.Akita.Fresh24.W24Link
