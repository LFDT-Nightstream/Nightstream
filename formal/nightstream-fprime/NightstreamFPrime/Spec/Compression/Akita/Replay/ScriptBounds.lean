import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeScript
import NightstreamFPrime.Spec.Compression.Akita.Replay.Schedules

/-! The bound of the payload of `z` and the width of the response nonces of each script (Akita
revision `d50f700`, `z_payload_bytes` and `FOLD_RESPONSE_NONCE_BITS`; `Replay/Script.lean`).
`Op.erase` drops both numbers, so `script_erase` does not give them.

- `Op.Bounded z op`: the bound of a `.bounded` operation is `z`, and the width of a `.foldNonce`
  operation is `responseNonceBits`.
- `Build.Keeps z m`: from each state where `m` succeeds and each operation has `Op.Bounded z`,
  each operation of the new state has it. `Keeps.bind`, `keeps_pure`, `keeps_throw`, `keeps_ite`,
  `keeps_emit`, `keeps_get`, `keeps_take`, `keeps_forIn`, `keeps_forIn_range`, and the steps of
  the builder `keeps_work` to `keeps_terminal`.
- `script_bounded`: each operation of each script of the layout `L` has
  `Op.Bounded L.terminal.zMax`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

/-- The bound of a `.bounded` operation is `z`, and the width of a `.foldNonce` operation is
`responseNonceBits`. -/
def Op.Bounded (z : ℕ) : Op → Prop
  | .bounded _ most => most = z
  | .foldNonce _ width => width = responseNonceBits
  | _ => True

namespace Build

/-- From each state where `m` succeeds and each operation has `Op.Bounded z`, each operation of the
new state has it. -/
def Keeps (z : ℕ) {α : Type} (m : Build α) : Prop :=
  ∀ s a s', m s = .ok (a, s') → (∀ op ∈ s.2.toList, Op.Bounded z op) →
    ∀ op ∈ s'.2.toList, Op.Bounded z op

variable {z : ℕ}

theorem Keeps.bind {α β : Type} {m : Build α} {f : α → Build β} (hm : Keeps z m)
    (hf : ∀ a, Keeps z (f a)) : Keeps z (m >>= f) := by
  intro s b s'' h kept
  have h' : StateT.bind m f s = .ok (b, s'') := h
  unfold StateT.bind at h'
  rcases hs : m s with e | ⟨a, s'⟩
  · rw [hs] at h'
    cases h'
  · rw [hs] at h'
    exact hf a s' b s'' h' (hm s a s' hs kept)

theorem keeps_pure {α : Type} (a : α) : Keeps z (pure a : Build α) := by
  intro s b s' h kept
  cases h
  exact kept

theorem keeps_throw {α : Type} (e : String) : Keeps z (throw e : Build α) := by
  intro s b s' h
  cases h

theorem keeps_throw_bind {α β : Type} (e : String) (f : α → Build β) :
    Keeps z (throw e >>= f) := by
  intro s b s' h
  cases h

theorem keeps_ite {α : Type} (c : Prop) [Decidable c] {A B : Build α} (hA : c → Keeps z A)
    (hB : ¬c → Keeps z B) : Keeps z (if c then A else B) := by
  split
  · next hc => exact hA hc
  · next hc => exact hB hc

theorem keeps_emit {op : Op} (good : Op.Bounded z op) : Keeps z (emit op) := by
  intro s a s' h kept
  obtain ⟨n, ops⟩ := s
  cases h
  intro x member
  simp only [Array.toList_push, List.mem_append, List.mem_singleton] at member
  rcases member with old | rfl
  · exact kept x old
  · exact good

theorem keeps_get : Keeps z (get : Build (ℕ × Array Op)) := by
  intro s a s' h kept
  cases h
  exact kept

theorem keeps_take (plan : Array Run) (site : Site) (loss : ℕ) : Keeps z (take plan site loss) := by
  intro s a s' h kept
  obtain ⟨n, ops⟩ := s
  unfold take at h
  simp only [bind, StateT.bind, get, getThe, MonadStateOf.get, StateT.get, pure, Except.pure,
    Except.bind] at h
  rcases hp : plan[n]? with _ | run <;> simp only [hp] at h
  · cases h
  · by_cases hs : (run.site == site.text) = true
    · by_cases hl : run.loss = loss
      · simp only [hs, hl, ↓reduceIte] at h
        cases h
        exact kept
      · simp only [hs, hl, ↓reduceIte] at h
        cases h
    · simp only [hs, Bool.false_eq_true, ↓reduceIte] at h
      cases h

theorem keeps_forIn {β : Type} (l : List β) (f : β → Unit → Build (ForInStep Unit))
    (each : ∀ x, Keeps z (f x ())) : Keeps z (forIn l () f) := by
  induction l with
  | nil =>
      rw [List.forIn_nil]
      exact keeps_pure ()
  | cons x l ih =>
      rw [List.forIn_cons]
      refine Keeps.bind (each x) fun r => ?_
      cases r with
      | done b => exact keeps_pure b
      | yield b => exact ih

theorem keeps_forIn_range (n : ℕ) (f : ℕ → Unit → Build (ForInStep Unit))
    (each : ∀ r, Keeps z (f r ())) : Keeps z (forIn [:n] () f) := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  exact keeps_forIn _ f each

/-- The steps of a chain of `Keeps`. -/
macro "keeps_chain" : tactic => `(tactic| repeat' (first
  | with_reducible exact keeps_take _ _ _
  | with_reducible exact keeps_pure _
  | with_reducible exact keeps_throw _
  | with_reducible exact keeps_throw_bind _ _
  | with_reducible exact keeps_get
  | ((with_reducible apply keeps_emit) <;> first | exact True.intro | assumption | rfl)
  | with_reducible refine Keeps.bind ?_ fun _ => ?_
  | refine keeps_ite _ (fun _ => ?_) fun _ => ?_
  | refine keeps_forIn_range _ _ fun _ => ?_
  | refine keeps_forIn _ _ fun _ => ?_
  | split))

theorem keeps_work (plan : Array Run) (level : ℕ) (site : Site) (loss bits : ℕ) :
    Keeps z (work plan level site loss bits) := by
  unfold work
  dsimp only
  keeps_chain

theorem keeps_challenges (plan : Array Run) (level : ℕ) (site : Site) (site' : String)
    (count loss : ℕ) : Keeps z (challenges plan level site site' count loss) := by
  unfold challenges
  keeps_chain
  exact keeps_work _ _ _ _ _

theorem keeps_sumcheck (plan : Array Run) (level : ℕ) (name : String) (protocol : Protocol)
    (stage : ℕ) (claim : Value) (rounds degree : ℕ) (before : Before) :
    Keeps z (sumcheck plan level name protocol stage claim rounds degree before) := by
  unfold sumcheck
  keeps_chain
  all_goals exact keeps_challenges _ _ _ _ _ _

theorem keeps_foldChallenges (plan : Array Run) (level : ℕ) (groups : List FoldGroup) :
    Keeps z (foldChallenges plan level groups) := by
  unfold foldChallenges
  keeps_chain
  exact keeps_work _ _ _ _ _

theorem keeps_tensor (plan : Array Run) (level rounds : ℕ) (point opening : Key) :
    Keeps z (tensor plan level rounds point opening) := by
  unfold tensor
  dsimp only
  keeps_chain
  all_goals first
    | exact keeps_challenges _ _ _ _ _ _
    | exact keeps_sumcheck _ _ _ _ _ _ _ _ _

theorem keeps_range (plan : Array Run) (level : ℕ) (F : Fold) : Keeps z (range plan level F) := by
  unfold range
  dsimp only
  keeps_chain
  all_goals first
    | exact keeps_challenges _ _ _ _ _ _
    | exact keeps_sumcheck _ _ _ _ _ _ _ _ _

theorem keeps_fold (plan : Array Run) (level : ℕ) (F : Fold) : Keeps z (fold plan level F) := by
  unfold fold
  dsimp only
  keeps_chain
  all_goals first
    | exact keeps_challenges _ _ _ _ _ _
    | exact keeps_sumcheck _ _ _ _ _ _ _ _ _
    | exact keeps_foldChallenges _ _ _
    | exact keeps_range _ _ _

theorem keeps_prefix (plan : Array Run) (level : ℕ) (F : Fold) (before : Option Fold) :
    Keeps z (prefix_ plan level F before) := by
  unfold prefix_
  dsimp only
  keeps_chain
  exact keeps_tensor _ _ _ _ _

theorem keeps_terminal (plan : Array Run) (level : ℕ) (T : Terminal) :
    Keeps T.zMax (terminal plan level T) := by
  unfold terminal
  dsimp only
  keeps_chain
  all_goals first
    | exact keeps_foldChallenges _ _ _
    | exact keeps_tensor _ _ _ _ _

end Build

open Build in
/-- Each operation of each script of the layout `L` has `Op.Bounded L.terminal.zMax`. -/
theorem script_bounded {L : Layout} {plan : Array Run} {ops : Array Op}
    (scripted : script L plan = .ok ops) : ∀ op ∈ ops.toList, Op.Bounded L.terminal.zMax op := by
  unfold script at scripted
  dsimp only at scripted
  obtain ⟨⟨⟨⟩, n, ops'⟩, ran, found⟩ := except_bind_ok scripted
  cases found
  refine (?_ : Keeps L.terminal.zMax _) (0, #[]) () (n, ops') ran (by simp)
  refine Keeps.bind (keeps_forIn _ _ fun x => ?_) fun _ =>
    Keeps.bind (keeps_terminal _ _ _) fun _ => Keeps.bind keeps_get fun x => ?_
  · obtain ⟨⟨F, before⟩, level⟩ := x
    exact Keeps.bind (keeps_prefix _ _ _ _) fun _ => Keeps.bind (keeps_fold _ _ _) fun _ =>
      keeps_pure _
  · exact keeps_ite _ (fun _ => keeps_pure ()) fun _ => keeps_throw _

end NightstreamFPrime.Spec.Compression.Akita.Replay
