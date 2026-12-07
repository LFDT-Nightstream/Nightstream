import ProtogaLattice.Implementation.Folding.SlackFold.Computation.Basic

/-!
# The transcript order of v1's fold

DR-001's fold at `k = 1` exchanges, in order: the challenge `δ`; the messages `F_1, …, F_t`; the
challenge `α`; the messages `g_1, …, g_{d−1}`; the challenge `c`. A transcript is that sequence as
a list of ring elements tagged `msg` (the Fiat–Shamir layer absorbs it) or `chal` (it squeezes
it). The hash and the byte encoding are outside this module.

* `schedule t d` is the order of the tags and `transcript δ F α g c` the tagged list
  (`tags_transcript`). It holds `t + d − 1` messages, DR-001's `t + binom(k + d, d) − 1 − k` at
  `k = 1`, and `k + 2 = 3` challenges (`count_msg_schedule`, `count_chal_schedule`).
* Fiat–Shamir derives each challenge from the entries before it: `δ = H []`,
  `α = H (δ, F_1, …, F_t)`, `c = H (δ, F, α, g_1, …, g_{d−1})`. `fsVerifier` is the executable
  verifier on those challenges, so it equals `hfoldVerifier` on them (`fsVerifier_eq`).
* `fs_chal_eq_prefix`: in the transcript of such a run, every entry tagged `chal` is `H` of exactly
  the entries before it. So the verifier reads `α` only after `F_1, …, F_t`, and `c` only after
  `g_1, …, g_{d−1}`.
-/

namespace ProtogaLattice.Exec

open ProtogaLattice.Relations ProtogaLattice.Protocols

variable {R : Type*} {t d : ℕ}

/-- Who produces a transcript entry: the prover (`msg`) or the verifier (`chal`). -/
inductive Tag
  | msg
  | chal
  deriving DecidableEq, Repr

/-- A tagged ring element of a transcript. -/
structure Tagged (R : Type*) where
  tag : Tag
  val : R
  deriving Repr

/-- v1's fold order: `δ`, `F_1, …, F_t`, `α`, `g_1, …, g_{d−1}`, `c`. -/
def schedule (t d : ℕ) : List Tag :=
  .chal :: List.replicate t .msg ++ .chal :: List.replicate (d - 1) .msg ++ [.chal]

/-- Prover messages, in order. -/
def msgs {k : ℕ} (v : Fin k → R) : List (Tagged R) := List.ofFn fun i => ⟨.msg, v i⟩

/-- The transcript of one fold. -/
def transcript (δ : R) (F : Fin t → R) (α : R) (g : Fin (d - 1) → R) (c : R) : List (Tagged R) :=
  ⟨.chal, δ⟩ :: msgs F ++ ⟨.chal, α⟩ :: msgs g ++ [⟨.chal, c⟩]

theorem tags_msgs {k : ℕ} (v : Fin k → R) : (msgs v).map Tagged.tag = List.replicate k .msg := by
  simp [msgs, List.map_ofFn, Function.comp_def]

theorem tags_transcript (δ : R) (F : Fin t → R) (α : R) (g : Fin (d - 1) → R) (c : R) :
    (transcript δ F α g c).map Tagged.tag = schedule t d := by
  simp [transcript, schedule, tags_msgs]

/-- `t + d − 1` messages: DR-001's `t + binom(k + d, d) − 1 − k` at `k = 1`. -/
theorem count_msg_schedule (t : ℕ) {d : ℕ} (hd : 1 ≤ d) :
    (schedule t d).count .msg = t + Nat.choose (1 + d) d - 1 - 1 := by
  rw [Nat.add_comm 1 d, Nat.choose_succ_self_right]
  simp [schedule]
  omega

/-- `k + 2 = 3` challenges. -/
theorem count_chal_schedule (t d : ℕ) : (schedule t d).count .chal = 1 + 2 := by
  simp [schedule, List.count_replicate]

/-- Every entry tagged `chal` is `H` of the entries before it. -/
def ChalsFromPrefix (H : List (Tagged R) → R) (τ : List (Tagged R)) : Prop :=
  ∀ pre e post, τ = pre ++ e :: post → e.tag = .chal → e.val = H pre

theorem chalsFromPrefix_nil (H : List (Tagged R) → R) : ChalsFromPrefix H [] :=
  fun pre e post h => absurd h.symm (by simp)

theorem ChalsFromPrefix.append_msgs {H : List (Tagged R) → R} {τ : List (Tagged R)}
    (h : ChalsFromPrefix H τ) {k : ℕ} (v : Fin k → R) : ChalsFromPrefix H (τ ++ msgs v) := by
  have hmsg : ∀ e ∈ msgs v, e.tag = .msg := fun e he => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
    rfl
  intro pre e post hτ he
  rcases List.append_eq_append_iff.mp hτ with ⟨a, -, ha⟩ | ⟨b, hb, hb'⟩
  · exact absurd (hmsg e (ha ▸ List.mem_append_right _ List.mem_cons_self)) (by rw [he]; simp)
  · cases b with
    | nil =>
      rw [List.nil_append] at hb'
      exact absurd (hmsg e (by rw [← hb']; exact List.mem_cons_self)) (by rw [he]; simp)
    | cons b bs =>
      obtain ⟨rfl, -⟩ := List.cons_eq_cons.mp hb'
      exact h pre e bs hb he

theorem ChalsFromPrefix.snoc_chal {H : List (Tagged R) → R} {τ : List (Tagged R)}
    (h : ChalsFromPrefix H τ) : ChalsFromPrefix H (τ ++ [⟨.chal, H τ⟩]) := by
  intro pre e post hτ he
  rcases List.append_eq_append_iff.mp hτ with ⟨a, hpre, ha⟩ | ⟨b, hb, hb'⟩
  · cases a with
    | nil =>
      obtain ⟨rfl, -⟩ := List.cons_eq_cons.mp ha
      simp [hpre]
    | cons a as => simp at ha
  · cases b with
    | nil =>
      obtain ⟨rfl, -⟩ := List.cons_eq_cons.mp hb'
      simp [hb]
    | cons b bs =>
      obtain ⟨rfl, -⟩ := List.cons_eq_cons.mp hb'
      exact h pre e bs hb he

/-- In the transcript of a Fiat–Shamir run, `δ = H []`, `α = H (δ, F)` and `c = H (δ, F, α, g)`,
every entry tagged `chal` is `H` of exactly the entries before it. -/
theorem fs_chal_eq_prefix (H : List (Tagged R) → R) (F : Fin t → R) (g : Fin (d - 1) → R) :
    let δ := H []
    let α := H (⟨.chal, δ⟩ :: msgs F)
    let c := H (⟨.chal, δ⟩ :: msgs F ++ ⟨.chal, α⟩ :: msgs g)
    ChalsFromPrefix H (transcript δ F α g c) := by
  intro δ α c
  have h₁ : ChalsFromPrefix H (⟨.chal, δ⟩ :: msgs F) := by
    simpa using ((chalsFromPrefix_nil H).snoc_chal).append_msgs F
  have h₂ : ChalsFromPrefix H (⟨.chal, δ⟩ :: msgs F ++ ⟨.chal, α⟩ :: msgs g) := by
    simpa using (h₁.snoc_chal).append_msgs g
  exact h₂.snoc_chal

variable [CommRing R] {κ mRP : ℕ}

/-- The Fiat–Shamir verifier: it derives `δ`, `α` and `c` from the transcript before each one and
runs `execVerifier`. -/
def fsVerifier (H : List (Tagged R) → R) (d : ℕ) (inp : HFoldInput R κ mRP t 1) (F : Fin t → R)
    (g : Fin (d - 1) → R) : HAccInst R κ mRP t :=
  let δ := H []
  let α := H (⟨.chal, δ⟩ :: msgs F)
  execVerifier d inp δ α F g (H (⟨.chal, δ⟩ :: msgs F ++ ⟨.chal, α⟩ :: msgs g))

theorem fsVerifier_eq (H : List (Tagged R) → R) (d : ℕ) (inp : HFoldInput R κ mRP t 1)
    (F : Fin t → R) (g : Fin (d - 1) → R) :
    let δ := H []
    let α := H (⟨.chal, δ⟩ :: msgs F)
    let c := H (⟨.chal, δ⟩ :: msgs F ++ ⟨.chal, α⟩ :: msgs g)
    fsVerifier H d inp F g = hfoldVerifier inp δ α F (gPoly d g) fun _ => c :=
  execVerifier_eq d inp _ _ F g _

end ProtogaLattice.Exec
