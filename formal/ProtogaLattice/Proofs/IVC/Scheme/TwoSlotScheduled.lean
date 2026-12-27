import ProtogaLattice.Spec.IVC.Scheme.TwoSlotV1

/-!
# Runs on the two-slot schedule: the application's steps and the rests

Decision record: `paper/decisions/DR-046-application-free-refresh.md`. A refresh step of the
two-slot scheme runs no application: its witness is a rest, which keeps the state. A run of `n`
steps on the schedule (`Protocols.TwoSlot.ScheduledRun`) therefore holds fewer than `n`
application steps, and how many fewer is a function of `n` and the cap alone.

* `restCount_succ`, `afterFolds_eq_iterate`, `restCount_base_succ`: step `n` of a run adds
  one to the count exactly when the schedule after `n` folds was written by a refresh circuit.
* `lightSteps_length`: **the light steps of a run of `n` steps are `n` less its refresh
  steps.**
* `ScheduledRun.lightSteps`: **the light steps of a run on the schedule are a valid run of the
  application** to the same state.
* `Schedule.light_after_two`: for a positive cap a third refresh step in a row does not occur.
* `scheduledRun_insertRests`, `lightSteps_insertRests`, `foldl_insertRests`: **a valid run of
  the application with the rests put in is a run on the schedule**, with the application's
  witnesses as its light steps and the same last state.
* `LaneTwoSlotIVC.kindValid_stepOrRest`, `F_of_refresh`, `scheduledRun_application`,
  `scheduledRun_withRests`, `scheduledRun_validRun`, `withRests_length`: the same for the
  two-slot IVC over the lane cube.
-/

namespace ProtogaLattice.Protocols.TwoSlot

open ProtogaLattice.Protocols.IVC

variable {σ ω : Type}

theorem restCount_succ (cap : ℕ) : ∀ (n : ℕ) (s : Schedule),
    restCount cap s (n + 1) = restCount cap s n +
      if ((fun t : Schedule => t.advance cap)^[n] s).previous = .refresh then 1 else 0
  | 0, s => by
    rw [restCount, restCount, restCount, Nat.add_zero, Nat.zero_add]
    rfl
  | n + 1, s => by
    show (if s.previous = .refresh then 1 else 0) + restCount cap (s.advance cap) (n + 1) =
      ((if s.previous = .refresh then 1 else 0) + restCount cap (s.advance cap) n) + _
    rw [restCount_succ cap n (s.advance cap), Function.iterate_succ_apply, add_assoc]

theorem afterFolds_eq_iterate (cap : ℕ) :
    ∀ n, afterFolds cap n = (fun t : Schedule => t.advance cap)^[n] base
  | 0 => rfl
  | n + 1 => by rw [afterFolds, afterFolds_eq_iterate cap n, Function.iterate_succ_apply']

/-- Step `n` of a whole run is a refresh step exactly when a refresh circuit wrote the schedule
after `n` folds. -/
theorem restCount_base_succ (cap n : ℕ) :
    restCount cap base (n + 1) = restCount cap base n +
      if (afterFolds cap n).previous = .refresh then 1 else 0 := by
  rw [restCount_succ, afterFolds_eq_iterate]

/-- **The light steps of a run are its steps less its refresh steps.** -/
theorem lightSteps_length (cap : ℕ) : ∀ (ws : List ω) (s : Schedule),
    (lightSteps cap s ws).length + restCount cap s ws.length = ws.length
  | [], _ => rfl
  | w :: ws, s => by
    have ih := lightSteps_length cap ws (s.advance cap)
    cases hs : s.previous <;>
      simp only [lightSteps, restCount, hs, List.length_cons, ↓reduceIte, reduceCtorEq] <;>
      omega

theorem lightSteps_length_eq (cap : ℕ) (ws : List ω) (s : Schedule) :
    (lightSteps cap s ws).length = ws.length - restCount cap s ws.length := by
  have h := lightSteps_length cap ws s
  omega

/-- **The light steps of a run on the schedule are a valid run of the application to the same
state**, when a light step's witness is valid for the application and a refresh step's witness
keeps the state. -/
theorem ScheduledRun.lightSteps {T : Types} (S : IVC.Scheme T) {cap : ℕ}
    {valid : CircuitKind → T.State → T.Witness → Prop}
    (light : ∀ z w, valid .light z w → S.valid z w)
    (rest : ∀ z w, valid .refresh z w → S.step z w = z) :
    ∀ (ws : List T.Witness) (s : Schedule) (z : T.State), ScheduledRun cap valid S.step s z ws →
      S.ValidRun z (lightSteps cap s ws) ∧
        (TwoSlot.lightSteps cap s ws).foldl S.step z = ws.foldl S.step z
  | [], _, _, _ => ⟨trivial, rfl⟩
  | w :: ws, s, z, h => by
    obtain ⟨hw, hrun⟩ := h
    have ih := ScheduledRun.lightSteps S light rest ws (s.advance cap) (S.step z w) hrun
    cases hs : s.previous with
    | light =>
      rw [hs] at hw
      simp only [TwoSlot.lightSteps, hs, ↓reduceIte, List.foldl_cons]
      exact ⟨⟨light z w hw, ih.1⟩, ih.2⟩
    | refresh =>
      rw [hs] at hw
      have keeps := rest z w hw
      simp only [TwoSlot.lightSteps, hs, reduceCtorEq, ↓reduceIte, List.foldl_cons]
      rw [keeps] at ih ⊢
      exact ih

/-- For a positive cap, after two refresh steps in a row the next step is light: the first
refresh leaves the refresh slot selected, and the second leaves it at depth `0`. -/
theorem Schedule.light_after_two {cap : ℕ} (hcap : 0 < cap) (s : Schedule)
    (first : s.previous = .refresh) (second : (s.advance cap).previous = .refresh) :
    ((s.advance cap).advance cap).previous = .light := by
  obtain ⟨previous, light, refresh⟩ := s
  simp only at first
  subst first
  by_cases h : refresh < cap
  · simp [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace, h]
      at second
  · simp [Schedule.advance, Schedule.kind, Schedule.activeDepth, Slots.get, Slots.replace, h, hcap]

variable {T : Types} (S : IVC.Scheme T) {cap : ℕ} {valid : CircuitKind → T.State → T.Witness → Prop}
  {rest : T.State → T.Witness}

/-- **A valid run of the application with the rests put in is a run on the schedule**, for a
positive cap, when the application's witnesses are valid for a light step and a rest is valid
for a refresh step and keeps the state. -/
theorem scheduledRun_insertRests (hcap : 0 < cap) (light : ∀ z w, S.valid z w → valid .light z w)
    (rests : ∀ z, valid .refresh z (rest z)) (keeps : ∀ z, S.step z (rest z) = z) :
    ∀ (ws : List T.Witness) (s : Schedule) (z : T.State), S.ValidRun z ws →
      ScheduledRun cap valid S.step s z (insertRests cap S.step rest s z ws)
  | [], _, _, _ => trivial
  | w :: ws, s, z, h => by
    obtain ⟨hw, hrun⟩ := h
    have ih := fun s' => scheduledRun_insertRests hcap light rests keeps ws s' (S.step z w) hrun
    unfold insertRests
    cases hs : s.previous with
    | light =>
      simp only [↓reduceIte]
      exact ⟨by rw [hs]; exact light z w hw, ih _⟩
    | refresh =>
      simp only [reduceCtorEq, ↓reduceIte]
      cases hs' : (s.advance cap).previous with
      | light =>
        simp only [↓reduceIte]
        refine ⟨by rw [hs]; exact rests z, ?_⟩
        rw [keeps]
        exact ⟨by rw [hs']; exact light z w hw, ih _⟩
      | refresh =>
        simp only [reduceCtorEq, ↓reduceIte]
        refine ⟨by rw [hs]; exact rests z, ?_⟩
        rw [keeps]
        refine ⟨by rw [hs']; exact rests z, ?_⟩
        rw [keeps]
        exact ⟨by rw [Schedule.light_after_two hcap s hs hs']; exact light z w hw, ih _⟩

omit S in
/-- The light steps of a run with the rests put in are the run's own steps, for a positive
cap. -/
theorem lightSteps_insertRests (hcap : 0 < cap) (step : σ → ω → σ) (rest : σ → ω) :
    ∀ (ws : List ω) (s : Schedule) (z : σ),
      lightSteps cap s (insertRests cap step rest s z ws) = ws
  | [], _, _ => rfl
  | w :: ws, s, z => by
    have ih := fun s' => lightSteps_insertRests hcap step rest ws s' (step z w)
    unfold insertRests
    cases hs : s.previous with
    | light => simp only [↓reduceIte, lightSteps, hs, ih]
    | refresh =>
      cases hs' : (s.advance cap).previous with
      | light => simp only [reduceCtorEq, ↓reduceIte, lightSteps, hs, hs', ih]
      | refresh =>
        simp only [reduceCtorEq, ↓reduceIte, lightSteps, hs, hs',
          Schedule.light_after_two hcap s hs hs', ih]

/-- The rests change no state: a run with the rests put in ends where the run ends. -/
theorem foldl_insertRests (keeps : ∀ z, S.step z (rest z) = z) :
    ∀ (ws : List T.Witness) (s : Schedule) (z : T.State),
      (insertRests cap S.step rest s z ws).foldl S.step z = ws.foldl S.step z
  | [], _, _ => rfl
  | w :: ws, s, z => by
    have ih := fun s' => foldl_insertRests keeps ws s' (S.step z w)
    unfold insertRests
    split_ifs <;> simp only [List.foldl_cons, keeps, ih]

omit S in
/-- A run with the rests put in has at most three steps for each step of the run: the schedule
places at most two refresh steps in a row. -/
theorem insertRests_length_le (step : σ → ω → σ) (rest : σ → ω) :
    ∀ (ws : List ω) (s : Schedule) (z : σ),
      (insertRests cap step rest s z ws).length ≤ 3 * ws.length
  | [], _, _ => Nat.zero_le _
  | w :: ws, s, z => by
    have ih := fun s' => insertRests_length_le step rest ws s' (step z w)
    unfold insertRests
    split_ifs
    · have := ih (s.advance cap)
      simp only [List.length_cons]
      omega
    · have := ih ((s.advance cap).advance cap)
      simp only [List.length_cons]
      omega
    · have := ih (((s.advance cap).advance cap).advance cap)
      simp only [List.length_cons]
      omega

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- A witness valid for a step of either kind is an application step or a rest. -/
theorem kindValid_stepOrRest {kind : CircuitKind} {z : X.shape.State} {ω : X.shape.Witness}
    (h : X.kindValid kind z ω) : X.stepOrRest z ω := by
  cases kind
  · exact Or.inl h
  · exact Or.inr (h ▸ Exec.Circuit.rests_restWitness X.app.k z)

omit [NeZero q] in
/-- A rest keeps the state. -/
theorem F_of_rests {z : X.shape.State} {ω : X.shape.Witness} (h : Exec.Circuit.Rests z ω) :
    X.F z ω = z :=
  X.app.step_of_rests h

/-- The rest's witness keeps the state. -/
theorem F_restWitness (z : X.shape.State) : X.F z (X.restWitness z) = z :=
  X.F_of_rests (Exec.Circuit.rests_restWitness X.app.k z)

/-- A refresh step keeps the state. -/
theorem F_of_refresh {z : X.shape.State} {ω : X.shape.Witness} (h : X.kindValid .refresh z ω) :
    X.F z ω = z := by
  rw [show ω = X.restWitness z from h]
  exact X.F_restWitness z

variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- A run on the schedule is a valid run of the scheme whose refresh steps run no
application. -/
theorem scheduledRun_validRun : ∀ (ws : List X.shape.Witness) (s : Schedule) (z : X.shape.State),
    X.ScheduledRun s z ws → X.schemeWithRest.ValidRun z ws
  | [], _, _, _ => trivial
  | _ :: ws, s, _, h => ⟨X.kindValid_stepOrRest h.1, scheduledRun_validRun ws (s.advance X.cap) _ h.2⟩

/-- **The application's steps of a run on the schedule.** A run of `n` steps on the schedule
from `z_0` holds a valid run of the application from `z_0` to the same last state, of exactly
`n` steps less the `restCount X.cap base n` refresh steps that the schedule places among
`n` steps. -/
theorem scheduledRun_application {z0 : X.shape.State} {ws : List X.shape.Witness}
    (h : X.ScheduledRun base z0 ws) :
    (X.applicationSteps ws).length = ws.length - restCount X.cap base ws.length ∧
      X.scheme.ValidRun z0 (X.applicationSteps ws) ∧
      (X.applicationSteps ws).foldl X.F z0 = ws.foldl X.F z0 :=
  ⟨lightSteps_length_eq X.cap ws base,
    ScheduledRun.lightSteps X.scheme (cap := X.cap) (valid := X.kindValid) (fun _ _ h => h)
      (fun _ _ h => X.F_of_refresh h) ws base z0 h⟩

/-- **A valid run of the application with its rests is a run on the schedule**, for a positive
cap: the application's steps of `withRests` are the run's, and it ends where the run ends. -/
theorem scheduledRun_withRests (hcap : 0 < X.cap) {z0 : X.shape.State}
    {ωs : List X.shape.Witness} (h : X.scheme.ValidRun z0 ωs) :
    X.ScheduledRun base z0 (X.withRests z0 ωs) ∧ X.applicationSteps (X.withRests z0 ωs) = ωs ∧
      (X.withRests z0 ωs).foldl X.F z0 = ωs.foldl X.F z0 :=
  ⟨scheduledRun_insertRests X.scheme hcap (valid := X.kindValid) (fun _ _ h => h)
      (fun _ => rfl) X.F_restWitness ωs base z0 h,
    lightSteps_insertRests hcap X.F X.restWitness ωs base z0,
    foldl_insertRests X.scheme (cap := X.cap) (rest := X.restWitness) X.F_restWitness ωs base z0⟩

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **The honest run of an application run of `m` steps has `m` application steps**: its length
less the refresh steps that the schedule places in it is `m`, for a positive cap. -/
theorem withRests_length (hcap : 0 < X.cap) (z0 : X.shape.State) (ωs : List X.shape.Witness) :
    (X.withRests z0 ωs).length - restCount X.cap base (X.withRests z0 ωs).length =
      ωs.length := by
  have h := lightSteps_length_eq X.cap (X.withRests z0 ωs) base
  rw [show lightSteps X.cap base (X.withRests z0 ωs) = ωs from
    lightSteps_insertRests hcap X.F X.restWitness ωs base z0] at h
  exact h.symm

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The honest run of an application run of `m` steps has at most `3 · m` steps. -/
theorem withRests_length_le (z0 : X.shape.State) (ωs : List X.shape.Witness) :
    (X.withRests z0 ωs).length ≤ 3 * ωs.length :=
  insertRests_length_le X.F X.restWitness ωs base z0

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
