import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotScheduled
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery

/-!
# A run on the schedule of exactly `n` steps, from the application's run

Decision record: `paper/decisions/DR-046-application-free-refresh.md`.
`LaneTwoSlotIVC.scheduledRun_application` reads the application's run off a run on the
schedule. Here is the converse at every length: a valid run of the application of
`n − restCount cap base n` steps is the light steps of a run on the schedule of exactly `n`
steps to the same state. A length that ends in refresh steps is reached by rests after the
application's last step, which `withRests` does not put.

* `restCount_le`: the refresh steps among `n` steps are at most `n`.
* `exists_scheduledRun`: **a valid run of the application of `n` steps less the schedule's
  refresh steps is the light steps of a run on the schedule of `n` steps.**
* `LaneTwoSlotIVC.scheduledRun_iff_application`: **a claim of `n` steps has a run on the
  schedule exactly when it has a valid run of the application of
  `n − restCount cap base n` steps**, to the same state.
* `VariantR.noValidRun_iff`: `NoValidRun` is that the claim has no run on the schedule.
* `restCount_insertRests_pred`, `LaneTwoSlotIVC.withRests_ends_light`: **the honest claim does
  not end in a refresh step.**
-/

namespace ProtogaLattice.Protocols.TwoSlot

open ProtogaLattice.Protocols.IVC

theorem restCount_le (cap : ℕ) : ∀ (n : ℕ) (s : Schedule), restCount cap s n ≤ n
  | 0, _ => le_rfl
  | n + 1, s => by
    have ih := restCount_le cap n (s.advance cap)
    rw [restCount]
    split_ifs <;> omega

/-- **A valid run of the application of `n` steps less the schedule's refresh steps is the
light steps of a run on the schedule of exactly `n` steps**, to the same state, when the
application's witnesses are valid for a light step and a rest is valid for a refresh step and
keeps the state. The cap is not read: a refresh step takes a rest wherever the schedule
places it, after the application's last step too. -/
theorem exists_scheduledRun {T : Types} (S : IVC.Scheme T) {cap : ℕ}
    {valid : CircuitKind → T.State → T.Witness → Prop} {rest : T.State → T.Witness}
    (light : ∀ z w, S.valid z w → valid .light z w)
    (rests : ∀ z, valid .refresh z (rest z)) (keeps : ∀ z, S.step z (rest z) = z) :
    ∀ (n : ℕ) (s : Schedule) (z : T.State) (ωs : List T.Witness),
      ωs.length + restCount cap s n = n → S.ValidRun z ωs →
      ∃ ws : List T.Witness, ws.length = n ∧ ScheduledRun cap valid S.step s z ws ∧
        lightSteps cap s ws = ωs ∧ ws.foldl S.step z = ωs.foldl S.step z
  | 0, _, _, ωs, count, _ => by
    obtain rfl : ωs = [] := List.length_eq_zero_iff.mp (by simpa [restCount] using count)
    exact ⟨[], rfl, trivial, rfl, rfl⟩
  | n + 1, s, z, ωs, count, run => by
    rw [restCount] at count
    cases hs : s.previous with
    | light =>
      rw [hs, ite_eq_right (by decide), Nat.zero_add] at count
      rcases ωs with _ | ⟨w, ωs⟩
      · have := restCount_le cap n (s.advance cap)
        simp only [List.length_nil] at count
        omega
      obtain ⟨hw, hrun⟩ := run
      obtain ⟨ws, length, scheduled, lights, last⟩ :=
        exists_scheduledRun S (cap := cap) light rests keeps n (s.advance cap) (S.step z w) ωs
          (by simp only [List.length_cons] at count; omega) hrun
      refine ⟨w :: ws, by rw [List.length_cons, length], ⟨by rw [hs]; exact light z w hw,
        scheduled⟩, ?_, ?_⟩
      · simp only [lightSteps, hs, ↓reduceIte, lights]
      · simp only [List.foldl_cons, last]
    | refresh =>
      rw [hs, ite_eq_left rfl] at count
      obtain ⟨ws, length, scheduled, lights, last⟩ :=
        exists_scheduledRun S (cap := cap) light rests keeps n (s.advance cap) z ωs (by omega) run
      refine ⟨rest z :: ws, by rw [List.length_cons, length], ⟨by rw [hs]; exact rests z,
        by rw [keeps]; exact scheduled⟩, ?_, ?_⟩
      · simp only [lightSteps, hs, reduceCtorEq, ↓reduceIte, lights]
      · simp only [List.foldl_cons, keeps, last]

variable {σ ω : Type}

/-- **A run with the rests put in does not end in a refresh step**, for a positive cap: the
refresh steps among all its steps are those among all but the last. The rests are put before
a step of the run only. -/
theorem restCount_insertRests_pred {cap : ℕ} (hcap : 0 < cap) (step : σ → ω → σ)
    (rest : σ → ω) : ∀ (ws : List ω) (s : Schedule) (z : σ), ws ≠ [] →
      restCount cap s (insertRests cap step rest s z ws).length =
        restCount cap s ((insertRests cap step rest s z ws).length - 1)
  | [], _, _, nonempty => absurd rfl nonempty
  | w :: ws, s, z, _ => by
    have last : ∀ (s' : Schedule) (z' : σ),
        restCount cap s' (insertRests cap step rest s' z' ws).length =
          restCount cap s' ((insertRests cap step rest s' z' ws).length - 1) := by
      intro s' z'
      rcases ws with _ | ⟨w', ws⟩
      · rfl
      · exact restCount_insertRests_pred hcap step rest (w' :: ws) s' z' (List.cons_ne_nil _ _)
    have shift : ∀ (t : Schedule) (z' : σ), t.previous = .light →
        restCount cap t ((insertRests cap step rest (t.advance cap) z' ws).length + 1) =
          restCount cap t (insertRests cap step rest (t.advance cap) z' ws).length := by
      intro t z' light
      have h := last (t.advance cap) z'
      generalize insertRests cap step rest (t.advance cap) z' ws = tail at h ⊢
      rcases tail with _ | ⟨a, l⟩
      · simp [restCount, light]
      · simp only [List.length_cons, Nat.add_sub_cancel] at h ⊢
        exact congrArg (fun x => (if t.previous = .refresh then 1 else 0) + x) h
    unfold insertRests
    cases hs : s.previous with
    | light =>
      simp only [↓reduceIte, List.length_cons, Nat.add_sub_cancel]
      exact shift s _ hs
    | refresh =>
      cases hs' : (s.advance cap).previous with
      | light =>
        simp only [reduceCtorEq, ↓reduceIte, List.length_cons, Nat.add_sub_cancel]
        exact congrArg (fun x => (if s.previous = .refresh then 1 else 0) + x)
          (shift (s.advance cap) _ hs')
      | refresh =>
        simp only [reduceCtorEq, ↓reduceIte, List.length_cons, Nat.add_sub_cancel]
        exact congrArg (fun x => (if s.previous = .refresh then 1 else 0) +
            ((if (s.advance cap).previous = .refresh then 1 else 0) + x))
          (shift ((s.advance cap).advance cap) _ (Schedule.light_after_two hcap s hs hs'))

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

/-- **A claim of `n` steps has a run on the schedule exactly when it has a valid run of the
application of `n − restCount X.cap base n` steps.** From `z_0` to `z_n`: some `n` witnesses
are a run on the schedule that ends in `z_n` if and only if some
`n − restCount X.cap base n` witnesses are a valid run of the application that ends in
`z_n`. From left to right the application's run is the light steps
(`scheduledRun_application`). From right to left the run on the schedule puts a rest at every
refresh step among the `n`, those after the application's last step included
(`exists_scheduledRun`). -/
theorem scheduledRun_iff_application (n : ℕ) (z0 zn : X.shape.State) :
    (∃ ws : List X.shape.Witness, ws.length = n ∧ X.ScheduledRun base z0 ws ∧
        ws.foldl X.F z0 = zn) ↔
      ∃ ωs : List X.shape.Witness, ωs.length = n - restCount X.cap base n ∧
        X.scheme.ValidRun z0 ωs ∧ ωs.foldl X.F z0 = zn := by
  constructor
  · rintro ⟨ws, rfl, run, last⟩
    obtain ⟨count, valid, same⟩ := X.scheduledRun_application run
    exact ⟨X.applicationSteps ws, count, valid, same.trans last⟩
  · rintro ⟨ωs, count, valid, last⟩
    have le := restCount_le X.cap n base
    obtain ⟨ws, length, run, -, same⟩ := exists_scheduledRun X.scheme (cap := X.cap)
      (valid := X.kindValid) (rest := X.restWitness) (fun _ _ h => h) (fun _ => rfl)
      X.F_restWitness n base z0 ωs (by omega) valid
    exact ⟨ws, length, run, same.trans last⟩

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **The honest claim does not end in a refresh step**, for a positive cap: the refresh
steps among the steps of `withRests` of a run of at least one step are those among all but
the last, so no shorter claim holds the same number of application steps. -/
theorem withRests_ends_light (hcap : 0 < X.cap) (z0 : X.shape.State)
    {ωs : List X.shape.Witness} (nonempty : ωs ≠ []) :
    restCount X.cap base (X.withRests z0 ωs).length =
      restCount X.cap base ((X.withRests z0 ωs).length - 1) :=
  restCount_insertRests_pred hcap X.F X.restWitness ωs base z0 nonempty

namespace VariantR

variable {X} {K : Type} [Field K] [Algebra (ZMod q) K] {cp ν lam l₂ sp tq ρ : ℕ}
  (R : X.VariantR K cp ν lam l₂ sp tq ρ)

/-- **A claim has no valid run of the application exactly when it has no run on the
schedule.** `NoValidRun` of a claim of `n` steps from `z_0` to `z_n` holds if and only if no
`n` witnesses are a run on the schedule from `z_0` that ends in `z_n`
(`scheduledRun_iff_application`). -/
theorem noValidRun_iff {P : Type} (c : Claim R.types P) :
    R.NoValidRun c ↔
      ¬ ∃ ws : List X.shape.Witness, ws.length = c.steps ∧ R.ScheduledRun base c.z0 ws ∧
        ws.foldl R.scheme.step c.z0 = c.zn := by
  have same := X.scheduledRun_iff_application c.steps c.z0 c.zn
  constructor
  · intro none scheduled
    obtain ⟨ωs, run⟩ := same.mp scheduled
    exact none ωs run
  · intro none ωs run
    exact none (same.mpr ⟨ωs, run⟩)

end VariantR

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
