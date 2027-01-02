import ProtogaLattice.Spec.IVC.Scheme.TwoSlot
import ProtogaLattice.Proofs.IVC.Scheme.Lemma17

/-!
# The two-slot IVC: schedule, knowledge soundness and completeness

* `verify_eq_some_iff`, `verify_schedule`, `refresh_at_cap`, `light_below_cap`: what `NIFS.V`
  accepts, and that an accepted fold advances the schedule. A refresh is accepted at depth `cap`
  alone and a light fold below it.
* `verify_within`: an accepted fold keeps both depths within the cap, forwards and backwards. The
  backward direction makes the running relation of a fold's input follow from its output's, so the
  fold's knowledge soundness does not ask an extractor for a schedule the verifier never checked.
* `transition_schedule`, `reached_schedule`, `run_schedule`, `run_default`: the running instance
  after `i` steps of the augmented transition has the schedule `afterFolds cap (i − 1)`, and `n`
  accepted folds from the default running instance leave `afterFolds cap n`, within the cap.
* `running_of_selected`: for an accepted fold whose output is in the running relation, an opening
  of the selected slot of the input puts the input in the running relation.
* `finalCheck_relaxes`, `circuitSound`, `knowledgeSound`, `knowledgeSoundAt`: Lemma 17's conclusion
  for the two-slot scheme at any number of steps, from the fold's knowledge soundness, the
  soundness of both circuits, and closure of one stage class or of a class per remaining depth.
* `Honest`, `fold_honest`, `first_honest`, `advance_honest`, `steps_honest`, `complete`: the honest
  prover's final proof is accepted for every valid run, from a complete fold and a complete circuit
  of each kind.
-/

namespace ProtogaLattice.Protocols.TwoSlot

open ProtogaLattice.Protocols.IVC

/-! ## The schedule's step -/

theorem Schedule.kind_light_iff (s : Schedule) (cap : ℕ) :
    s.kind cap = .light ↔ s.activeDepth < cap := by
  unfold Schedule.kind
  split <;> simp [*]

theorem Schedule.kind_refresh_iff (s : Schedule) (cap : ℕ) :
    s.kind cap = .refresh ↔ cap ≤ s.activeDepth := by
  unfold Schedule.kind
  split <;> simp [*]
  omega

theorem Schedule.advance_light {s : Schedule} {cap : ℕ} (h : s.kind cap = .light) :
    (s.advance cap).depths.get s.previous = s.activeDepth + 1 := by
  simp [Schedule.advance, Slots.selected, h]

theorem Schedule.advance_refresh {s : Schedule} {cap : ℕ} (h : s.kind cap = .refresh) :
    (s.advance cap).depths.get s.previous = 0 := by
  simp [Schedule.advance, Slots.selected, h]

/-- A schedule whose selected depth is at most the cap is within the cap when its successor is. -/
theorem Schedule.within_of_advance {s : Schedule} {cap : ℕ} (active : s.activeDepth ≤ cap)
    (h : (s.advance cap).within cap) : s.within cap := by
  intro slot
  by_cases selected : slot = s.previous
  · subst selected
    exact active
  · rw [← s.unchanged cap slot selected]
    exact h slot

variable {X : Shape}

/-! ## The fold verifier -/

/-- `NIFS.V` accepts with `U'` exactly when the fresh instance has the kind of the circuit that ran
last, the proof has the kind that the schedule selects, the selected depth is at most `cap`, and
the selected fold accepts on the selected slot at its depth with an accumulator that replaces
it. -/
theorem verify_eq_some_iff (cap : ℕ) (folds : Folds X) (key : X.Key) (U : Running X.Acc)
    (u : Fresh X.Inst) (π : X.LightProof ⊕ X.RefreshProof) (U' : Running X.Acc) :
    verify cap folds key U u π = some U' ↔
      u.kind = U.schedule.previous ∧ proofKind π = U.schedule.kind cap ∧
        U.schedule.activeDepth ≤ cap ∧
        ∃ acc, folds.apply key u.kind U.schedule.activeDepth U.active u.inst π = some acc ∧
          U.next cap acc = U' := by
  unfold verify
  split
  · rename_i h
    simp only [Option.map_eq_some_iff]
    exact ⟨fun ⟨a, ha, hU⟩ => ⟨h.1, h.2.1, h.2.2, a, ha, hU⟩, fun ⟨_, _, _, a, ha, hU⟩ => ⟨a, ha, hU⟩⟩
  · rename_i h
    simp only [reduceCtorEq, false_iff]
    exact fun ⟨a, b, c, _⟩ => h ⟨a, b, c⟩

section Accepted

variable {cap : ℕ} {folds : Folds X} {key : X.Key} {U U' : Running X.Acc} {u : Fresh X.Inst}

/-- An accepted fold advances the schedule. -/
theorem verify_schedule {π : X.LightProof ⊕ X.RefreshProof}
    (h : verify cap folds key U u π = some U') : U'.schedule = U.schedule.advance cap := by
  obtain ⟨-, -, -, acc, -, rfl⟩ := (verify_eq_some_iff ..).mp h
  rfl

/-- A refresh is accepted at depth `cap` alone. -/
theorem refresh_at_cap {π : X.RefreshProof} (h : verify cap folds key U u (.inr π) = some U') :
    U.schedule.activeDepth = cap := by
  obtain ⟨-, kind, active, -⟩ := (verify_eq_some_iff ..).mp h
  exact le_antisymm active ((Schedule.kind_refresh_iff ..).mp kind.symm)

/-- A light fold is accepted below the cap alone. -/
theorem light_below_cap {π : X.LightProof} (h : verify cap folds key U u (.inl π) = some U') :
    U.schedule.activeDepth < cap := by
  obtain ⟨-, kind, -⟩ := (verify_eq_some_iff ..).mp h
  exact (Schedule.kind_light_iff ..).mp kind.symm

/-- An accepted fold's output has both depths within the cap exactly when its input has. -/
theorem verify_within {π : X.LightProof ⊕ X.RefreshProof}
    (h : verify cap folds key U u π = some U') :
    U'.schedule.within cap ↔ U.schedule.within cap := by
  rw [verify_schedule h]
  obtain ⟨-, -, active, -⟩ := (verify_eq_some_iff ..).mp h
  exact ⟨Schedule.within_of_advance active, Schedule.bounded _ cap⟩

end Accepted

/-! ## The schedule along a run -/

variable (S : Config X)

/-- The augmented transition leaves the base schedule at step `0` and advances it afterwards. -/
theorem transition_schedule {inp : Input X.types} {out : Output X.types}
    (h : S.scheme.Transition inp out) :
    out.runningNext.schedule =
      if inp.iteration = 0 then base else inp.running.schedule.advance S.cap := by
  obtain ⟨-, -, -, ⟨first, -, default⟩ | ⟨later, -, accepted⟩⟩ := h
  · rw [ite_eq_left first, default]
    rfl
  · rw [ite_eq_right (by omega)]
    exact verify_schedule accepted

theorem Reached.positive {S : Config X} {i : ℕ} {U : Running X.Acc} (h : Reached S i U) :
    1 ≤ i := by
  cases h <;> omega

/-- After `i` steps of the augmented transition the schedule is `afterFolds cap (i − 1)`: the base
step folds nothing. -/
theorem reached_schedule {i : ℕ} {U : Running X.Acc} (h : Reached S i U) :
    U.schedule = afterFolds S.cap (i - 1) := by
  induction h with
  | base first holds =>
    rw [transition_schedule S holds, ite_eq_left first]
    rfl
  | step prior index holds ih =>
    obtain ⟨j, rfl⟩ : ∃ j, _ = j + 1 := ⟨_, (Nat.sub_add_cancel prior.positive).symm⟩
    rw [transition_schedule S holds, ite_eq_right (by omega), ih]
    rfl

/-- After `i` steps of the augmented transition both depths are within the cap. -/
theorem reached_within {i : ℕ} {U : Running X.Acc} (h : Reached S i U) :
    U.schedule.within S.cap := by
  rw [reached_schedule S h]
  exact all_depths_bounded _ _

/-- Folds accepted in a row from the schedule after `n` folds leave the schedule after
`n + transcript.length` folds. -/
theorem run_schedule :
    ∀ (transcript : List (Fresh X.Inst × (X.LightProof ⊕ X.RefreshProof))) (U U' : Running X.Acc)
      (n : ℕ), U.schedule = afterFolds S.cap n → S.run U transcript = some U' →
      U'.schedule = afterFolds S.cap (n + transcript.length)
  | [], U, U', n, start, h => by
    simp only [Config.run, Option.some.injEq] at h
    subst h
    simpa using start
  | f :: rest, U, U', n, start, h => by
    simp only [Config.run, Option.bind_eq_some_iff] at h
    obtain ⟨V, accepted, later⟩ := h
    have next : V.schedule = afterFolds S.cap (n + 1) := by
      rw [verify_schedule accepted, start]
      rfl
    rw [run_schedule rest V U' (n + 1) next later, List.length_cons]
    congr 1
    omega

/-- `n` folds accepted in a row from the default running instance leave the schedule
`afterFolds cap n`, with both depths within the cap. -/
theorem run_default {transcript : List (Fresh X.Inst × (X.LightProof ⊕ X.RefreshProof))}
    {U : Running X.Acc} (h : S.run S.default transcript = some U) :
    U.schedule = afterFolds S.cap transcript.length ∧ U.schedule.within S.cap := by
  have schedule : U.schedule = afterFolds S.cap transcript.length := by
    simpa using run_schedule S transcript S.default U 0 rfl h
  exact ⟨schedule, schedule ▸ all_depths_bounded _ _⟩

/-! ## Knowledge soundness -/

/-- The final check implies the running relation when the honest bound of each depth up to the cap
is inside the extraction bound. -/
theorem finalCheck_relaxes {cap : ℕ} {limit γ : ℕ → ℕ} {O : Opens X}
    (inside : ∀ d ≤ cap, ∀ slot a W, O.acc slot (limit d) a W → O.acc slot (γ d) a W) {k : ℕ}
    {U : Running X.Acc} {W : Slots X.AccWitness} (h : finalCheck cap limit O k U W) :
    (relations cap γ O).running k U W :=
  ⟨h.1, fun slot => inside _ (h.1 slot) _ _ _ (h.2 slot)⟩

/-- What an extractor owes for an accepted fold whose output is in the running relation: an
opening of the selected slot of the input at the bound of its depth. The other slot's witness and
both depths within the cap come from the output. -/
theorem running_of_selected {cap : ℕ} {γ : ℕ → ℕ} {O : Opens X} {folds : Folds X} {key : X.Key}
    {U U' : Running X.Acc} {u : Fresh X.Inst} {π : X.LightProof ⊕ X.RefreshProof}
    (accepted : verify cap folds key U u π = some U') {k k' : ℕ} {W' : Slots X.AccWitness}
    (output : (relations cap γ O).running k' U' W') {w : X.AccWitness}
    (selected : O.acc U.schedule.previous (γ U.schedule.activeDepth) U.active w) :
    (relations cap γ O).running k U (W'.replace U.schedule.previous w) := by
  refine ⟨(verify_within accepted).mp output.1, fun slot => ?_⟩
  by_cases same : slot = U.schedule.previous
  · subst same
    rw [Slots.selected]
    exact selected
  · obtain ⟨-, -, -, acc, -, rfl⟩ := (verify_eq_some_iff ..).mp accepted
    have other := output.2 slot
    rw [Slots.inactive _ _ _ _ same]
    change O.acc slot (γ ((U.schedule.advance cap).depths.get slot))
      ((U.slots.replace U.schedule.previous acc).get slot) (W'.get slot) at other
    rwa [Schedule.unchanged _ _ _ same, Slots.inactive _ _ _ _ same] at other

/-- Soundness of the light and of the refresh circuit gives Construction 2's `CircuitSound`. -/
theorem circuitSound (γ : ℕ → ℕ) (O : Opens X)
    (light : ∀ x w, O.fresh .light x w →
      S.scheme.Transition (O.read w).1 (O.read w).2 ∧ S.out ⟨.light, x⟩ = (O.read w).2.x)
    (refresh : ∀ x w, O.fresh .refresh x w →
      S.scheme.Transition (O.read w).1 (O.read w).2 ∧ S.out ⟨.refresh, x⟩ = (O.read w).2.x) :
    S.scheme.CircuitSound (relations S.cap γ O) := by
  rintro ⟨kind, x⟩ w h
  cases kind
  · exact light x w h
  · exact refresh x w h

/-- Knowledge soundness of the two-slot IVC in Lemma 17's shape, for claims of at most `n` steps at
any `n`: from the soundness of both circuits, honest bounds inside the extraction bounds up to the
cap, the fold's knowledge soundness (`Assumption1`) and `Closed`, every admitted adversary has `n`
stages of efficient extractors after which at most an `n ε` share of its tapes and coins carry an
accepted claim without the witnesses of a valid run, two preimages with one hash, or a break.

`Assumption1` and `Closed` are hypotheses. `Closed` at a depth polynomial in the security parameter
asks that `n` nested extractors stay admitted, and nobody has discharged it: the library proves it
for no admission predicate at such depths. `Closed` fixes one admission class for every stage. Each
stage's adversary contains the stage before it and that stage's extractor, so one fixed cost
profile is not expected to hold beyond constant depth. `knowledgeSoundAt` takes a class per
remaining depth instead. -/
theorem knowledgeSound (γ limit : ℕ → ℕ) (O : Opens X)
    (inside : ∀ d ≤ S.cap, ∀ slot a W, O.acc slot (limit d) a W → O.acc slot (γ d) a W)
    (light : ∀ x w, O.fresh .light x w →
      S.scheme.Transition (O.read w).1 (O.read w).2 ∧ S.out ⟨.light, x⟩ = (O.read w).2.x)
    (refresh : ∀ x w, O.fresh .refresh x w →
      S.scheme.Transition (O.read w).1 (O.read w).2 ∧ S.out ⟨.refresh, x⟩ = (O.read w).2.x)
    {Admitted : NifsAdversary X.types → Prop}
    {StageAdmitted : Stage X.types (Slots X.AccWitness) → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (fold : Assumption1 S.scheme (relations S.cap γ O) Admitted Efficient ε)
    (closed : Closed S.scheme (relations S.cap γ O) Admitted StageAdmitted Efficient)
    (A : Adversary X.types (Slots X.AccWitness)) (n : ℕ)
    (admitted : StageAdmitted (A.stage S.scheme fun _ _ W => W))
    (depth : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain S.scheme (relations S.cap γ O) (A.stage S.scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures S.scheme (relations S.cap γ O) (finalCheck S.cap limit O)).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape := by
  obtain ⟨ch, efficient, bound⟩ := Scheme.knowledgeSound _ _ fold
    (circuitSound S γ O light refresh) closed A n
    (deciderSound_clear _ _ (fun _ _ _ h => finalCheck_relaxes inside h) A) admitted depth
  exact ⟨ch, efficient, by simpa using bound⟩

/-- `knowledgeSound` against a family of stage classes indexed by the stages left, in the shape of
`Protocols.IVC.chain_exists_at`: a stage with `k + 1` stages left gives an admitted fold adversary,
and an efficient extractor leaves a stage of the class with `k` left. The classes may grow with
the stages already run, which one fixed class (`Closed`) does not allow. The fold's knowledge
soundness and both closure premises are hypotheses. -/
theorem knowledgeSoundAt (γ limit : ℕ → ℕ) (O : Opens X)
    (inside : ∀ d ≤ S.cap, ∀ slot a W, O.acc slot (limit d) a W → O.acc slot (γ d) a W)
    (light : ∀ x w, O.fresh .light x w →
      S.scheme.Transition (O.read w).1 (O.read w).2 ∧ S.out ⟨.light, x⟩ = (O.read w).2.x)
    (refresh : ∀ x w, O.fresh .refresh x w →
      S.scheme.Transition (O.read w).1 (O.read w).2 ∧ S.out ⟨.refresh, x⟩ = (O.read w).2.x)
    {Admitted : NifsAdversary X.types → Prop}
    {StageAdmittedAt : ℕ → Stage X.types (Slots X.AccWitness) → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (fold : Assumption1 S.scheme (relations S.cap γ O) Admitted Efficient ε)
    (nifs : ∀ k st, StageAdmittedAt (k + 1) st → Admitted st.nifs)
    (next : ∀ k st (E : NifsExtractor st.nifs), StageAdmittedAt (k + 1) st →
      Efficient st.nifs E → StageAdmittedAt k (st.next S.scheme (relations S.cap γ O) E))
    (A : Adversary X.types (Slots X.AccWitness)) (n : ℕ)
    (admitted : StageAdmittedAt n (A.stage S.scheme fun _ _ W => W))
    (depth : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain S.scheme (relations S.cap γ O) (A.stage S.scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures S.scheme (relations S.cap γ O) (finalCheck S.cap limit O)).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape := by
  classical
  have clear := deciderSound_clear S.scheme (relations S.cap γ O)
    (fun _ _ _ h => finalCheck_relaxes inside h) A
  have start : (((A.stage S.scheme fun _ _ W => W).bad S.scheme (relations S.cap γ O)
      (S.scheme.Accepts (finalCheck S.cap limit O)) n).card : ℝ) ≤
      0 * Fintype.card (A.stage S.scheme fun _ _ W => W).Tape := by
    refine le_trans (Nat.cast_le.mpr (Finset.card_le_card fun t ht => ?_)) clear
    obtain ⟨-, accepted, bad⟩ := Finset.mem_filter.mp ht
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, accepted,
      fun opened => bad (Pending.good_start opened (depth t))⟩
  obtain ⟨ch, efficient, bound⟩ := chain_exists_at fold (circuitSound S γ O light refresh) nifs
    next n _ 0 admitted start
  exact ⟨ch, efficient, by simpa [Stage.failures] using bound⟩

/-! ## Completeness -/

/-- Replacing the selected slot by an accumulator that opens at the next schedule's depth keeps
both slots open. -/
theorem Opens.slots_next (O : Opens X) {cap : ℕ} {bound : ℕ → ℕ} {U : Running X.Acc}
    {W : Slots X.AccWitness} (h : O.slots cap bound U W) {a : X.Acc} {w : X.AccWitness}
    (opens : O.acc U.schedule.previous
      (bound ((U.schedule.advance cap).depths.get U.schedule.previous)) a w) :
    O.slots cap bound (U.next cap a) (W.replace U.schedule.previous w) := by
  refine ⟨Schedule.bounded _ cap h.1, fun slot => ?_⟩
  by_cases selected : slot = U.schedule.previous
  · subst selected
    show O.acc U.schedule.previous (bound ((U.schedule.advance cap).depths.get U.schedule.previous))
      ((U.slots.replace U.schedule.previous a).get U.schedule.previous)
      ((W.replace U.schedule.previous w).get U.schedule.previous)
    rw [Slots.selected, Slots.selected]
    exact opens
  · show O.acc slot (bound ((U.schedule.advance cap).depths.get slot))
      ((U.slots.replace U.schedule.previous a).get slot) ((W.replace U.schedule.previous w).get slot)
    rw [Slots.inactive _ _ _ _ selected, Slots.inactive _ _ _ _ selected,
      Schedule.unchanged _ _ _ selected]
    exact h.2 slot

/-- The honest prover's state after step `i ≥ 1`, from `z_0`: `U_i` has the schedule after `i − 1`
folds and opens at the honest bounds, `u_i` has the kind of the circuit that ran last and opens,
and it carries `hash(vk, i, z_0, z_i, U_i)`. -/
structure Honest (limit : ℕ → ℕ) (O : Opens X) (z0 : X.State) (i : ℕ) (ps : ProverState X) :
    Prop where
  schedule : ps.running.schedule = afterFolds S.cap (i - 1)
  opens : O.slots S.cap limit ps.running ps.witness
  kind : ps.fresh.kind = ps.running.schedule.previous
  fresh : O.fresh ps.fresh.kind ps.fresh.inst ps.w
  out : S.out ps.fresh = S.hash ⟨S.key, i, z0, ps.zi, ps.running⟩

variable (H : Prover X) {limit : ℕ → ℕ} {O : Opens X} {bound : ℕ}
  (correct : H.Correct S limit O bound) {z0 : X.State}

include correct in
/-- From an honest state, `NIFS.V` accepts the honest fold of `u_i` into `U_i`, and the result
opens at the honest bounds of the advanced schedule. -/
theorem fold_honest {i : ℕ} {ps : ProverState X} (h : Honest S limit O z0 i ps) :
    verify S.cap S.folds S.key ps.running ps.fresh (H.fold S ps).1 = some (H.fold S ps).2.1 ∧
      O.slots S.cap limit (H.fold S ps).2.1 (H.fold S ps).2.2 ∧
      (H.fold S ps).2.1.schedule = ps.running.schedule.advance S.cap := by
  have active : ps.running.schedule.activeDepth ≤ S.cap := h.opens.1 _
  have selected : ∀ {bound a w}, O.acc ps.fresh.kind bound a w →
      O.acc ps.running.schedule.previous bound a w := fun opened => h.kind ▸ opened
  have before : O.acc ps.fresh.kind (limit ps.running.schedule.activeDepth) ps.running.active
      (ps.witness.get ps.running.schedule.previous) := by
    rw [h.kind]
    exact h.opens.2 _
  cases selects : ps.running.schedule.kind S.cap with
  | light =>
    obtain ⟨accepted, opens⟩ := correct.light ps.fresh.kind ps.running.active
      (ps.witness.get ps.running.schedule.previous) ps.fresh.inst ps.w _
      ((Schedule.kind_light_iff ..).mp selects) before h.fresh
    simp only [Prover.fold, selects]
    refine ⟨(verify_eq_some_iff ..).mpr ⟨h.kind, selects ▸ rfl, active, _, accepted, rfl⟩,
      O.slots_next h.opens ?_, rfl⟩
    rw [Schedule.advance_light selects]
    exact selected opens
  | refresh =>
    have full : ps.running.schedule.activeDepth = S.cap :=
      le_antisymm active ((Schedule.kind_refresh_iff ..).mp selects)
    obtain ⟨accepted, opens⟩ := correct.refresh ps.fresh.kind ps.running.active
      (ps.witness.get ps.running.schedule.previous) ps.fresh.inst ps.w (full ▸ before) h.fresh
    rw [← full] at accepted opens
    simp only [Prover.fold, selects]
    refine ⟨(verify_eq_some_iff ..).mpr ⟨h.kind, selects ▸ rfl, active, _, accepted, rfl⟩,
      O.slots_next h.opens ?_, rfl⟩
    rw [Schedule.advance_refresh selects]
    exact selected opens

include correct in
/-- Step `0` with a witness valid at `z_0` leaves an honest state after step `1`. -/
theorem first_honest (positive : 0 < bound) (ω : X.Witness) (valid : S.valid z0 ω) :
    Honest S limit O z0 1 (H.first S z0 ω) := by
  have holds : S.scheme.Transition ⟨S.key, 0, z0, z0, S.default, H.blank, ω, H.blankProof⟩
      ⟨S.step z0 ω, S.default, S.hash ⟨S.key, 1, z0, S.step z0 ω, S.default⟩⟩ :=
    ⟨valid, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩
  obtain ⟨fresh, out⟩ := correct.write .light _ _ holds positive (Or.inl rfl)
  refine ⟨rfl, ⟨fun slot => ?_, fun slot => ?_⟩, rfl, fresh, out⟩
  · cases slot <;> exact Nat.zero_le _
  · cases slot <;> exact correct.init _

include correct in
/-- Step `i ≥ 1` below the bound with a witness valid at `z_i` keeps the state honest. -/
theorem advance_honest {i : ℕ} {ps : ProverState X} (h : Honest S limit O z0 i ps) (hi : 1 ≤ i)
    (below : i < bound) (ω : X.Witness) (valid : S.valid ps.zi ω) :
    Honest S limit O z0 (i + 1) (H.advance S z0 i ps ω) := by
  obtain ⟨accepted, opens, schedule⟩ := fold_honest S H correct h
  have holds : S.scheme.Transition
      ⟨S.key, i, z0, ps.zi, ps.running, ps.fresh, ω, (H.fold S ps).1⟩
      ⟨S.step ps.zi ω, (H.fold S ps).2.1,
        S.hash ⟨S.key, i + 1, z0, S.step ps.zi ω, (H.fold S ps).2.1⟩⟩ :=
    ⟨valid, rfl, rfl, Or.inr ⟨hi, h.out, accepted⟩⟩
  obtain ⟨fresh, out⟩ := correct.write (ps.running.schedule.kind S.cap) _ _ holds below (Or.inr rfl)
  refine ⟨?_, opens, ?_, fresh, out⟩
  · show (H.fold S ps).2.1.schedule = afterFolds S.cap (i + 1 - 1)
    obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by omega⟩
    rw [schedule, h.schedule]
    rfl
  · show ps.running.schedule.kind S.cap = (H.fold S ps).2.1.schedule.previous
    rw [schedule]
    rfl

include correct in
/-- The honest steps from an honest state after step `i ≥ 1`, with witnesses valid along the run
from `z_i`, stay honest while `i + n ≤ bound`, and take `z_i` through the application. -/
theorem steps_honest : ∀ (ωs : List X.Witness) (i : ℕ) (ps : ProverState X),
    Honest S limit O z0 i ps → 1 ≤ i → i + ωs.length ≤ bound → S.scheme.ValidRun ps.zi ωs →
      Honest S limit O z0 (i + ωs.length) (H.steps S z0 i ps ωs) ∧
        (H.steps S z0 i ps ωs).zi = ωs.foldl S.step ps.zi
  | [], _, _, h, _, _, _ => ⟨h, rfl⟩
  | ω :: ωs, i, ps, h, hi, fits, ⟨valid, later⟩ => by
    have next := advance_honest S H correct h hi (by simp at fits; omega) ω valid
    obtain ⟨honest, state⟩ := steps_honest ωs (i + 1) _ next (by omega)
      (by simp at fits; omega) later
    rw [show i + 1 + ωs.length = i + (ω :: ωs).length by simp; omega] at honest
    exact ⟨honest, state⟩

include correct in
/-- Completeness of the two-slot IVC: from a complete fold and a complete circuit of each kind
below `bound` iterations, the honest prover's final proof is accepted for every valid run of at
most `bound` steps. -/
theorem complete : S.scheme.Complete (finalCheck S.cap limit O) (H.prove S) bound := by
  intro z0 ws valid fits
  cases ws with
  | nil => exact ⟨rfl, rfl⟩
  | cons ω ωs =>
    obtain ⟨first, later⟩ := valid
    have start := first_honest S H correct (z0 := z0) (by simp at fits; omega) ω first
    obtain ⟨honest, state⟩ := steps_honest S H correct ωs 1 _ start le_rfl
      (by simp at fits; omega) later
    rw [show 1 + ωs.length = (ω :: ωs).length by simp; omega] at honest
    obtain ⟨accepted, opens, -⟩ := fold_honest S H correct honest
    refine ⟨by simp, ?_, _, accepted, opens⟩
    refine honest.out.trans ?_
    rw [state]
    rfl

end ProtogaLattice.Protocols.TwoSlot
