import ProtogaLattice.Proofs.IVC.Scheme.TwoSlot
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotHonestLog

/-!
# What the honest two-slot prover runs its circuits on

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Variant L". The list
`Prover.written` (`Spec.IVC.Scheme.TwoSlotHonestLog`) of the kind, input and output of each step
circuit of an honest run, along `Prover.steps`.

* `length_writtenFrom`, `length_written`: one entry a step.
* `writtenFrom_head`, `writtenFrom_linked`, `written_linked`: each output's `x` is the state hash
  of the next input's preimage `(vk, i, z_0, z_i, U_i)`.
* `steps_fresh`, `prove_fresh`: the final proof's fresh instance is the instance that the last
  entry's circuit writes.
* `writtenFrom_served`, `written_served`: for a valid run within the bound of a correct prover,
  entry `j` is an input and output of the augmented transition at iteration `j`, its circuit
  serves it, and its kind is `stepKind cap j`.
* `map_kind_written`, `countP_kind_written`: so the kinds of a run are the schedule's, and a
  kind has `kindCount` steps.
-/

namespace ProtogaLattice.Protocols.TwoSlot

open ProtogaLattice.Protocols.IVC

variable {X : Shape} (S : Config X) (H : Prover X)

theorem length_writtenFrom (z0 : X.State) :
    ∀ (ωs : List X.Witness) (i : ℕ) (ps : ProverState X),
      (H.writtenFrom S z0 i ps ωs).length = ωs.length
  | [], _, _ => rfl
  | _ :: ωs, _, _ => congrArg (· + 1) (length_writtenFrom z0 ωs _ _)

theorem length_written (z0 : X.State) (ωs : List X.Witness) :
    (H.written S z0 ωs).length = ωs.length := by
  cases ωs with
  | nil => rfl
  | cons ω ωs => exact congrArg (· + 1) (length_writtenFrom S H z0 ωs _ _)

/-- The first circuit from the state after step `i` is run on `(vk, i, z_0, z_i, U_i)`. -/
theorem writtenFrom_head {z0 : X.State} {i : ℕ} {ps : ProverState X} {ωs : List X.Witness}
    {e : Written X} (h : (H.writtenFrom S z0 i ps ωs)[0]? = some e) :
    e.inp.prior = ⟨S.key, i, z0, ps.zi, ps.running⟩ := by
  cases ωs with
  | nil => simp [Prover.writtenFrom] at h
  | cons ω ωs =>
    simp only [Prover.writtenFrom, List.getElem?_cons_zero, Option.some.injEq] at h
    subst h
    rfl

/-- Each output's `x` is the state hash of what the next circuit is run on. -/
theorem writtenFrom_linked (z0 : X.State) :
    ∀ (ωs : List X.Witness) (i : ℕ) (ps : ProverState X) (j : ℕ) (e e' : Written X),
      (H.writtenFrom S z0 i ps ωs)[j]? = some e →
      (H.writtenFrom S z0 i ps ωs)[j + 1]? = some e' → e.out.x = S.hash e'.inp.prior
  | [], _, _, _, _, _, h, _ => by simp [Prover.writtenFrom] at h
  | ω :: ωs, i, ps, 0, e, e', h, h' => by
    simp only [Prover.writtenFrom, List.getElem?_cons_zero, Option.some.injEq,
      List.getElem?_cons_succ] at h h'
    subst h
    rw [writtenFrom_head S H h']
    rfl
  | ω :: ωs, i, ps, j + 1, e, e', h, h' =>
    writtenFrom_linked z0 ωs _ _ j e e'
      (by simpa only [Prover.writtenFrom, List.getElem?_cons_succ] using h)
      (by simpa only [Prover.writtenFrom, List.getElem?_cons_succ] using h')

/-- **The steps of an honest run chain through the state hash**: each circuit's output `x` is
the hash of the next circuit's `(vk, i, z_0, z_i, U_i)`. -/
theorem written_linked (z0 : X.State) (ωs : List X.Witness) (j : ℕ) (e e' : Written X)
    (h : (H.written S z0 ωs)[j]? = some e) (h' : (H.written S z0 ωs)[j + 1]? = some e') :
    e.out.x = S.hash e'.inp.prior := by
  cases ωs with
  | nil => simp [Prover.written] at h
  | cons ω ωs =>
    cases j with
    | zero =>
      simp only [Prover.written, List.getElem?_cons_zero, Option.some.injEq,
        List.getElem?_cons_succ] at h h'
      subst h
      rw [writtenFrom_head S H h']
      rfl
    | succ j =>
      exact writtenFrom_linked S H z0 ωs _ _ j e e'
        (by simpa only [Prover.written, List.getElem?_cons_succ] using h)
        (by simpa only [Prover.written, List.getElem?_cons_succ] using h')

/-- After the steps `i, i + 1, …`, the prover's fresh instance is the one that the last of
their circuits writes. -/
theorem steps_fresh (z0 : X.State) :
    ∀ (ωs : List X.Witness) (i : ℕ) (ps : ProverState X) (e : Written X),
      (H.writtenFrom S z0 i ps ωs).getLast? = some e →
      (H.steps S z0 i ps ωs).fresh = ⟨e.kind, (H.write e.kind e.inp e.out).1⟩
  | [], _, _, _, h => by simp [Prover.writtenFrom] at h
  | [ω], i, ps, e, h => by
    simp only [Prover.writtenFrom, List.getLast?_singleton, Option.some.injEq] at h
    subst h
    rfl
  | ω :: ω' :: ωs, i, ps, e, h =>
    steps_fresh z0 (ω' :: ωs) _ _ e
      (by simpa only [Prover.writtenFrom, List.getLast?_cons_cons] using h)

/-- **The final proof's fresh instance is the one that the last step's circuit writes.** -/
theorem prove_fresh (z0 : X.State) (ωs : List X.Witness)
    {p : FinalProof X.types (Slots X.AccWitness)} (hp : H.prove S z0 ωs = some p) {e : Written X}
    (he : (H.written S z0 ωs).getLast? = some e) :
    p.fresh = ⟨e.kind, (H.write e.kind e.inp e.out).1⟩ := by
  cases ωs with
  | nil => simp [Prover.prove] at hp
  | cons ω ωs =>
    simp only [Prover.prove, Option.some.injEq] at hp
    subst hp
    cases ωs with
    | nil =>
      simp only [Prover.written, Prover.writtenFrom, List.getLast?_singleton,
        Option.some.injEq] at he
      subst he
      rfl
    | cons ω' ωs =>
      exact steps_fresh S H z0 (ω' :: ωs) _ _ e
        (by simpa only [Prover.written, Prover.writtenFrom, List.getLast?_cons_cons] using he)

variable {limit : ℕ → ℕ} {O : Opens X} {bound : ℕ} (correct : H.Correct S limit O bound)
  {z0 : X.State}

include correct in
/-- From an honest state after step `i ≥ 1`, with witnesses valid along the run and within the
bound: the `j`-th circuit from there is run on an input and output of the augmented transition
at iteration `i + j`, the schedule selects its kind, and that kind is `stepKind cap (i + j)`. -/
theorem writtenFrom_served : ∀ (ωs : List X.Witness) (i : ℕ) (ps : ProverState X),
    Honest S limit O z0 i ps → 1 ≤ i → i + ωs.length ≤ bound → S.scheme.ValidRun ps.zi ωs →
      ∀ (j : ℕ) (e : Written X), (H.writtenFrom S z0 i ps ωs)[j]? = some e →
        S.scheme.Transition e.inp e.out ∧ e.inp.iteration = i + j ∧
          e.inp.running.schedule.kind S.cap = e.kind ∧ e.kind = stepKind S.cap (i + j)
  | [], _, _, _, _, _, _, _, _, h => by simp [Prover.writtenFrom] at h
  | ω :: ωs, i, ps, h, hi, fits, ⟨valid, later⟩, 0, e, he => by
    simp only [Prover.writtenFrom, List.getElem?_cons_zero, Option.some.injEq] at he
    subst he
    obtain ⟨accepted, -, -⟩ := fold_honest S H correct h
    refine ⟨⟨valid, rfl, rfl, Or.inr ⟨hi, h.out, accepted⟩⟩, rfl, rfl, ?_⟩
    obtain ⟨k, rfl⟩ : ∃ k, i = k + 1 := ⟨i - 1, by omega⟩
    show ps.running.schedule.kind S.cap = (afterFolds S.cap k).kind S.cap
    rw [h.schedule]
    rfl
  | ω :: ωs, i, ps, h, hi, fits, ⟨valid, later⟩, j + 1, e, he => by
    have next := advance_honest S H correct h hi (by simp at fits; omega) ω valid
    have ih := writtenFrom_served ωs (i + 1) _ next (by omega) (by simp at fits; omega) later j e
      (by simpa only [Prover.writtenFrom, List.getElem?_cons_succ] using he)
    rwa [show i + 1 + j = i + (j + 1) by omega] at ih

include correct in
/-- **Every step of an honest run is one that its circuit serves.** For a valid run of at most
`bound` steps, the `j`-th circuit is run on an input and output of the augmented transition at
iteration `j`, it is the base step or the schedule selects its kind, and its kind is
`stepKind cap j`. -/
theorem written_served (ωs : List X.Witness) (valid : S.scheme.ValidRun z0 ωs)
    (fits : ωs.length ≤ bound) (j : ℕ) (e : Written X) (he : (H.written S z0 ωs)[j]? = some e) :
    S.scheme.Transition e.inp e.out ∧ e.inp.iteration = j ∧
      (e.inp.iteration = 0 ∨ e.inp.running.schedule.kind S.cap = e.kind) ∧
      e.kind = stepKind S.cap j := by
  cases ωs with
  | nil => simp [Prover.written] at he
  | cons ω ωs =>
    obtain ⟨first, later⟩ := valid
    cases j with
    | zero =>
      simp only [Prover.written, List.getElem?_cons_zero, Option.some.injEq] at he
      subst he
      exact ⟨⟨first, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩, rfl, Or.inl rfl, rfl⟩
    | succ j =>
      have start := first_honest S H correct (z0 := z0) (by simp at fits; omega) ω first
      obtain ⟨ht, hi, hk, hs⟩ := writtenFrom_served S H correct ωs 1 _ start le_rfl
        (by simp at fits; omega) later j e
        (by simpa only [Prover.written, List.getElem?_cons_succ] using he)
      rw [Nat.add_comm] at hi hs
      exact ⟨ht, hi, Or.inr hk, hs⟩

include correct in
/-- The kinds of the circuits of an honest run are the schedule's. -/
theorem map_kind_written (ωs : List X.Witness) (valid : S.scheme.ValidRun z0 ωs)
    (fits : ωs.length ≤ bound) :
    (H.written S z0 ωs).map (·.kind) = (List.range ωs.length).map (stepKind S.cap) := by
  refine List.ext_getElem (by simp [length_written]) fun j h₁ h₂ => ?_
  rw [List.getElem_map, List.getElem_map, List.getElem_range]
  exact (written_served S H correct ωs valid fits j _ (List.getElem?_eq_getElem _)).2.2.2

include correct in
/-- **An honest run of `n` steps has `kindCount cap kind n` steps of each kind.** -/
theorem countP_kind_written (ωs : List X.Witness) (valid : S.scheme.ValidRun z0 ωs)
    (fits : ωs.length ≤ bound) (kind : CircuitKind) :
    (H.written S z0 ωs).countP (fun e => e.kind = kind) = kindCount S.cap kind ωs.length := by
  have h := congrArg (List.countP fun k => decide (k = kind))
    (map_kind_written S H correct ωs valid fits)
  rw [List.countP_map, List.countP_map] at h
  exact h

end ProtogaLattice.Protocols.TwoSlot
