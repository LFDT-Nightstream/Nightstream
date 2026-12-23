import ProtogaLattice.Spec.IVC.Scheme.TwoSlotV1
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlot
import ProtogaLattice.Proofs.IVC.Scheme.Knowledge

/-!
# Knowledge soundness of the two-slot IVC over the steps on the lane cube

Decision records: `paper/decisions/DR-020-refresh.md`, section 5, and
`paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5. `Proofs.IVC.Scheme.TwoSlot` proves
Lemma 17's conclusion for any two-slot scheme from three premises besides the fold's knowledge
soundness and closure. `LaneTwoSlotIVC`'s scheme has all three once each step circuit is sound for
its layout, as `Proofs.IVC.Scheme.Knowledge` shows for `LaneIVC` in one slot.

* `length_digest_elems`, `kindElem_injective`, `stateElems_eq`: the state hash's elements, for an
  iteration and depths below `q`, determine both keys, `i`, `z_0`, `z_i`, the schedule and the
  elements of each slot's digest.
* `stateHash_binds`: two different inputs of the state hash with one hash give a collision of
  DR-008's sponge on their elements, or of the accumulator digest on one slot.
* `limit_inside`, `finalCheck_eq`, `finalCheck_relaxes`: the final check is the scheme's at
  `limit K`, and it implies the running relation at `gamma K` when
  the cap is at most `64` and the honest bound at depth `64` fits `K` digits.
* `step_sound`, `circuitSound`: soundness of each step circuit for its layout gives
  Construction 2's `CircuitSound`.
* `knowledgeSound`, `knowledgeSoundAt`: Lemma 17's conclusion for claims of any number of steps,
  with one stage class or a class per remaining depth.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Params.TwoSlot (limit gamma digitRange limit_le_gamma)

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}

namespace LaneTwoSlotIVC

variable [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
  (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-! ## The state hash -/

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- An accumulator's digest is 4 field elements. -/
theorem length_digest_elems (U : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) :
    (Duplex.elemsOfBytes (q := q) (X.digest U)).length = 4 := by
  show (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems (Duplex.hash _ _ _ 4))).length = 4
  rw [Duplex.elemsOfBytes, List.length_map, List.length_range, Circuit.length_bytesOfElems,
    length_hash]

/-- The two circuit kinds have different field elements. -/
theorem kindElem_injective : Function.Injective (kindElem (q := q)) := by
  have hq : 1 < q := (Fact.out : q.Prime).one_lt
  have ne : Fin.ofNat q 0 ≠ Fin.ofNat q 1 := fun h => by
    have := congrArg Fin.val h
    rw [Fin.val_ofNat, Fin.val_ofNat, Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt hq] at this
    omega
  intro a b h
  cases a <;> cases b <;> first | rfl | exact absurd h ne | exact absurd h.symm ne

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The state hash's elements, for iterations and depths below `q`, determine both keys, `i`,
`z_0`, `z_i`, the schedule and the elements of each slot's digest. -/
theorem stateElems_eq {a b : HashInput X.types} (ha : a.iteration < q) (hb : b.iteration < q)
    (hda : ∀ slot, a.running.schedule.depths.get slot < q)
    (hdb : ∀ slot, b.running.schedule.depths.get slot < q)
    (h : X.stateElems a = X.stateElems b) :
    a.key = b.key ∧ a.iteration = b.iteration ∧ a.z0 = b.z0 ∧ a.current = b.current ∧
      a.running.schedule = b.running.schedule ∧
      ∀ slot, Duplex.elemsOfBytes (q := q) (X.digest (a.running.slots.get slot)) =
        Duplex.elemsOfBytes (X.digest (b.running.slots.get slot)) := by
  have ofNat : ∀ {m n : ℕ}, m < q → n < q → Fin.ofNat q m = Fin.ofNat q n → m = n :=
    fun hm hn e => by
      have := congrArg Fin.val e
      rwa [Fin.val_ofNat, Fin.val_ofNat, Nat.mod_eq_of_lt hm, Nat.mod_eq_of_lt hn] at this
  simp only [stateElems] at h
  obtain ⟨h1, h8⟩ := List.append_inj h (by simp [length_digest_elems])
  obtain ⟨h1, h7⟩ := List.append_inj h1 (by simp [length_digest_elems])
  obtain ⟨h1, h6⟩ := List.append_inj h1 (by simp)
  obtain ⟨h1, h5⟩ := List.append_inj h1 (by simp)
  obtain ⟨h1, h4⟩ := List.append_inj h1 (by simp)
  obtain ⟨h1, h3⟩ := List.append_inj h1 (by simp)
  obtain ⟨h1, h2⟩ := List.append_inj h1 (by simp)
  simp only [List.cons.injEq, and_true] at h8
  obtain ⟨hprev, hlight, hrefresh⟩ := h8
  have key : ∀ c d : Slots (Fin 4 → Fin q), c.light = d.light → c.refresh = d.refresh → c = d := by
    rintro ⟨_, _⟩ ⟨_, _⟩ rfl rfl
    rfl
  have schedule : ∀ c d : Schedule, c.previous = d.previous → c.depths.light = d.depths.light →
      c.depths.refresh = d.depths.refresh → c = d := by
    rintro ⟨_, _, _⟩ ⟨_, _, _⟩ rfl rfl rfl
    rfl
  refine ⟨key _ _ (List.ofFn_injective h1) (List.ofFn_injective h2),
    ofNat ha hb (List.singleton_inj.mp h3), List.ofFn_injective h4,
    List.ofFn_injective h5,
    schedule _ _ (kindElem_injective hprev) (ofNat (hda .light) (hdb .light) hlight)
      (ofNat (hda .refresh) (hdb .refresh) hrefresh), fun slot => ?_⟩
  cases slot
  · exact h6
  · exact h7

omit [Fact (NonSquare q r)] [NeZero N] in
/-- Two different inputs of the state hash with iterations and depths below `q` and one hash give
a collision of DR-008's sponge on their elements, or of the accumulator digest on two different
accumulators of one slot. -/
theorem stateHash_binds (a b : HashInput X.types) (hab : a ≠ b) (ha : a.iteration < q)
    (hb : b.iteration < q) (hda : ∀ slot, a.running.schedule.depths.get slot < q)
    (hdb : ∀ slot, b.running.schedule.depths.get slot < q)
    (h : X.stateHash a = X.stateHash b) :
    (X.stateElems a ≠ X.stateElems b ∧
      Duplex.hash X.sponge X.stateTag (X.stateElems a) X.w =
        Duplex.hash X.sponge X.stateTag (X.stateElems b) X.w) ∨
      ∃ slot, a.running.slots.get slot ≠ b.running.slots.get slot ∧
        X.digest (a.running.slots.get slot) = X.digest (b.running.slots.get slot) := by
  have hH : Duplex.hash X.sponge X.stateTag (X.stateElems a) X.w =
      Duplex.hash X.sponge X.stateTag (X.stateElems b) X.w := by
    refine List.ext_getElem (by rw [length_hash, length_hash]) fun j hj hj' => ?_
    rw [length_hash] at hj
    have hjb := congrFun h ⟨j, hj⟩
    simp only [stateHash, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj',
      List.getElem?_eq_getElem (show j < (Duplex.hash X.sponge X.stateTag (X.stateElems a)
        X.w).length by rw [length_hash]; exact hj), Option.getD_some] at hjb
    exact hjb
  by_cases he : X.stateElems a = X.stateElems b
  · right
    obtain ⟨hkey, hit, hz0, hcur, hsch, hel⟩ := X.stateElems_eq ha hb hda hdb he
    have hdig : ∀ slot, X.digest (a.running.slots.get slot) =
        X.digest (b.running.slots.get slot) := fun slot => by
      have hround : ∀ U, Duplex.bytesOfElems (Duplex.elemsOfBytes (q := q) (X.digest U)) =
          X.digest U := fun _ => bytesOfElems_elemsOfBytes_bytesOfElems _
      rw [← hround (a.running.slots.get slot), ← hround (b.running.slots.get slot), hel slot]
    by_contra none
    have same : ∀ slot, a.running.slots.get slot = b.running.slots.get slot := fun slot =>
      by_contra fun differ => none ⟨slot, differ, hdig slot⟩
    refine hab ?_
    obtain ⟨_, _, _, _, ⟨_, ⟨_, _⟩⟩⟩ := a
    obtain ⟨_, _, _, _, ⟨_, ⟨_, _⟩⟩⟩ := b
    have hl := same .light
    have hr := same .refresh
    simp only [Slots.get] at hl hr
    simp_all
  · exact Or.inl ⟨he, hH⟩

/-! ## The premises of Lemma 17 -/

/-- With a cap of at most `64` and an honest bound at depth `64` that fits `K` digits, a slot that
opens at the honest bound of a depth up to the cap opens at the extraction bound of that depth. -/
theorem limit_inside (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) :
    ∀ d ≤ X.cap, ∀ slot a W, (X.opens βf β lay).acc slot (limit X.K d) a W →
      (X.opens βf β lay).acc slot (gamma X.K d) a W :=
  fun _ hd _ _ _ h => laneDecide_mono _ _ _ _ _ (limit_le_gamma fits (hd.trans hcap)) h

/-- The final check is the two-slot scheme's at the honest bounds, whatever the fresh and
Module-SIS bounds and the layouts. -/
theorem finalCheck_eq (βf β : ℕ) (lay : ∀ kind, X.Layout kind) :
    X.finalCheck = TwoSlot.finalCheck X.config.cap (limit X.K) (X.opens βf β lay) :=
  rfl

/-- The final check implies the running relation at `gamma K`. -/
theorem finalCheck_relaxes (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) {k : ℕ}
    {U : Running X.shape.Acc} {W : Slots X.shape.AccWitness} (h : X.finalCheck k U W) :
    (X.relations βf β lay).running k U W :=
  TwoSlot.finalCheck_relaxes (X.limit_inside βf β lay hcap fits) h

/-- A step circuit that is sound for its layout gives the premise that the two-slot scheme asks of
its kind: a fresh witness of that kind reads as an input and output of the augmented transition,
and the fresh instance carries the output. -/
theorem step_sound (βf β : ℕ) (lay : ∀ kind, X.Layout kind) (kind : CircuitKind)
    (h : X.StepSound kind (lay kind)) (x : X.shape.Inst) (w : X.shape.FreshWitness)
    (hf : (X.opens βf β lay).fresh kind x w) :
    X.scheme.Transition ((X.opens βf β lay).read w).1 ((X.opens βf β lay).read w).2 ∧
      X.config.out ⟨kind, x⟩ = ((X.opens βf β lay).read w).2.x := by
  obtain ⟨k, w⟩ := w
  obtain ⟨rfl, -, -, hsat⟩ := hf
  obtain ⟨htr, hout, -, -⟩ := h _ (pubZC_zero (X.lay k) (X.cs k) x.2 w) hsat
  have hread : (lay k).read (pubZC (X.lay k) (X.cs k) x.2 w) =
      (lay k).read ((X.lay k).decodeLaneC w) :=
    (lay k).read_priv _ _ fun c hc => by simp only [pubZC, hc, Bool.false_eq_true, ↓reduceIte]
  rw [hread] at htr hout
  refine ⟨htr, funext fun j => ?_⟩
  show x.2 (Fin.natAdd X.w j) = ((lay k).read ((X.lay k).decodeLaneC w)).2.x j
  rw [← hout]
  show x.2 (Fin.natAdd X.w j) = (X.cs k).pubOf (pubZC (X.lay k) (X.cs k) x.2 w) _
  rw [pubOf_pubZC (X.lay k) (X.cs k) X.two_w_lt]

/-- Soundness of both step circuits for their layouts gives Construction 2's `CircuitSound` for
the relations at any bounds. -/
theorem circuitSound (βf β : ℕ) (lay : ∀ kind, X.Layout kind)
    (sound : ∀ kind, X.StepSound kind (lay kind)) :
    X.scheme.CircuitSound (X.relations βf β lay) :=
  TwoSlot.circuitSound X.config _ _ (X.step_sound βf β lay .light (sound .light))
    (X.step_sound βf β lay .refresh (sound .refresh))

/-! ## Lemma 17's conclusion -/

/-- Knowledge soundness of the two-slot IVC over the steps on the lane cube in Lemma 17's shape,
for claims of at most `n` steps at any `n`: from the soundness of both step circuits for their
layouts, a cap of at most `64`, an honest bound that fits `K` digits, the fold's knowledge
soundness (A1) and `Closed`, at any fresh and Module-SIS bounds, with the decider's error
`δ = 0`. -/
theorem knowledgeSound (lay : ∀ kind, X.Layout kind)
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (βf β : ℕ)
    {Admitted : NifsAdversary X.types → Prop}
    {StageAdmitted : Stage X.types (Slots X.shape.AccWitness) → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (hA : Assumption1 X.scheme (X.relations βf β lay) Admitted Efficient ε)
    (hcl : Closed X.scheme (X.relations βf β lay) Admitted StageAdmitted Efficient)
    (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (hs : StageAdmitted (A.stage X.scheme fun _ _ W => W)) (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape :=
  TwoSlot.knowledgeSound X.config (gamma X.K) (limit X.K) (X.opens βf β lay)
    (X.limit_inside βf β lay hcap fits) (X.step_sound βf β lay .light (sound .light))
    (X.step_sound βf β lay .refresh (sound .refresh)) hA hcl A n hs hn

/-- `knowledgeSound` against a family of stage classes indexed by the stages left: a stage with
`k + 1` stages left gives an admitted fold adversary, and an efficient extractor leaves a stage of
the class with `k` left. -/
theorem knowledgeSoundAt (lay : ∀ kind, X.Layout kind)
    (sound : ∀ kind, X.StepSound kind (lay kind)) (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : limit X.K Params.TwoSlot.cap ≤ digitRange X.K) (βf β : ℕ)
    {Admitted : NifsAdversary X.types → Prop}
    {StageAdmittedAt : ℕ → Stage X.types (Slots X.shape.AccWitness) → Prop}
    {Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop} {ε : ℝ}
    (hA : Assumption1 X.scheme (X.relations βf β lay) Admitted Efficient ε)
    (nifs : ∀ k st, StageAdmittedAt (k + 1) st → Admitted st.nifs)
    (next : ∀ k st (E : NifsExtractor st.nifs), StageAdmittedAt (k + 1) st →
      Efficient st.nifs E → StageAdmittedAt k (st.next X.scheme (X.relations βf β lay) E))
    (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (hs : StageAdmittedAt n (A.stage X.scheme fun _ _ W => W))
    (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
      ch.Efficient Efficient ∧
        ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
          n * ε * Fintype.card ch.last.Tape :=
  TwoSlot.knowledgeSoundAt X.config (gamma X.K) (limit X.K) (X.opens βf β lay)
    (X.limit_inside βf β lay hcap fits) (X.step_sound βf β lay .light (sound .light))
    (X.step_sound βf β lay .refresh (sound .refresh)) hA nifs next A n hs hn

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
