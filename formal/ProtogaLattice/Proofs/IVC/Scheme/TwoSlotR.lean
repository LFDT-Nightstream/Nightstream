import ProtogaLattice.Spec.IVC.Scheme.TwoSlotR
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotIdealAbstract
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotScheduled
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificateRange
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Parse

/-!
# Variant R: the encodings are injective and the transitions are the fold verifier's

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
Bookkeeping for `Spec.IVC.Scheme.TwoSlotR`: no circuit and no probability.

* `Scheme.extend_verify_eq_some`, `Scheme.extend_transition`: the fold verifier and the
  augmented transition of a scheme with a side state.
* `CompiledStep.length_encAcc`, `encAcc_injective`: an accumulator's elements have a fixed
  number and determine it.
* `Duplex.flagElem_injective`, `Duplex.digestOf_hash_eq_iff`: a flag's element, and two digests
  are equal exactly when the sponge's outputs are.
* `length_pendInput`, `pendInput_injective`, `pendHash_collision`; `length_accInput`,
  `accInput_injective`, `accHash_collision`; `length_expInput`, `expInput_injective`,
  `expHash_collision`: **for each of the three hashes, the input has the stated length, is
  injective, and two different inputs with one digest are a `Duplex.HashCollision`.**
* `length_haccElems`, `haccElems_injective`, `length_stateElems`, `stateElems_inj`,
  `stateHash_eq_iff`, `spongeCollision_of_ne`: **the state hash's input is injective in range,
  up to the lattice slots' digests**, the side state included, so two different inputs in range
  with one state hash are a `SpongeCollision`.
* `out_pub`: the scheme's `out` of a fresh instance is the output state of its public input.
* `next_light`, `next_refresh`, `verify_eq_some_iff`, `appends_iff`, `refreshes_iff`,
  `binds_of_transition`: **the transitions are what the fold verifier computes.**
* `transition_schedule`, `inRange_next`: the output of an augmented transition is in range.
-/

namespace ProtogaLattice.Protocols.IVC

variable {T : Types} {E Q : Type}

/-- The fold verifier of a scheme with a side state accepts with `U'` exactly when the scheme's
accepts with the first part of `U'` and the side state of `U'` is the update's. -/
theorem Scheme.extend_verify_eq_some (S : Scheme T) (x : Scheme.Extension T E Q) (key : T.Key)
    (n : ℕ) (U : T.Running × E) (u : T.Fresh) (π : T.Proof × Q) (U' : T.Running × E) :
    (S.extend x).verify key n U u π = some U' ↔
      S.verify key n U.1 u π.1 = some U'.1 ∧ U'.2 = x.next U.1 U.2 u π.2 := by
  simp only [Scheme.extend, Option.map_eq_some_iff]
  constructor
  · rintro ⟨V, hV, rfl⟩
    exact ⟨hV, rfl⟩
  · rintro ⟨hV, hE⟩
    exact ⟨U'.1, hV, Prod.ext rfl hE.symm⟩

/-- The augmented transition of a scheme with a side state: the application's step, the state
hash with the side state, and at the base step the default with the initial side state, or
later the scheme's fold with the side state's update. -/
theorem Scheme.extend_transition (S : Scheme T) (x : Scheme.Extension T E Q)
    (inp : Input (T.extend E Q)) (out : Output (T.extend E Q)) :
    (S.extend x).Transition inp out ↔
      S.valid inp.zi inp.witness ∧ out.zNext = S.step inp.zi inp.witness ∧
        out.x = x.hash (inp.next out) ∧
        ((inp.iteration = 0 ∧ inp.zi = inp.z0 ∧ out.runningNext = (S.default, x.init)) ∨
          (0 < inp.iteration ∧ S.out inp.fresh = x.hash inp.prior ∧
            S.verify inp.key (inp.iteration - 1) inp.running.1 inp.fresh inp.proof.1 =
              some out.runningNext.1 ∧
            out.runningNext.2 = x.next inp.running.1 inp.running.2 inp.fresh inp.proof.2)) := by
  unfold Scheme.Transition
  rw [Scheme.extend_verify_eq_some]
  rfl

end ProtogaLattice.Protocols.IVC

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec
  ProtogaLattice.Exec.Circuit

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

theorem length_encAcc (a : AccInstance Z.acc.Digest K m κ ν) : (Z.encAcc a).length = Z.accLen := by
  rw [encAcc, List.length_append, List.length_ofFn, length_encClaim, accLen]

/-- **An accumulator's instance is read from its elements.** -/
theorem encAcc_injective : Function.Injective Z.encAcc := by
  rintro ⟨root, claim⟩ ⟨root', claim'⟩ h
  obtain ⟨hr, hc⟩ := List.append_inj h (by rw [List.length_ofFn, List.length_ofFn])
  have h1 : root = root' := List.ofFn_injective hr
  have h2 : claim = claim' := Z.encClaim_injective hc
  rw [h1, h2]

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.Duplex

open ProtogaLattice.Exec.IVC

variable {q : ℕ} [NeZero q]

/-- The two flags have different elements, for a prime `q`. -/
theorem flagElem_injective [Fact q.Prime] : Function.Injective (flagElem (q := q)) := by
  have h1 : 1 < q := (Fact.out : q.Prime).one_lt
  intro b b' h
  have hv := congrArg Fin.val h
  cases b <;> cases b' <;> first
    | rfl
    | (simp only [flagElem, Fin.val_ofNat, Nat.zero_mod, Nat.mod_eq_of_lt h1, Bool.false_eq_true,
        ↓reduceIte] at hv
       omega)

/-- Two digests of 4 squeezed elements are equal exactly when the sponge's outputs are. -/
theorem digestOf_hash_eq_iff (S : Sponge q) (tag : Fin q × Fin q) (x y : List (Fin q)) :
    digestOf (hash S tag x 4) = digestOf (hash S tag y 4) ↔ hash S tag x 4 = hash S tag y 4 := by
  refine ⟨fun h => ?_, fun h => by rw [h]⟩
  refine List.ext_getElem (by rw [length_hash, length_hash]) fun i hi _ => ?_
  have hj := congrFun h ⟨i, by rwa [length_hash] at hi⟩
  simpa only [digestOf, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi,
    List.getElem?_eq_getElem (show i < (hash S tag y 4).length by
      rw [length_hash]; rwa [length_hash] at hi), Option.getD_some] using hj

end ProtogaLattice.Exec.Duplex

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)

omit [Fact q.Prime] in
theorem ofZ_injective : Function.Injective (ofZ : ZMod q → Fin q) := fun a b h => by
  rw [← toZ_ofZ a, h, toZ_ofZ]

/-! ## The pending hash -/

/-- The pending hash absorbs `1 + 4 + 2w` elements on every input. -/
theorem length_pendInput (o : Option ((Fin 4 → Fin q) × X.Pub)) :
    (R.pendInput o).length = 1 + 4 + (X.w + X.w) := by
  rcases o with _ | ⟨d, x⟩
  · simp only [pendInput, List.length_cons, List.length_replicate]
    omega
  · simp only [pendInput, List.length_cons, List.length_append, List.length_ofFn]
    omega

/-- **The pending hash's input is injective.** -/
theorem pendInput_injective : Function.Injective R.pendInput := by
  rintro (_ | ⟨d, x⟩) (_ | ⟨d', x'⟩) h
  · rfl
  · simp only [pendInput, List.cons.injEq] at h
    exact absurd (Duplex.flagElem_injective h.1) (by decide)
  · simp only [pendInput, List.cons.injEq] at h
    exact absurd (Duplex.flagElem_injective h.1) (by decide)
  · simp only [pendInput, List.cons.injEq, true_and] at h
    obtain ⟨hd, hx⟩ := List.append_inj h (by rw [List.length_ofFn, List.length_ofFn])
    have e1 : d = d' := List.ofFn_injective hd
    have e2 : x = x' := funext fun j => ofZ_injective (congrFun (List.ofFn_injective hx) j)
    rw [e1, e2]

/-- **Two different inputs with one pending digest are a collision of the pending sponge.** -/
theorem pendHash_collision {a b : Option ((Fin 4 → Fin q) × X.Pub)} (hne : a ≠ b)
    (h : R.pendHash a = R.pendHash b) :
    Duplex.HashCollision X.sponge R.pendTag 4 (R.pendInput a) (R.pendInput b) :=
  ⟨fun he => hne (R.pendInput_injective he), (Duplex.digestOf_hash_eq_iff ..).mp h⟩

/-! ## The accumulator hash -/

/-- The accumulator hash of a kind absorbs `accLen` elements. -/
theorem length_accInput (kind : CircuitKind) (a : R.Acc kind) :
    (R.accInput kind a).length = (R.steps kind).accLen := by
  rw [accInput, List.length_map, length_encAcc]

/-- **The accumulator hash's input is injective.** -/
theorem accInput_injective (kind : CircuitKind) : Function.Injective (R.accInput kind) :=
  fun _ _ h => (R.steps kind).encAcc_injective (List.map_injective_iff.mpr ofZ_injective h)

/-- **Two different accumulators of a kind with one digest are a collision of the accumulator
sponge.** -/
theorem accHash_collision {kind : CircuitKind} {a b : R.Acc kind} (hne : a ≠ b)
    (h : R.accHash kind a = R.accHash kind b) :
    Duplex.HashCollision X.sponge (R.accTag kind) 4 (R.accInput kind a) (R.accInput kind b) :=
  ⟨fun he => hne (R.accInput_injective kind he), (Duplex.digestOf_hash_eq_iff ..).mp h⟩

/-! ## The export hash -/

/-- The export hash absorbs `2 + 4 + 12` elements on every input. -/
theorem length_expInput (kind : CircuitKind) (o : Option ((Fin 4 → Fin q) × RStmt q)) :
    (R.expInput kind o).length = 2 + 4 + 12 := by
  rcases o with _ | ⟨d, S⟩ <;>
    simp only [expInput, List.length_cons, List.length_replicate, List.length_append,
      List.length_ofFn]

/-- **The export hash's input is injective.** -/
theorem expInput_injective (kind : CircuitKind) : Function.Injective (R.expInput kind) := by
  rintro (_ | ⟨d, ⟨p, o, n⟩⟩) (_ | ⟨d', ⟨p', o', n'⟩⟩) h
  · rfl
  · simp only [expInput, List.cons.injEq] at h
    exact absurd (Duplex.flagElem_injective h.1) (by decide)
  · simp only [expInput, List.cons.injEq] at h
    exact absurd (Duplex.flagElem_injective h.1) (by decide)
  · simp only [expInput, List.cons.injEq, true_and] at h
    obtain ⟨hd, h⟩ := List.append_inj h (by rw [List.length_ofFn, List.length_ofFn])
    obtain ⟨hp, h⟩ := List.append_inj h (by rw [List.length_ofFn, List.length_ofFn])
    obtain ⟨ho, hn⟩ := List.append_inj h (by rw [List.length_ofFn, List.length_ofFn])
    rw [List.ofFn_injective hd, List.ofFn_injective hp, List.ofFn_injective ho,
      List.ofFn_injective hn]

/-- **Two different inputs with one export digest are a collision of the export sponge.** -/
theorem expHash_collision {kind : CircuitKind} {a b : Option ((Fin 4 → Fin q) × RStmt q)}
    (hne : a ≠ b) (h : R.expHash kind a = R.expHash kind b) :
    Duplex.HashCollision X.sponge R.expTag 4 (R.expInput kind a) (R.expInput kind b) :=
  ⟨fun he => hne (R.expInput_injective kind he), (Duplex.digestOf_hash_eq_iff ..).mp h⟩

/-! ## The state hash -/

omit [Fact q.Prime] in
theorem length_haccElems (o : Option (Fin 4 → Fin q)) : (haccElems o).length = 5 := by
  rcases o with _ | d <;> simp [haccElems]

/-- An accumulator digest that may be absent is read from its 5 elements. -/
theorem haccElems_injective : Function.Injective (haccElems (q := q)) := by
  rintro (_ | d) (_ | d') h
  · rfl
  · simp only [haccElems, List.cons.injEq] at h
    exact absurd (Duplex.flagElem_injective h.1) (by decide)
  · simp only [haccElems, List.cons.injEq] at h
    exact absurd (Duplex.flagElem_injective h.1) (by decide)
  · simp only [haccElems, List.cons.injEq, true_and] at h
    rw [List.ofFn_injective h]

variable [Fact (NonSquare q r)] [NeZero N]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The state hash of variant R absorbs the same number of elements for every input**: the
two-slot scheme's and 26 for the side state. -/
theorem length_stateElems (h : HashInput R.types) :
    (R.stateElems h).length = 4 + 4 + 1 + X.zw + X.zw + 4 + 4 + 3 + 26 := by
  simp only [stateElems, List.length_append, LaneTwoSlotIVC.length_stateElems, List.length_ofFn,
    length_haccElems]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The state hash's input is injective in range, up to the lattice slots' digests.** Two
inputs in range for which the sponge absorbs the same elements have the same key, iteration,
states, schedule and side state, and each lattice slot's digest gives the same elements in
both. -/
theorem stateElems_inj {a b : HashInput R.types} (ha : R.InRange a) (hb : R.InRange b)
    (h : R.stateElems a = R.stateElems b) :
    a.key = b.key ∧ a.iteration = b.iteration ∧ a.z0 = b.z0 ∧ a.current = b.current ∧
      a.running.1.schedule = b.running.1.schedule ∧
      (∀ slot, Duplex.elemsOfBytes (q := q) (X.digest (a.running.1.slots.get slot)) =
        Duplex.elemsOfBytes (X.digest (b.running.1.slots.get slot))) ∧
      a.running.2 = b.running.2 := by
  simp only [stateElems] at h
  obtain ⟨h, he2⟩ := List.append_inj' h (by rw [List.length_ofFn, List.length_ofFn])
  obtain ⟨h, he1⟩ := List.append_inj' h (by rw [List.length_ofFn, List.length_ofFn])
  obtain ⟨h, hh2⟩ := List.append_inj' h (by rw [length_haccElems, length_haccElems])
  obtain ⟨h, hh1⟩ := List.append_inj' h (by rw [length_haccElems, length_haccElems])
  obtain ⟨h, hp2⟩ := List.append_inj' h (by rw [List.length_ofFn, List.length_ofFn])
  obtain ⟨h, hp1⟩ := List.append_inj' h (by rw [List.length_ofFn, List.length_ofFn])
  obtain ⟨hk, hi, hz, hc, hs, hd⟩ := LaneTwoSlotIVC.stateElems_inj (X := X) ha hb h
  refine ⟨hk, hi, hz, hc, hs, hd, ?_⟩
  obtain ⟨ka, ia, z0a, ca, ⟨Ua, ⟨⟨p1, p2⟩, ⟨h1, h2⟩, ⟨e1, e2⟩⟩⟩⟩ := a
  obtain ⟨kb, ib, z0b, cb, ⟨Ub, ⟨⟨p1', p2'⟩, ⟨h1', h2'⟩, ⟨e1', e2'⟩⟩⟩⟩ := b
  have a1 : p1 = p1' := List.ofFn_injective hp1
  have a2 : p2 = p2' := List.ofFn_injective hp2
  have a3 : h1 = h1' := haccElems_injective hh1
  have a4 : h2 = h2' := haccElems_injective hh2
  have a5 : e1 = e1' := List.ofFn_injective he1
  have a6 : e2 = e2' := List.ofFn_injective he2
  rw [a1, a2, a3, a4, a5, a6]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- Two state hashes of variant R are equal exactly when the state sponge's outputs are. -/
theorem stateHash_eq_iff (a b : HashInput R.types) :
    R.stateHash a = R.stateHash b ↔
      Duplex.hash X.sponge R.stateTag (R.stateElems a) X.w =
        Duplex.hash X.sponge R.stateTag (R.stateElems b) X.w := by
  refine ⟨fun h => ?_, fun h => funext fun j => by simp only [stateHash, h]⟩
  refine List.ext_getElem (by rw [length_hash, length_hash]) fun i hi _ => ?_
  have hj := congrFun h ⟨i, by rwa [length_hash] at hi⟩
  simpa only [stateHash, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi,
    List.getElem?_eq_getElem (show i < (Duplex.hash X.sponge R.stateTag (R.stateElems b)
      X.w).length by rw [length_hash]; rwa [length_hash] at hi), Option.getD_some] using hj

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **Two different inputs in range with one state hash of variant R are a collision of a fixed
sponge hash on different inputs**, for `q ≤ 2^64`: of the state sponge on the elements absorbed
for the two inputs, the side state's included, or for one slot of the lattice accumulator's
digest sponge. -/
theorem spongeCollision_of_ne (hq : q ≤ 2 ^ 64) {a b : HashInput R.types} (ha : R.InRange a)
    (hb : R.InRange b) (hne : a ≠ b) (hh : R.stateHash a = R.stateHash b) :
    R.SpongeCollision a b := by
  refine ⟨ha, hb, hh, ?_⟩
  by_cases he : R.stateElems a = R.stateElems b
  · right
    obtain ⟨hk, hi, hz, hc, hs, hd, hside⟩ := R.stateElems_inj ha hb he
    by_contra hno
    have hsl : ∀ slot, a.running.1.slots.get slot = b.running.1.slots.get slot := fun slot =>
      by_contra fun h => hno ⟨slot, fun hin => h (X.digestInput_injective hq hin),
        X.digestHash_eq_of_elems_eq hq (hd slot)⟩
    apply hne
    obtain ⟨ka, ia, z0a, ca, ⟨⟨sa, ⟨la, ra⟩⟩, ea⟩⟩ := a
    obtain ⟨kb, ib, z0b, cb, ⟨⟨sb, ⟨lb, rb⟩⟩, eb⟩⟩ := b
    have h1 : la = lb := hsl .light
    have h2 : ra = rb := hsl .refresh
    simp only at hk hi hz hc hs hside
    subst hk hi hz hc hs h1 h2 hside
    rfl
  · exact Or.inl ⟨he, (R.stateHash_eq_iff a b).mp hh⟩

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The two inputs of a collision in range differ. -/
theorem SpongeCollision.ne {a b : HashInput R.types} (h : R.SpongeCollision a b) : a ≠ b := by
  rintro rfl
  rcases h.2.2.2 with h | ⟨_, h⟩ <;> exact h.1 rfl

/-! ## The transitions -/

/-- **The scheme's `out` of a fresh instance is the output state of its public input.** -/
theorem out_pub (u : Fresh X.shape.Inst) : R.scheme.out u = outOf (pub u) :=
  funext fun _ => (ofZ_toZ _).symm

theorem scheme_hash : R.scheme.hash = R.stateHash := by
  simp only [scheme, Scheme.extend, extension]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The update of the side state at a light fold. -/
theorem next_light {U : Running X.shape.Acc} (h : U.schedule.kind X.cap = .light) (e : RState q)
    (u : Fresh X.shape.Inst) (S : RStmt q) :
    R.next U e u S = ⟨e.pend.replace U.schedule.previous
      (R.pendHash (some (e.pend.get U.schedule.previous, pub u))), e.hacc, e.exp⟩ := by
  simp only [next, h]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- The update of the side state at a refresh fold. -/
theorem next_refresh {U : Running X.shape.Acc} (h : U.schedule.kind X.cap = .refresh)
    (e : RState q) (u : Fresh X.shape.Inst) (S : RStmt q) :
    R.next U e u S = ⟨e.pend.replace U.schedule.previous (R.pendHash none),
      e.hacc.replace U.schedule.previous (some S.new),
      e.exp.replace U.schedule.previous (R.expHash U.schedule.previous
        (some (e.exp.get U.schedule.previous, S)))⟩ := by
  simp only [next, h]

/-- **The fold verifier of variant R** accepts with `U'` exactly when the two-slot fold
verifier accepts with the lattice part of `U'` and the side state of `U'` is `next`'s. -/
theorem verify_eq_some_iff (key : X.shape.Key) (n : ℕ) (U : Running X.shape.Acc × RState q)
    (u : Fresh X.shape.Inst) (π : (X.shape.LightProof ⊕ X.shape.RefreshProof) × RStmt q)
    (U' : Running X.shape.Acc × RState q) :
    R.scheme.verify key n U u π = some U' ↔
      TwoSlot.verify X.cap X.folds key U.1 u π.1 = some U'.1 ∧
        U'.2 = R.next U.1 U.2 u π.2 :=
  Scheme.extend_verify_eq_some X.schemeWithRest R.extension key n U u π U'

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **A light fold appends**: at a light fold, the side state is `next`'s exactly when the step
appends. -/
theorem appends_iff {U U' : Running X.shape.Acc × RState q}
    (hk : U.1.schedule.kind X.cap = .light) (u : Fresh X.shape.Inst) (S : RStmt q) :
    R.Appends U U' u ↔ U'.2 = R.next U.1 U.2 u S := by
  rw [R.next_light hk]
  obtain ⟨U1, ⟨p, h, e⟩⟩ := U'
  simp only [Appends, RState.mk.injEq]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **A refresh fold refreshes**: at a refresh fold, the step refreshes with the statement `S`
exactly when `S` passes `RefreshChecks` and the side state is `next`'s. -/
theorem refreshes_iff {U U' : Running X.shape.Acc × RState q}
    (hk : U.1.schedule.kind X.cap = .refresh) (u : Fresh X.shape.Inst) (S : RStmt q) :
    R.Refreshes U U' u S ↔ R.RefreshChecks U u S ∧ U'.2 = R.next U.1 U.2 u S := by
  rw [R.next_refresh hk]
  obtain ⟨U1, ⟨p, h, e⟩⟩ := U'
  simp only [Refreshes, RState.mk.injEq]

/-- The augmented transition of variant R leaves the base schedule at step `0` and advances it
afterwards. -/
theorem transition_schedule {inp : Input R.types} {out : Output R.types}
    (h : R.scheme.Transition inp out) :
    out.runningNext.1.schedule =
      if inp.iteration = 0 then base else inp.running.1.schedule.advance X.cap := by
  obtain ⟨-, -, -, ⟨first, -, default⟩ | ⟨later, -, accepted, -⟩⟩ :=
    (Scheme.extend_transition X.schemeWithRest R.extension inp out).mp h
  · rw [ite_eq_left first, default]
    rfl
  · rw [ite_eq_right (by omega)]
    exact verify_schedule accepted

/-- Past the base step the side state of the output of an augmented transition is `next`'s. -/
theorem transition_next {inp : Input R.types} {out : Output R.types}
    (h : R.scheme.Transition inp out) (hi : 0 < inp.iteration) :
    out.runningNext.2 = R.next inp.running.1 inp.running.2 inp.fresh inp.proof.2 := by
  obtain ⟨-, -, -, ⟨first, -⟩ | ⟨-, -, -, hnext⟩⟩ :=
    (Scheme.extend_transition X.schemeWithRest R.extension inp out).mp h
  · omega
  · exact hnext

/-- **A circuit binds what the augmented transition gives it.** An input and output of the
augmented transition whose witness is valid for the circuit's kind, whose fold, past the base
step, the schedule selects with that kind, and whose statement a refresh circuit has checked,
are bound by that circuit. -/
theorem binds_of_transition {kind : CircuitKind} {inp : Input R.types} {out : Output R.types}
    (htr : R.scheme.Transition inp out) (hvalid : X.kindValid kind inp.zi inp.witness)
    (hkind : 0 < inp.iteration → inp.running.1.schedule.kind X.cap = kind)
    (hchk : kind = .refresh → 0 < inp.iteration →
      R.RefreshChecks inp.running inp.fresh inp.proof.2) :
    R.Binds kind inp out := by
  refine ⟨htr, hvalid, fun hi => ?_⟩
  have hnext := R.transition_next htr hi
  cases kind with
  | light => exact (R.appends_iff (hkind hi) inp.fresh inp.proof.2).mpr hnext
  | refresh => exact (R.refreshes_iff (hkind hi) inp.fresh inp.proof.2).mpr ⟨hchk rfl hi, hnext⟩

/-- **The output of an augmented transition of variant R is in range** when the cap is below
`q`, the input's iteration `i` has `i + 1 < q`, and both depths of the input's running instance
are below `q`. -/
theorem inRange_next (hcap : X.cap < q) {inp : Input R.types} {out : Output R.types}
    (htr : R.scheme.Transition inp out) (hit : inp.iteration + 1 < q)
    (hd : ∀ slot, inp.running.1.schedule.depths.get slot < q) : R.InRange (inp.next out) := by
  refine ⟨hit, fun slot => ?_⟩
  have hs := R.transition_schedule htr
  show out.runningNext.1.schedule.depths.get slot < q
  rw [hs]
  split_ifs
  · cases slot <;> exact Nat.pos_of_ne_zero (NeZero.ne q)
  · exact Schedule.advance_depths_lt hcap hd slot

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
