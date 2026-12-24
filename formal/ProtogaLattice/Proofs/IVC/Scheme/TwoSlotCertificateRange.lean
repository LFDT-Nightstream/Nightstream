import ProtogaLattice.Spec.IVC.Scheme.TwoSlotCertificateRange
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificate
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlot
import ProtogaLattice.Proofs.Transcript.Encoding.SpongeOutput
import ProtogaLattice.Implementation.Circuits.Rows.TranscriptParts

/-!
# Long runs under variant L: collisions in range and an extractor of the trace alone

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Security argument", the
statement for variant L. `certified_knowledgeSound` (`Proofs.IVC.Scheme.TwoSlotCertificate`)
counts as a collision any two different inputs with one state hash, and its extractor takes the
permutation. Here a collision is between inputs in range and is a collision of one fixed sponge
hash on different inputs, and the extractor takes the trace.

* `traceAnswer_of_mem`, `CompiledStep.extractChain_congr`: the answers of a trace of `σ` are
  `σ`'s on the trace's forward queries, and the extractor of a chain depends on the permutation
  through the challenges of the chain's certificates
  (`CompiledStep.challengesOn_congr`, `Proofs.Accumulation.Hash.CertificateLog.Trace`).
* `certExtraction_eq_certExtractionOf`: **the extractor reads the permutation through the trace
  alone.** On a trace of `σ` that holds the calls of the accepting check of the claim's log,
  `certExtraction σ` is `certExtractionOf`.
* `flatMap_ofFn_injective`, `rElems_injective`, `eElems_injective`, `laneAccElems_injective`,
  `digestInput_injective`: **the digest's input is injective.** For `q ≤ 2^64` different
  accumulators give the digest's sponge different elements. An accumulator's entries are
  residues below `q` by their type, so no condition on the accumulator is needed.
* `digest_eq_hash`, `digestHash_eq_of_elems_eq`, `stateHash_eq_iff`: a digest is the bytes of the
  digest sponge's 4 elements, which for `q ≤ 2^64` the state hash absorbs unchanged, and two
  state hashes are equal exactly when the state sponge's outputs are.
* `kindElem_injective`, `length_digestElems`, `length_stateElems`, `stateElems_inj`,
  `spongeCollision_of_ne`: **the state hash's input is injective in range, up to the slots'
  digests.** Inputs in range with the same absorbed elements have the same key, iteration,
  states and schedule, and each slot's digest gives the same elements. So for `q ≤ 2^64` two
  different inputs in range with one state hash are a `SpongeCollision`: a collision of the
  state sponge or of the digest sponge on different inputs.
* `Schedule.advance_depths_lt`, `inRange_next`: the output of an augmented transition whose
  input is in range, with `i + 1 < q` and a cap below `q`, is in range.
* `certExtraction_inRange`: **the extraction of an accepted claim is valid in range.**
* `InRangeValid.valid`: validity in range implies `Extraction.Valid`.
* `certified_knowledgeSound_inRange`, `certified_knowledgeSound_trace`: the summed form with
  collisions in range, for `certExtraction` and for `certExtractionOf` on the trace of the
  adversary followed by the final check. Its error `certError` adds the step's error over the
  certificates, and no claim states it.
* `certified_knowledgeSound_inRange_firstFail`, `certified_knowledgeSound_trace_firstFail`,
  `certified_history_trace_firstFail`: **the long-run theorems for variant L**, with
  `certFirstError`: each kind's step error once and not once a certificate. The claims state the
  last two.
-/

namespace ProtogaLattice.RoK

open Equiv PermQuery

variable {S : Type*} [DecidableEq S] [Zero S]

/-- On a trace of `σ`, the trace's answer at a forward query it holds is `σ`'s. -/
theorem traceAnswer_of_mem {σ : Perm S} {tr : List (PermQuery S × S)}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) {x y : S} (h : (Sum.inl x, y) ∈ tr) :
    traceAnswer tr x = σ x := by
  unfold traceAnswer
  cases hf : tr.find? (fun e => e.1 = Sum.inl x) with
  | none =>
    have := List.find?_eq_none.mp hf _ h
    simp at this
  | some e =>
    have he := List.mem_of_find?_eq_some hf
    have h1 : e.1 = Sum.inl x := by simpa using List.find?_some hf
    rw [Option.map_some, Option.getD_some, htr e he, h1]
    rfl

end ProtogaLattice.RoK

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

variable [DecidableEq F] [DecidableEq K]

/-- The extractor of a chain is the same on two functions that give every certificate of the
chain the same challenges. -/
theorem extractChain_congr (C₀ : Code.LinearCode F k (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    {O O' : Block F r c → Block F r c} (tr : List (PermQuery (Block F r c) × Block F r c)) :
    ∀ (start : AccInstance Z.acc.Digest K m κ ν) (certs : List Z.Certificate)
      (u : (Fin ν → Bool) → K),
      (∀ o ∈ Z.chain start certs,
        Z.challengesOn O' o.1 o.2.1 o.2.2 = Z.challengesOn O o.1 o.2.1 o.2.2) →
      Z.extractChain C₀ ec O' tr start certs u = Z.extractChain C₀ ec O tr start certs u
  | _, [], _, _ => rfl
  | start, C :: Cs, u, h => by
    have ih := extractChain_congr C₀ ec tr C.new Cs u
      fun o ho => h o (List.mem_cons_of_mem _ ho)
    have hc : Z.challengesOn O' (C.statement start) C.new C.proof =
        Z.challengesOn O (C.statement start) C.new C.proof :=
      h (C.statement start, C.new, C.proof) (List.mem_cons_self ..)
    simp only [extractChain, outcome, ih, hc]

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ}

/-- A function to lists of one length that is injective stays injective when the lists of the
entries of a vector are joined in order. -/
theorem flatMap_ofFn_injective {α β : Type*} {f : α → List β} {w : ℕ}
    (inj : Function.Injective f) (len : ∀ a, (f a).length = w) :
    ∀ n, Function.Injective fun v : Fin n → α => (List.ofFn v).flatMap f
  | 0, _, _, _ => funext fun i => i.elim0
  | n + 1, u, v, h => by
    simp only [List.ofFn_succ, List.flatMap_cons] at h
    obtain ⟨h0, ht⟩ := List.append_inj h ((len _).trans (len _).symm)
    have tail := flatMap_ofFn_injective inj len n ht
    funext i
    exact Fin.cases (inj h0) (fun j => congrFun tail j) i

theorem length_flatMap_ofFn {α β : Type*} {f : α → List β} {w : ℕ}
    (len : ∀ a, (f a).length = w) :
    ∀ (n : ℕ) (v : Fin n → α), ((List.ofFn v).flatMap f).length = n * w
  | 0, _ => by simp
  | n + 1, v => by
    rw [List.ofFn_succ, List.flatMap_cons, List.length_append, len,
      length_flatMap_ofFn len n, Nat.succ_mul, Nat.add_comm]

/-- A ring element is its coefficients. -/
theorem rElems_injective {N : ℕ} : Function.Injective (rElems (q := q) (N := N)) :=
  fun x y h => by
    rw [← RqC.ofFn_coeff x, ← RqC.ofFn_coeff y, List.ofFn_injective h]

/-- An element of `E` is its two coordinates. -/
theorem eElems_injective {r : ℕ} : Function.Injective (eElems (q := q) (r := r)) := by
  rintro ⟨a, b⟩ ⟨c, d⟩ h
  simp only [eElems, List.cons.injEq, and_true] at h
  rw [h.1, h.2]

variable (r : ℕ) {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

/-- **An accumulator is its elements**: `laneAccElems` is injective, for every `q` and every
size. Each part has a length that the sizes fix, so the list splits one way. -/
theorem laneAccElems_injective :
    Function.Injective (laneAccElems (q := q) (N := N) (κ := κ) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (s := s)
      (ℓ₂ := ℓ₂) (t := t) r) := by
  have ring : ∀ x : RqC q N, (rElems x).length = N := fun _ => List.length_ofFn
  have ext : ∀ x : Fq2 q r, (eElems x).length = 2 := fun _ => rfl
  have row : ∀ x : Fin N → Fq2 q r, ((List.ofFn x).flatMap eElems).length = N * 2 :=
    length_flatMap_ofFn ext N
  have vec : ∀ (k : ℕ) (v : Fin k → RqC q N), (vecElems v).length = k * N := fun k v =>
    length_flatMap_ofFn ring k v
  rintro ⟨cm, rr, lam, μ0, K, Y, β, e, u⟩ ⟨cm', rr', lam', μ0', K', Y', β', e', u'⟩ h
  simp only [laneAccElems] at h
  obtain ⟨h, hu⟩ := List.append_inj' h ((ring _).trans (ring _).symm)
  obtain ⟨h, he⟩ := List.append_inj' h ((ring _).trans (ring _).symm)
  obtain ⟨h, hβ⟩ := List.append_inj' h ((vec _ _).trans (vec _ _).symm)
  obtain ⟨h, hY⟩ := List.append_inj' h ((vec _ _).trans (vec _ _).symm)
  obtain ⟨h, hK⟩ := List.append_inj' h
    ((length_flatMap_ofFn row s _).trans (length_flatMap_ofFn row s _).symm)
  obtain ⟨h, hμ⟩ := List.append_inj' h rfl
  obtain ⟨h, hlam⟩ := List.append_inj' h
    ((length_flatMap_ofFn ext _ _).trans (length_flatMap_ofFn ext _ _).symm)
  obtain ⟨hcm, hr⟩ := List.append_inj' h
    ((length_flatMap_ofFn ext _ _).trans (length_flatMap_ofFn ext _ _).symm)
  rw [flatMap_ofFn_injective rElems_injective ring _ hcm,
    flatMap_ofFn_injective eElems_injective ext _ hr,
    flatMap_ofFn_injective eElems_injective ext _ hlam, eElems_injective hμ,
    flatMap_ofFn_injective (flatMap_ofFn_injective eElems_injective ext N) row _ hK,
    flatMap_ofFn_injective rElems_injective ring _ hY,
    flatMap_ofFn_injective rElems_injective ring _ hβ, rElems_injective he, rElems_injective hu]

end ProtogaLattice.Exec.Circuit

namespace ProtogaLattice.Protocols.TwoSlot

/-- With the cap below `q`, advancing a schedule keeps both depths below `q`. -/
theorem Schedule.advance_depths_lt {s : Schedule} {cap q : ℕ} (hcap : cap < q)
    (h : ∀ slot, s.depths.get slot < q) (slot : CircuitKind) :
    (s.advance cap).depths.get slot < q := by
  by_cases selected : slot = s.previous
  · subst selected
    by_cases small : s.activeDepth < cap
    · rw [Schedule.advance_light ((Schedule.kind_light_iff ..).mpr small)]
      omega
    · rw [Schedule.advance_refresh ((Schedule.kind_refresh_iff ..).mpr (by omega))]
      omega
  · rw [s.unchanged cap slot selected]
    exact h slot

end ProtogaLattice.Protocols.TwoSlot

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}

/-! ## The state hash's input in range -/

/-- The two kinds have different field elements. -/
theorem kindElem_injective : Function.Injective (kindElem (q := q)) := by
  have h1 : 1 < q := (Fact.out : q.Prime).one_lt
  intro k k' h
  have hv := congrArg Fin.val h
  cases k <;> cases k' <;> first
    | rfl
    | (simp only [kindElem, Fin.val_ofNat, Nat.zero_mod, Nat.mod_eq_of_lt h1] at hv
       omega)

omit [Fact q.Prime] in
theorem ofNat_inj_of_lt {a b : ℕ} (ha : a < q) (hb : b < q)
    (h : Fin.ofNat q a = Fin.ofNat q b) : a = b := by
  have hv := congrArg Fin.val h
  rwa [Fin.val_ofNat, Fin.val_ofNat, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at hv

omit [Fact q.Prime] in
/-- **The digest is the digest sponge's hash of `digestInput`**: its bytes are the 8-byte words
of the 4 elements that the sponge squeezes at `digestTag` after absorbing `digestInput`. -/
theorem digest_eq_hash (a : X.shape.Acc) :
    X.digest a = Duplex.bytesOfElems (Duplex.hash X.sponge X.digestTag (X.digestInput a) 4) :=
  rfl

omit [Fact q.Prime] in
/-- **The digest's input is injective**: for `q ≤ 2^64`, different accumulators give the digest
sponge different elements. The elements are the accumulator's entries in `laneAccBytes`'s order,
each a residue below `q` in one 8-byte word. -/
theorem digestInput_injective (hq : q ≤ 2 ^ 64) : Function.Injective X.digestInput :=
  fun a b h => by
    simp only [digestInput, Circuit.laneAccBytes_eq, Circuit.elemsOfBytes_bytesOfElems hq] at h
    exact Circuit.laneAccElems_injective r h

omit [Fact q.Prime] in
/-- For `q ≤ 2^64`, two digests that give the state hash the same elements are the bytes of one
output of the digest sponge. -/
theorem digestHash_eq_of_elems_eq (hq : q ≤ 2 ^ 64) {a b : X.shape.Acc}
    (h : Duplex.elemsOfBytes (q := q) (X.digest a) = Duplex.elemsOfBytes (X.digest b)) :
    Duplex.hash X.sponge X.digestTag (X.digestInput a) 4 =
      Duplex.hash X.sponge X.digestTag (X.digestInput b) 4 := by
  rwa [digest_eq_hash, digest_eq_hash, Circuit.elemsOfBytes_bytesOfElems hq,
    Circuit.elemsOfBytes_bytesOfElems hq] at h

omit [Fact q.Prime] in
/-- Two state hashes are equal exactly when the state sponge's outputs are. -/
theorem stateHash_eq_iff (a b : HashInput X.types) :
    X.stateHash a = X.stateHash b ↔
      Duplex.hash X.sponge X.stateTag (X.stateElems a) X.w =
        Duplex.hash X.sponge X.stateTag (X.stateElems b) X.w := by
  refine ⟨fun h => ?_, fun h => funext fun j => by simp only [stateHash, h]⟩
  refine List.ext_getElem (by rw [length_hash, length_hash]) fun i hi _ => ?_
  have hj := congrFun h ⟨i, by rwa [length_hash] at hi⟩
  simpa only [stateHash, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi,
    List.getElem?_eq_getElem (show i < (Duplex.hash X.sponge X.stateTag (X.stateElems b)
      X.w).length by rw [length_hash]; rwa [length_hash] at hi), Option.getD_some] using hj

omit [Fact q.Prime] in
/-- A slot's digest gives the state hash 4 elements. -/
theorem length_digestElems (a : X.shape.Acc) :
    (Duplex.elemsOfBytes (q := q) (X.digest a)).length = 4 := by
  show (Duplex.elemsOfBytes (q := q) (Duplex.bytesOfElems (Duplex.hash X.sponge _
    (Duplex.elemsOfBytes (laneAccBytes a)) 4))).length = 4
  rw [Duplex.elemsOfBytes, List.length_map, List.length_range, Circuit.length_bytesOfElems,
    length_hash]

omit [Fact q.Prime] in
/-- The state hash absorbs the same number of elements for every input. -/
theorem length_stateElems (h : HashInput X.types) :
    (X.stateElems h).length = 4 + 4 + 1 + X.zw + X.zw + 4 + 4 + 3 := by
  simp only [stateElems, List.length_append, List.length_ofFn, length_digestElems,
    List.length_cons, List.length_nil]

variable [Fact (NonSquare q r)] [NeZero N]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The state hash's input is injective in range, up to the slots' digests.** Two inputs in
range for which the sponge absorbs the same elements have the same key, iteration, states and
schedule, and each slot's digest gives the same elements in both. -/
theorem stateElems_inj {a b : HashInput X.types} (ha : X.InRange a) (hb : X.InRange b)
    (h : X.stateElems a = X.stateElems b) :
    a.key = b.key ∧ a.iteration = b.iteration ∧ a.z0 = b.z0 ∧ a.current = b.current ∧
      a.running.schedule = b.running.schedule ∧
      ∀ slot, Duplex.elemsOfBytes (q := q) (X.digest (a.running.slots.get slot)) =
        Duplex.elemsOfBytes (X.digest (b.running.slots.get slot)) := by
  obtain ⟨⟨kl, kr⟩, i, z0, zc, ⟨⟨prev, ⟨dl, dr⟩⟩, ⟨al, ar⟩⟩⟩ := a
  obtain ⟨⟨kl', kr'⟩, i', z0', zc', ⟨⟨prev', ⟨dl', dr'⟩⟩, ⟨al', ar'⟩⟩⟩ := b
  have hi : i < q := ha.1
  have hi' : i' < q := hb.1
  have hdl : dl < q := ha.2 .light
  have hdr : dr < q := ha.2 .refresh
  have hdl' : dl' < q := hb.2 .light
  have hdr' : dr' < q := hb.2 .refresh
  simp only [stateElems] at h
  obtain ⟨h, h3⟩ := List.append_inj' h rfl
  obtain ⟨h, hD2⟩ := List.append_inj' h (by rw [length_digestElems, length_digestElems])
  obtain ⟨h, hD1⟩ := List.append_inj' h (by rw [length_digestElems, length_digestElems])
  obtain ⟨h, hcur⟩ := List.append_inj' h (by rw [List.length_ofFn, List.length_ofFn])
  obtain ⟨h, hz0⟩ := List.append_inj' h (by rw [List.length_ofFn, List.length_ofFn])
  obtain ⟨h, hit⟩ := List.append_inj' h rfl
  obtain ⟨hkl, hkr⟩ := List.append_inj' h (by rw [List.length_ofFn, List.length_ofFn])
  simp only [List.cons.injEq, and_true] at h3 hit
  obtain ⟨hprev, hl, hr⟩ := h3
  have e1 := List.ofFn_injective hkl
  have e2 := List.ofFn_injective hkr
  have e3 := ofNat_inj_of_lt hi hi' hit
  have e4 := List.ofFn_injective hz0
  have e5 := List.ofFn_injective hcur
  have e6 := kindElem_injective (q := q) hprev
  have e7 := ofNat_inj_of_lt hdl hdl' hl
  have e8 := ofNat_inj_of_lt hdr hdr' hr
  subst e1 e2 e3 e4 e5 e6 e7 e8
  refine ⟨rfl, rfl, rfl, rfl, rfl, fun slot => ?_⟩
  cases slot
  exacts [hD1, hD2]

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **Two different inputs in range with one state hash are a collision of a fixed sponge hash
on different inputs**, for `q ≤ 2^64`. Either the state sponge gives one output on the different
elements absorbed for the two inputs, or for one slot the digest sponge gives one output on the
different elements absorbed for the slot's two accumulators. -/
theorem spongeCollision_of_ne (hq : q ≤ 2 ^ 64) {a b : HashInput X.types} (ha : X.InRange a)
    (hb : X.InRange b) (hne : a ≠ b) (hh : X.stateHash a = X.stateHash b) :
    X.SpongeCollision a b := by
  refine ⟨ha, hb, hh, ?_⟩
  by_cases he : X.stateElems a = X.stateElems b
  · right
    obtain ⟨hk, hi, hz, hc, hs, hd⟩ := stateElems_inj ha hb he
    by_contra hno
    have hsl : ∀ slot, a.running.slots.get slot = b.running.slots.get slot := fun slot =>
      by_contra fun h => hno ⟨slot, fun hin => h (X.digestInput_injective hq hin),
        X.digestHash_eq_of_elems_eq hq (hd slot)⟩
    apply hne
    obtain ⟨ka, ia, z0a, ca, ⟨sa, ⟨la, ra⟩⟩⟩ := a
    obtain ⟨kb, ib, z0b, cb, ⟨sb, ⟨lb, rb⟩⟩⟩ := b
    have h1 : la = lb := hsl .light
    have h2 : ra = rb := hsl .refresh
    simp only at hk hi hz hc hs
    subst hk hi hz hc hs h1 h2
    rfl
  · exact Or.inl ⟨he, (stateHash_eq_iff a b).mp hh⟩

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- The two inputs of a collision in range differ. -/
theorem SpongeCollision.ne {a b : HashInput X.types} (h : X.SpongeCollision a b) : a ≠ b := by
  rintro rfl
  rcases h.2.2.2 with h | ⟨_, h⟩ <;> exact h.1 rfl

omit [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] in
/-- **The digests of a digest collision are equal outright**: the two accumulators differ and
have one digest. -/
theorem digest_eq_of_hashCollision {a b : X.shape.Acc}
    (h : Duplex.HashCollision X.sponge X.digestTag 4 (X.digestInput a) (X.digestInput b)) :
    a ≠ b ∧ X.digest a = X.digest b :=
  ⟨fun hab => h.1 (congrArg _ hab), by rw [digest_eq_hash, digest_eq_hash, h.2]⟩

/-- **The output of an augmented transition is in range** when the cap is below `q`, the
input's iteration `i` has `i + 1 < q`, and both depths of the input's running instance are
below `q`. -/
theorem inRange_next (hcap : X.cap < q) {inp : Input X.types} {out : Output X.types}
    (htr : X.scheme.Transition inp out) (hit : inp.iteration + 1 < q)
    (hd : ∀ slot, inp.running.schedule.depths.get slot < q) : X.InRange (inp.next out) := by
  refine ⟨hit, fun slot => ?_⟩
  have hs := transition_schedule X.config htr
  show out.runningNext.schedule.depths.get slot < q
  rw [hs]
  split_ifs
  · cases slot <;> exact Nat.pos_of_ne_zero (NeZero.ne q)
  · exact Schedule.advance_depths_lt hcap hd slot

/-- Validity in range implies validity: a collision in range is two different inputs with one
state hash. -/
theorem InRangeValid.valid (R : Relations X.types) {P : Type} {c : Claim X.types P}
    {e : Extraction X.types} (h : X.InRangeValid c e) : e.Valid X.scheme R c :=
  Extraction.ValidWith.valid X.scheme R
    (fun _ _ hc => ⟨hc.ne, by rw [scheme_hash]; exact hc.2.2.1⟩) h

/-! ## The extraction of an accepted claim -/

/-- Validity in range has two cases: the witnesses of a valid run, or a `SpongeCollision`. -/
theorem inRangeValid_iff {P : Type} (c : Claim X.types P) (e : Extraction X.types) :
    X.InRangeValid c e ↔ X.IsHistory c e ∨ X.IsCollision e := by
  cases e with
  | history ws => simp [InRangeValid, Extraction.ValidWith, IsHistory, IsCollision]
  | collision a b => simp [InRangeValid, Extraction.ValidWith, IsHistory, IsCollision]
  | broken b => simp [InRangeValid, Extraction.ValidWith, IsHistory, IsCollision]

open Classical in
/-- Among any finite family of accepted claims with extractions, those whose extraction is not a
valid history are at most those whose extraction is not valid in range plus those whose
extraction is a `SpongeCollision`. -/
theorem card_not_history_le {ι P : Type} [Fintype ι] (acc : ι → Prop)
    (c : ι → Claim X.types P) (e : ι → Extraction X.types) :
    #{i | acc i ∧ ¬ X.IsHistory (c i) (e i)} ≤
      #{i | acc i ∧ ¬ X.InRangeValid (c i) (e i)} + #{i | acc i ∧ X.IsCollision (e i)} := by
  refine le_trans (card_le_card fun i hi => ?_) (card_union_le _ _)
  simp only [mem_filter, mem_univ, true_and, mem_union] at hi ⊢
  by_cases hc : X.IsCollision (e i)
  · exact Or.inr ⟨hi.1, hc⟩
  · exact Or.inl ⟨hi.1, fun hv => ((inRangeValid_iff _ _).mp hv).elim hi.2 hc⟩

variable {K : Type} [Field K] [Algebra (ZMod q) K] [DecidableEq K] {rt cp ν lam l₂ sp tq ρ : ℕ}
  {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)}

/-- **The extraction of an accepted claim is valid in range**, on a permutation and a trace
where the extractor of each chain of the claim's log returns satisfying witnesses for every
certificate. With sound step circuits whose layouts read depths below `q`, on the systems the
certificates are for, a cap below `q` and `q ≤ 2^64`, the extraction of a claim that the final
verifier of variant L accepts is the witnesses of a valid run from `z_0` to `z_n`, or a
`SpongeCollision`: two inputs whose iterations and depths are below `q`, with one state hash,
and two different lists of elements on which one fixed sponge hash gives one output: the state
sponge on the elements of the two inputs, or the digest sponge on the elements of the two
accumulators of one slot.

The range of the claim's side comes from the verifier: the step count below `q`
(`CertAccepts`), and both depths within the cap from the final check and the last fold. The
range of a reading's side comes from the circuit: `i + 1 < q` (`StepSound`), the depths it
reads (`StepRanged`), and the cap on the selected depth in the fold it checks. -/
theorem certExtraction_inRange {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) {bound : ℕ} {c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)}
    (hacc : X.CertAccepts Zs O bound c)
    (hsat : ∀ p, c.proof = some p → ∀ kind, List.Forall₂
      (fun (C : (Zs kind).Certificate) ws => (Zs kind).step.system.FamilySat C.xs ws)
      (p.decider.2.chains kind).certs ((p.decider.2.chains kind).extract C₀ ec O tr)) :
    X.InRangeValid c (X.certExtraction lay C₀ ec O tr c) := by
  obtain ⟨accepted, -, binds, short⟩ := hacc
  unfold certExtraction
  cases proof : c.proof with
  | none =>
    simp only [IVC.Scheme.Accepts, proof] at accepted
    exact ⟨accepted.1.symm, True.intro, accepted.2.symm⟩
  | some p =>
    have B := binds p proof
    simp only [IVC.Scheme.Accepts, proof] at accepted
    obtain ⟨positive, out, U', hver, hfin⟩ := accepted
    have hver' : TwoSlot.verify X.cap X.folds X.ppElems p.running p.fresh p.proof = some U' :=
      hver
    have top : ∀ slot, p.running.schedule.depths.get slot < q := fun slot =>
      lt_of_le_of_lt ((verify_within hver').mp hfin.1 slot) hcap
    have entry : ∀ j, 1 ≤ j → j ≤ c.steps → ∃ e, p.decider.2.steps[j - 1]? = some e :=
      fun j _ _ => ⟨_, List.getElem?_eq_getElem (by rw [B.count]; omega)⟩
    have read := fun j e (he : p.decider.2.steps[j - 1]? = some e) =>
      CertLog.reading_sound_lt (C₀ := C₀) (ec := ec) (O := O) (tr := tr) sound hsys he
        (B.covered e (List.mem_of_getElem? he)) (hsat p proof e.kind)
    have deep : ∀ j slot,
        (p.decider.2.reading lay C₀ ec O tr j).1.running.schedule.depths.get slot < q :=
      fun j slot => ranged _ _ slot
    refine Scheme.walk_validWith X.scheme c X.SpongeCollision
      (fun U => ∀ slot, U.schedule.depths.get slot < q) (n := c.steps)
      (fun j one le => ?_) (fun j one lt => ?_) (fun j _ _ => deep j)
      (fun j zi U one le hU hne hh => ?_) c.steps c.zn p.running [] le_rfl top
      (fun _ => ?_) (fun zero => absurd zero (by omega)) (by simp) trivial rfl
    · obtain ⟨e, he⟩ := entry j one le
      exact (read j e he).1
    · obtain ⟨e, he⟩ := entry j one lt.le
      obtain ⟨e', he'⟩ := entry (j + 1) (by omega) lt
      have next : p.decider.2.steps[j - 1 + 1]? = some e' := by
        rwa [show j - 1 + 1 = j + 1 - 1 by omega]
      exact (read j e he).2.1.trans
        ((B.link (j - 1) e e' he next).trans (read (j + 1) e' he').2.2.1.symm)
    · obtain ⟨e, he⟩ := entry j one le
      have r := read j e he
      refine spongeCollision_of_ne hq ⟨lt_of_le_of_lt le short, hU⟩
        (inRange_next hcap r.1 r.2.2.2 (deep j)) hne ?_
      rw [← scheme_hash]
      exact hh
    · obtain ⟨e, he⟩ := entry c.steps positive le_rfl
      exact (read c.steps e he).2.1.trans ((B.last e he).trans out)

/-! ## The extractor reads the permutation through the trace alone -/

/-- **The extractor of variant L reads the permutation through the trace alone.** Let `tr` be a
trace of `σ` that holds the calls of the check of the claim's log on `σ`, and let that check
accept. Then `certExtraction` on `σ` and `tr` is `certExtractionOf` on `tr`. -/
theorem certExtraction_eq_certExtractionOf {lay : ∀ kind, X.Layout kind}
    {σ : Perm (Block (ZMod q) rt cp)} {bound : ℕ}
    {c : Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs)}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hin : ∀ e ∈ (claimCheckM bound c).trace σ,
      ((Sum.inl e.1, e.2) : PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp) ∈ tr)
    (hrun : (claimCheckM bound c).run σ = true) :
    X.certExtraction lay C₀ ec σ tr c = X.certExtractionOf lay C₀ ec tr c := by
  unfold certExtractionOf certExtraction
  cases proof : c.proof with
  | none => rfl
  | some p =>
    have hext : ∀ kind, (p.decider.2.chains kind).extract C₀ ec (traceAnswer tr) tr =
        (p.decider.2.chains kind).extract C₀ ec σ tr := by
      intro kind
      have hchk := run_checkM_of_claimCheckM proof hrun kind
      obtain ⟨hL, -, -⟩ := (CertChain.run_checkM _ bound _).mp hchk
      unfold CertChain.extract
      rw [extractChain_congr (Zs kind) C₀ ec tr _ _ _ fun o ho =>
        challengesOn_congr (Zs kind) o.1 o.2.1 o.2.2 fun e he => ?_]
      have hmem := hin e (mem_trace_claimCheckM proof kind
        (CertChain.mem_trace_checkM_verify _ hL ho
          (mem_trace_verify_transcript (Zs kind) _ o.1 o.2.1 o.2.2 he)))
      rw [traceAnswer_of_mem htr hmem]
      exact (OracleComp.eq_of_mem_trace he).symm
    have hread : p.decider.2.reading lay C₀ ec (traceAnswer tr) tr =
        p.decider.2.reading lay C₀ ec σ tr := by
      funext j
      simp only [CertLog.reading, CertLog.assignment, hext]
    simp only [hread]

/-! ## The summed bound with collisions in range -/

open Classical in
/-- **Long-run knowledge soundness of the two-slot IVC under variant L, with collisions in
range.** Take the hypotheses of `certified_knowledgeSound`, layouts that read depths below `q`,
a cap below `q` and `q ≤ 2^64`. Against an adversary of at most `Q` permutation queries, the share of the
permutations on which the final verifier of variant L accepts the adversary's claim and the
extraction is not valid in range is at most `certError` at `Q + certCalls rt bound` queries, at
any number of steps. An extraction valid in range is the witnesses of a valid run from `z_0` to
`z_n`, or a `SpongeCollision`.

Scope: the final verifier checks every certificate of the run, so its work is linear in the
run's length; the conclusion uses nothing of the lattice fold beyond the hash equation that the
last fresh instance carries and the range checks (the step count below `q`, both depths within
the cap, `i + 1 < q` in each step circuit); and a collision is two different inputs to one fixed
sponge hash with one output (`Duplex.HashCollision`), between hash inputs in range: the state
sponge on the absorbed elements of the two inputs, or the digest sponge on the absorbed elements
of the two accumulators of one slot. The digest's input is injective for `q ≤ 2^64`
(`digestInput_injective`), which is where that hypothesis is used. -/
theorem certified_knowledgeSound_inRange {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec rt (err kind))
    {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ rt) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ X.InRangeValid (A.run (answer σ)) (X.certExtraction lay C₀ ec σ
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      certError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  card_certAccepts_not_le hl hstep hfl hfn hal han hfr had har hr hw hmid hA bound _
    fun _ hacc hsat => certExtraction_inRange sound ranged hsys hcap hq hacc hsat

open Classical in
/-- **Long-run knowledge soundness of the two-slot IVC under variant L, with collisions in range
and the extractor of the trace alone.** It is `certified_knowledgeSound_inRange` with the
extraction `certExtractionOf` on the trace of the adversary followed by the final check and the
adversary's claim: the extractor is not given the permutation. It bounds the share of the
permutations on which the final verifier accepts and that extractor fails. It is not a bound on
the chance of accepting a false claim: the state hash and the digest use a fixed sponge, which
costs the adversary no query, and a `SpongeCollision` of it counts as a valid extraction, so a
bound on forgeries needs also an efficient extractor and collision resistance of that sponge,
and neither is proved.

Scope: the final verifier checks every certificate of the run, so its work is linear in the
run's length; the conclusion uses nothing of the lattice fold beyond the hash equation that the
last fresh instance carries and the range checks (the step count below `q`, both depths within
the cap, `i + 1 < q` in each step circuit); and a collision is two different inputs to one fixed
sponge hash with one output (`Duplex.HashCollision`), between hash inputs in range: the state
sponge on the absorbed elements of the two inputs, or the digest sponge on the absorbed elements
of the two accumulators of one slot. The digest's input is injective for `q ≤ 2^64`
(`digestInput_injective`), which is where that hypothesis is used. -/
theorem certified_knowledgeSound_trace {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec rt (err kind))
    {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ rt) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ X.InRangeValid (A.run (answer σ)) (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      certError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  card_certAccepts_not_le hl hstep hfl hfn hal han hfr had har hr hw hmid hA bound _
    fun σ hacc hsat => by
      rw [← certExtraction_eq_certExtractionOf (σ := σ)
        (fun e he => OracleComp.eq_of_mem_trace he)
        (fun e he => mem_trace_logGame (answer σ) he) hacc.2.1]
      exact certExtraction_inRange sound ranged hsys hcap hq hacc hsat

open Classical in
/-- **Under a bound on the collisions that the extractor returns, an accepted claim has a valid
history.** Take the hypotheses of `certified_knowledgeSound_trace` and an adversary for which the
final verifier accepts and `certExtractionOf` on the trace returns a `SpongeCollision` on at most
an `ε` share of the permutations. Then the final verifier accepts a claim for which
`certExtractionOf` on the trace is not the witnesses of a valid run on at most a
`certError + ε` share of the permutations.

Scope. The hypothesis is on this adversary and this extractor, over the permutations of the
certificates' sponge. It is not derived from `OpenSecurity.two_slot_sponge_collision`, which
bounds a machine with a random tape and no permutation: the derivation needs a machine that
computes the adversary followed by the extractor on a permutation it samples, which no definition
here states. The conclusion is that the extractor returns a valid history, and no claim bounds
the extractor's running time. -/
theorem certified_history_trace {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec rt (err kind))
    {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ rt) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        X.IsCollision (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      ε * (Fintype.card (Block (ZMod q) rt cp)).factorial) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ X.IsHistory (A.run (answer σ)) (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      (certError Zs rt roots err bound (Q + certCalls Zs rt bound) + ε) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  have h := certified_knowledgeSound_trace sound ranged hsys hcap hq hl hstep hfl hfn hal han hfr
    had har hr hw hmid hA bound
  rw [add_mul]
  refine le_trans ?_ (add_le_add h hcol)
  exact_mod_cast card_not_history_le _ _ _

/-! ## The long-run theorems with one step error a chain -/

open Classical in
/-- **Long-run knowledge soundness with collisions in range and one step error a chain.** It is
`certified_knowledgeSound_inRange` with `certFirstError` in place of `certError`: each kind's
step error is paid once, at `bound · verifyCalls rt` more queries, and not `bound` times. -/
theorem certified_knowledgeSound_inRange_firstFail {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec rt (err kind))
    {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ rt) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ X.InRangeValid (A.run (answer σ)) (X.certExtraction lay C₀ ec σ
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      certFirstError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  card_certAccepts_not_le_firstFail hl hstep hfl hfn hal han hfr had har hr hw hmid hA bound _
    fun _ hacc hsat => certExtraction_inRange sound ranged hsys hcap hq hacc hsat

open Classical in
/-- **Long-run knowledge soundness with collisions in range, the extractor of the trace alone
and one step error a chain.** It is `certified_knowledgeSound_trace`, with its scope, and
`certFirstError` in place of `certError`: each kind's step error is paid once, at
`bound · verifyCalls rt` more queries, and not `bound` times. The extractor and the trace it
reads are those of `certified_knowledgeSound_trace`. -/
theorem certified_knowledgeSound_trace_firstFail {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec rt (err kind))
    {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ rt) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ X.InRangeValid (A.run (answer σ)) (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      certFirstError Zs rt roots err bound (Q + certCalls Zs rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial :=
  card_certAccepts_not_le_firstFail hl hstep hfl hfn hal han hfr had har hr hw hmid hA bound _
    fun σ hacc hsat => by
      rw [← certExtraction_eq_certExtractionOf (σ := σ)
        (fun e he => OracleComp.eq_of_mem_trace he)
        (fun e he => mem_trace_logGame (answer σ) he) hacc.2.1]
      exact certExtraction_inRange sound ranged hsys hcap hq hacc hsat

open Classical in
/-- **Under a bound on the collisions that the extractor returns, an accepted claim has a valid
history, with one step error a chain.** It is `certified_history_trace`, with its scope, and
`certFirstError` in place of `certError`. -/
theorem certified_history_trace_firstFail {lay : ∀ kind, X.Layout kind}
    (sound : ∀ kind, X.StepSound kind (lay kind))
    (ranged : ∀ kind, X.StepRanged kind (lay kind)) (hsys : X.Compiles Zs) (hcap : X.cap < q)
    (hq : q ≤ 2 ^ 64) (hl : 0 < l₂) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (Zs kind).SoundWithin C₀ ec rt (err kind))
    {roots : Finset (Fin cp → ZMod q)}
    (hfl : ∀ kind, (Zs kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (Zs kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (Zs kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (Zs kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (Zs kind).fresh.digest ≤ rt) (had : ∀ kind, 0 < (Zs kind).acc.digest)
    (har : ∀ kind, (Zs kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (Zs kind).acc.width) (hmid : ∀ kind, 0 < (Zs kind).midSize)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (Claim X.types (Slots X.shape.AccWitness × X.CertLog Zs))}
    {Q : ℕ} (hA : A.QueryBound Q) (bound : ℕ) {ε : ℝ}
    (hcol : (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        X.IsCollision (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      ε * (Fintype.card (Block (ZMod q) rt cp)).factorial) :
    (#{σ : Perm (Block (ZMod q) rt cp) | X.CertAccepts Zs σ bound (A.run (answer σ)) ∧
        ¬ X.IsHistory (A.run (answer σ)) (X.certExtractionOf lay C₀ ec
          ((logGame A (claimCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
      (certFirstError Zs rt roots err bound (Q + certCalls Zs rt bound) + ε) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  have h := certified_knowledgeSound_trace_firstFail sound ranged hsys hcap hq hl hstep hfl hfn
    hal han hfr had har hr hw hmid hA bound
  rw [add_mul]
  refine le_trans ?_ (add_le_add h hcol)
  exact_mod_cast card_not_history_le _ _ _

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
