import ProtogaLattice.Implementation.IVC.Scheme.Update.Seeded
import ProtogaLattice.Proofs.Security.StateHash.Framing.Projection
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.OpeningParts
import ProtogaLattice.Proofs.History.Recovery.Keyed
import ProtogaLattice.Spec.Security.StateHash.Domains

/-!
# Polytime accumulator-digest bypass of the keyed framed state-hash game

DR-018 A2 and `FramedStateHash.keyedStructuredCollision`. Because `laneAccDigest`
hashes the 1,978 accumulator words with unkeyed `Duplex.v1`, one fixed colliding
accumulator pair exists independently of the 32-byte setup seed. A non-uniform
affine-time machine with no seed table hardwires that pair, computes
`(a.scheme seed).key` on the fly from the 256-bit seed via
`SeededRecursiveUpdate.physical_digest`, and achieves advantage 1 across all
`2^256` seeds.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyedAccumulatorBreak

open Protocols.IVC FramedStateHash PhysicalBitProgram PhysicalOpeningParts Circuit
open LaneAccCodec FoldProjectionMachine
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.stateHash LaneIVC.pp deriveKey

abbrev Seed := Fin 32 → UInt8
local notation "Q" => Params.v1Modulus

def prefixRing (v : Fin 5 → Fin Q) : RqC Q 64 :=
  ⟨Vector.ofFn fun i : Fin 64 => if h : i.val < 5 then v ⟨i.val, h⟩ else ⟨0, by decide⟩⟩

def withPrefix (v : Fin 5 → Fin Q) : Running :=
  { (laneInitAcc : Running) with cm := fun j => if j.val = 0 then prefixRing v else 0 }

theorem withPrefix_injective : Function.Injective withPrefix := by
  intro v w eq
  have hcm := congrFun (congrArg LaneAccC.cm eq) ⟨0, by decide⟩
  simp only [withPrefix, ↓reduceIte] at hcm
  funext i
  have hcoeff := congrArg (fun r : RqC Q 64 => r.coeffs[i.val]'(by omega)) hcm
  simpa only [prefixRing, Vector.getElem_ofFn, i.isLt, ↓reduceDIte] using hcoeff

/-- Two distinct v1 accumulators share the same unkeyed `laneAccDigest`, independent of setup seed. -/
theorem exists_colliding_accumulators :
    ∃ acc₁ acc₂ : Running, acc₁ ≠ acc₂ ∧
      laneAccDigest 2 Params.v1.words acc₁ = laneAccDigest 2 Params.v1.words acc₂ := by
  have hlen (acc : Running) : (laneAccDigest 2 Params.v1.words acc).length = 4 := by
    unfold laneAccDigest
    exact length_hash ..
  let dig (v : Fin 5 → Fin Q) (i : Fin 4) : Fin Q :=
    (laneAccDigest 2 Params.v1.words (withPrefix v)).get (i.cast (hlen (withPrefix v)).symm)
  have size : Fintype.card (Fin 4 → Fin Q) < Fintype.card (Fin 5 → Fin Q) := by
    simp only [Fintype.card_fun, Fintype.card_fin]
    exact Nat.pow_lt_pow_right (by decide) (by decide)
  obtain ⟨v, w, hne, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt dig size
  refine ⟨withPrefix v, withPrefix w, fun h => hne (withPrefix_injective h), ?_⟩
  apply List.ext_getElem
  · rw [hlen, hlen]
  · intro i hi _
    have hi4 : i < 4 := by rwa [hlen] at hi
    simpa [dig] using congrFun heq ⟨i, hi4⟩

def recordOf (k : Words) (acc : Running) : Data :=
  (k, ⟨0, by decide⟩, fun _ => ⟨0, by decide⟩, fun _ => ⟨0, by decide⟩, acc)

theorem pair_wins_structured (a : Application) (seed : List UInt8)
    (acc₁ acc₂ : Running) (hne : acc₁ ≠ acc₂)
    (hdig : laneAccDigest 2 Params.v1.words acc₁ = laneAccDigest 2 Params.v1.words acc₂) :
    let d : Data × Data := (recordOf (a.scheme seed).key acc₁, recordOf (a.scheme seed).key acc₂)
    keyedStructuredCollision seed (seedBits (payload.encode d)) := by
  intro d
  have hread : (readOctets (seedBits (payload.encode d))).bind payload.decode = some d := by
    rw [readOctets_seedBits, Option.bind_some]
    exact (payload.canonical _ _).mpr rfl
  have hwords : words d.1 = words d.2 := by
    simp only [d, words, recordOf, hdig]
  have hmsg : messages d = ⟨.accumulator, laneAccElems 2 acc₁, laneAccElems 2 acc₂⟩ := by
    rw [messages, ite_eq_left hwords]; rfl
  have hneElems : laneAccElems 2 acc₁ ≠ laneAccElems 2 acc₂ :=
    fun eq => hne (laneAccElems_injective eq)
  refine ⟨d, hread, ⟨a, rfl⟩, ?_, ?_⟩
  · rw [hmsg]
    change (laneAccElems 2 acc₁).length = 1978 ∧ (laneAccElems 2 acc₂).length = 1978
    exact ⟨acc_words acc₁, acc_words acc₂⟩
  · rw [hmsg]
    exact ⟨hneElems, hdig⟩

theorem pair_wins_keyed (base : Wire) (header : Encoding Header)
    (a : Application) (seed : List UInt8) (acc₁ acc₂ : Running) (hne : acc₁ ≠ acc₂)
    (hdig : laneAccDigest 2 Params.v1.words acc₁ = laneAccDigest 2 Params.v1.words acc₂) :
    let d : Data × Data := (recordOf (a.scheme seed).key acc₁, recordOf (a.scheme seed).key acc₂)
    let raw := frame (header.encode (a, 0, 0)) (seedBits (payload.encode d))
    KeyedStateHash.wins (FramedStateHash.wire base header) seed raw := by
  intro d raw
  let z0 : Fin Q := ⟨0, by decide⟩
  let z4 : Words := fun _ => z0
  let x : HashInput (a.lane seed).types := ⟨(a.scheme seed).key, 0, z4, z4, acc₁⟩
  let y : HashInput (a.lane seed).types := ⟨(a.scheme seed).key, 0, z4, z4, acc₂⟩
  have hpack : pack (seed := seed) ⟨a, x, y⟩ = ((a, 0, 0), d) := by
    have h0 : (0 : ℕ) / Q = 0 := Nat.zero_div Q
    have hfin : Fin.ofNat Q 0 = z0 := Fin.ext (Nat.zero_mod Q)
    change ((a, 0 / Q, 0 / Q),
      ((a.scheme seed).key, Fin.ofNat Q 0, z4, z4, acc₁),
      ((a.scheme seed).key, Fin.ofNat Q 0, z4, z4, acc₂)) = _
    rw [h0, hfin]
    rfl
  have hraw : encode header (⟨a, x, y⟩ : Evidence seed) = raw := by
    simp only [encode, hpack, raw]
  have hdec : ((FramedStateHash.wire base header).collision seed).decode raw = some ⟨a, x, y⟩ :=
    (canonical seed header raw ⟨a, x, y⟩).mpr hraw
  have hneXY : x ≠ y := fun eq => hne (congrArg HashInput.running eq)
  have hElems : (a.lane seed).stateElems x = (a.lane seed).stateElems y := by
    rw [← words_parts a seed x, ← words_parts a seed y]
    have hx : (parts x).2 = d.1 := congrArg (Prod.fst ∘ Prod.snd) hpack
    have hy : (parts y).2 = d.2 := congrArg (Prod.snd ∘ Prod.snd) hpack
    rw [hx, hy]
    simp only [d, words, recordOf, hdig]
  have hhash : (a.lane seed).scheme.hash x = (a.lane seed).scheme.hash y := by
    change (a.lane seed).stateHash x = (a.lane seed).stateHash y
    unfold LaneIVC.stateHash
    simp only [hElems]
  have hlt : 0 < Q := by decide
  exact ⟨a, x, y, hdec, rfl, hlt, hlt, hneXY, hhash⟩

def tailBytes (acc : Running) : List UInt8 :=
  let word := ClearProofCodec.coefficient (q := Q) (by decide)
  let state := word.vector 4
  let z4 : Words := fun _ => ⟨0, by decide⟩
  word.encode ⟨0, by decide⟩ ++ state.encode z4 ++ state.encode z4 ++
    (ClearProofCodec.accumulator (q := Q) (r := 2) (N := 64) (κ := 17) (ℓ₀ := 6) (ℓ₁ := 19)
      (s := 4) (ℓ₂ := 3) (t := 1) (by decide)).encode acc

theorem fields_recordOf (k : Words) (acc : Running) :
    FramedStateHash.fields.encode (recordOf k acc) = FreshHashInput.encodeFour k ++ tailBytes acc := by
  simp only [FramedStateHash.fields, recordOf, tailBytes, Fixed.pair, Fixed.vector,
    ClearProofCodec.coefficient, FreshHashInput.encodeFour, List.append_assoc]

theorem payload_recordOf_bits (a : Application) (z : Seed) (acc₁ acc₂ : Running) :
    let d : Data × Data := (recordOf (a.scheme (List.ofFn z)).key acc₁, recordOf (a.scheme (List.ofFn z)).key acc₂)
    seedBits (payload.encode d) =
      ComputedRecursiveUpdate.keyBits a (List.ofFn z) ++ seedBits (tailBytes acc₁) ++
        (ComputedRecursiveUpdate.keyBits a (List.ofFn z) ++ seedBits (tailBytes acc₂)) := by
  intro d
  have hkey : seedBits (FreshHashInput.encodeFour (a.scheme (List.ofFn z)).key) =
      ComputedRecursiveUpdate.keyBits a (List.ofFn z) := rfl
  simp only [d, payload, Fixed.pair, fields_recordOf, seedBits, List.flatMap_append,
    List.append_assoc] at hkey ⊢
  rw [← hkey]

theorem readOctets_exists : ∀ bs : List Bool, bs.length % 8 = 0 → ∃ xs : List UInt8, readOctets bs = some xs
  | [], _ => ⟨[], rfl⟩
  | a :: b :: c :: d :: e :: f :: g :: h :: tail, hlen => by
    have htail : tail.length % 8 = 0 := by simp at hlen; omega
    obtain ⟨xs, hxs⟩ := readOctets_exists tail htail
    exact ⟨UInt8.ofBitVec (BitVec.ofBoolListLE [a, b, c, d, e, f, g, h]) :: xs, by
      simp [readOctets, hxs]⟩
  | [_], h => by simp at h
  | [_, _], h => by simp at h
  | [_, _, _], h => by simp at h
  | [_, _, _, _], h => by simp at h
  | [_, _, _, _, _], h => by simp at h
  | [_, _, _, _, _, _], h => by simp at h
  | [_, _, _, _, _, _, _], h => by simp at h

noncomputable def pad256Expr : Expr :=
  take 256 (append .input (.const (List.replicate 256 false)))

theorem pad256_length (x : List Bool) : (pad256Expr.eval x).length = 256 := by
  simp only [pad256Expr, take, Expr.eval.eq_12, append_eval, Expr.eval.eq_1, Expr.eval.eq_5,
    List.length_take, List.length_append, List.length_replicate]
  omega

theorem pad256_seed (z : Seed) : pad256Expr.eval (seedBits (List.ofFn z)) = seedBits (List.ofFn z) := by
  have hlen : (seedBits (List.ofFn z)).length = 256 := by simp [seedBits_length]
  simp only [pad256Expr, take, Expr.eval.eq_12, append_eval, Expr.eval.eq_1, Expr.eval.eq_5]
  rw [← hlen, List.take_left]

noncomputable def seedOfBits (x : List Bool) : Seed :=
  match SeededRecursiveUpdate.seedWire.decode (pad256Expr.eval x) with
  | some z => z
  | none => fun _ => 0

theorem seedWire_encode_seedOfBits (x : List Bool) :
    SeededRecursiveUpdate.seedWire.encode (seedOfBits x) = pad256Expr.eval x := by
  have hlen : (pad256Expr.eval x).length = 256 := pad256_length x
  obtain ⟨bs, hbs⟩ := readOctets_exists (pad256Expr.eval x) (by omega)
  have hblen : bs.length = 32 := by
    have hsb := congrArg List.length (seedBits_readOctets hbs)
    rw [seedBits_length, hlen] at hsb
    omega
  have hdec : SeededRecursiveUpdate.seedWire.decode (pad256Expr.eval x) =
      some (fun i : Fin 32 => bs[i.val]'(by omega)) := by
    simp only [SeededRecursiveUpdate.seedWire, CanonicalStageWire.octets, hbs, Option.bind_some,
      SeededRecursiveUpdate.readSeed, hblen, ↓reduceDIte]
  simp only [seedOfBits, hdec]
  exact (SeededRecursiveUpdate.seedWire.canonical _ _).mp hdec

theorem seedOfBits_seed (z : Seed) : seedOfBits (seedBits (List.ofFn z)) = z := by
  have h : SeededRecursiveUpdate.seedWire.decode (pad256Expr.eval (seedBits (List.ofFn z))) = some z := by
    rw [pad256_seed]
    exact (SeededRecursiveUpdate.seedWire.canonical _ _).mpr rfl
  simp only [seedOfBits, h]

theorem pad256_at : ∃ c : Cost, At c raw SeededRecursiveUpdate.seedWire seedOfBits :=
  ⟨pad256Expr.cost, At.transport pad256Expr.compileAtCost id (fun _ => rfl)
    (fun x => (seedWire_encode_seedOfBits x).symm)⟩

theorem emit_pair_at (t1 t2 : List Bool) :
    ∃ c : Cost, At c raw raw (fun k => k ++ t1 ++ (k ++ t2)) := by
  let e : Expr := append (append .input (.const t1)) (append .input (.const t2))
  refine ⟨e.cost, At.transport e.compileAtCost id (fun _ => rfl) fun k => ?_⟩
  simp only [e, raw, id_eq, append_eval, Expr.eval.eq_1, Expr.eval.eq_5]

theorem emit_framed_pair_at (hdr t1 t2 : List Bool) :
    ∃ c : Cost, At c raw raw (fun k => frame hdr (k ++ t1 ++ (k ++ t2))) := by
  let e : Expr := .frame (.const hdr) (append (append .input (.const t1)) (append .input (.const t2)))
  refine ⟨e.cost, At.transport e.compileAtCost id (fun _ => rfl) fun k => ?_⟩
  simp only [e, raw, id_eq, Expr.eval.eq_4, append_eval, Expr.eval.eq_1, Expr.eval.eq_5]

theorem admits_of_at {c : Cost} {f : List Bool → List Bool} (h : At c raw raw f)
    (p : MachineProfile) (space : c.control ≤ p.control)
    (time : ∀ n, c.slope * n + c.fixed ≤ p.time.eval n) :
    p.Admits (fun _ => 0) (fun x _ => f x) := by
  obtain ⟨M⟩ := h
  refine ⟨fun _ => Nat.zero_le _, ⟨{
    machine := M.machine
    finiteAlphabet := M.finiteAlphabet
    steps := fun x _ => c.slope * x.length + c.fixed
    computes := fun x r => by
      have hr : List.ofFn r = [] := by simp
      simpa only [hr, raw, id_eq] using M.computes x
    expected := fun x => by
      simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin,
        Fintype.card_bool, pow_zero, smul_eq_mul, one_mul, mul_one] using time x.length
  }, M.controlBound.trans space⟩⟩

theorem chance_one_of_all {f : List Bool → List Bool} {event : List UInt8 → List Bool → Prop}
    (all : ∀ z : Seed, event (List.ofFn z) (f (seedBits (List.ofFn z)))) :
    evidenceChance (bits := fun _ => 0) 32 (fun x _ => f x) event = 1 := by
  classical
  have hfilt (z : Seed) :
      (Finset.univ.filter fun _ : Fin 0 → Bool => event (List.ofFn z) (f (seedBits (List.ofFn z)))) = Finset.univ :=
    Finset.filter_true_of_mem fun _ _ => all z
  simp only [evidenceChance, hfilt, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, pow_zero, Nat.cast_one, div_one, Finset.sum_const, nsmul_eq_mul, mul_one]
  exact div_self (by positivity)

theorem limit_of_at {c : Cost} {f : List Bool → List Bool} {event : List UInt8 → List Bool → Prop}
    (h : At c raw raw f) (all : ∀ z : Seed, event (List.ofFn z) (f (seedBits (List.ofFn z)))) :
    ∃ cost : Cost, ∀ (p : MachineProfile) (δ : ℚ),
      cost.control ≤ p.control → (∀ n, cost.slope * n + cost.fixed ≤ p.time.eval n) →
      BoundedSuccess event p δ → 1 ≤ δ :=
  ⟨c, fun p _ space time hard =>
    (chance_one_of_all all).symm.le.trans (hard _ _ (admits_of_at h p space time))⟩

/-- There exists an affine-time non-uniform machine whose finite control contains a colliding accumulator pair and the fixed-application DR-011 digest computation. -/
theorem structured_polytime_limit (a : Application) :
    ∃ cost : Cost, ∀ (p : MachineProfile) (δ : ℚ),
      cost.control ≤ p.control → (∀ n, cost.slope * n + cost.fixed ≤ p.time.eval n) →
      BoundedSuccess keyedStructuredCollision p δ → 1 ≤ δ := by
  obtain ⟨acc₁, acc₂, hne, hdig⟩ := exists_colliding_accumulators
  obtain ⟨cPad, hPad⟩ := pad256_at
  obtain ⟨cDig, tDig, hDig⟩ := SeededRecursiveUpdate.physical_digest a
  obtain ⟨cEmit, hEmit⟩ := emit_pair_at (seedBits (tailBytes acc₁)) (seedBits (tailBytes acc₂))
  refine limit_of_at (At.compose (At.compose hPad hDig) hEmit) fun z => ?_
  simp only [Function.comp_apply, seedOfBits_seed]
  rw [← payload_recordOf_bits a z acc₁ acc₂]
  exact pair_wins_structured a (List.ofFn z) acc₁ acc₂ hne hdig

/-- The framed keyed state-hash game admits an affine-time non-uniform machine at sufficiently large control and time budgets. -/
theorem keyed_wins_polytime_limit (base : Wire) (header : Encoding Header) (a : Application) :
    ∃ cost : Cost, ∀ (p : MachineProfile) (δ : ℚ),
      cost.control ≤ p.control → (∀ n, cost.slope * n + cost.fixed ≤ p.time.eval n) →
      KeyedStateHash.state_hash_advantage (FramedStateHash.wire base header) p δ → 1 ≤ δ := by
  obtain ⟨acc₁, acc₂, hne, hdig⟩ := exists_colliding_accumulators
  obtain ⟨cPad, hPad⟩ := pad256_at
  obtain ⟨cDig, tDig, hDig⟩ := SeededRecursiveUpdate.physical_digest a
  obtain ⟨cEmit, hEmit⟩ :=
    emit_framed_pair_at (header.encode (a, 0, 0)) (seedBits (tailBytes acc₁)) (seedBits (tailBytes acc₂))
  refine limit_of_at (At.compose (At.compose hPad hDig) hEmit) fun z => ?_
  simp only [Function.comp_apply, seedOfBits_seed]
  rw [← payload_recordOf_bits a z acc₁ acc₂]
  exact pair_wins_keyed base header a (List.ofFn z) acc₁ acc₂ hne hdig

/-- The `.state`-domain branch of `keyedStructuredCollision`, where the two 17-word state-hash
inputs differ and the first carries the sampled setup key of a fitting application. -/
def keyedStateBranchCollision (seed : List UInt8) (out : List Bool) : Prop :=
  ∃ d, ((readOctets out).bind payload.decode) = some d ∧
    (∃ a : Application, d.1.1 = (a.scheme seed).key) ∧
    words d.1 ≠ words d.2 ∧ (messages d).AtDomainWidth ∧ (messages d).Wins

/-- The `.accumulator`-domain branch of `keyedStructuredCollision`, where both 17-word state-hash
inputs agree so `messages d` reduces to an unkeyed `laneAccDigest` collision. -/
def unkeyedAccumulatorBranch (seed : List UInt8) (out : List Bool) : Prop :=
  ∃ d, ((readOctets out).bind payload.decode) = some d ∧
    (∃ a : Application, d.1.1 = (a.scheme seed).key) ∧
    words d.1 = words d.2 ∧ (messages d).AtDomainWidth ∧ (messages d).Wins

/-- `keyedStructuredCollision` splits into a seed-keyed state-branch collision
or an unkeyed accumulator-digest collision. -/
theorem keyedStructuredCollision_iff_branches (seed : List UInt8) (out : List Bool) :
    keyedStructuredCollision seed out ↔
      keyedStateBranchCollision seed out ∨ unkeyedAccumulatorBranch seed out := by
  constructor
  · rintro ⟨d, hread, hkey, hwidth, hwin⟩
    by_cases hEq : words d.1 = words d.2
    · exact Or.inr ⟨d, hread, hkey, hEq, hwidth, hwin⟩
    · exact Or.inl ⟨d, hread, hkey, hEq, hwidth, hwin⟩
  · rintro (⟨d, hread, hkey, _, hwidth, hwin⟩ | ⟨d, hread, hkey, _, hwidth, hwin⟩) <;>
      exact ⟨d, hread, hkey, hwidth, hwin⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyedAccumulatorBreak
