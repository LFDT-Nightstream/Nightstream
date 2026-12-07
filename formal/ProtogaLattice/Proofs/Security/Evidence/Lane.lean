import ProtogaLattice.Proofs.History.Extraction.Adaptive.Fold.Game

/-!
# Primitive evidence for DR-018 A2 and A3

DR-008 gives the outer state hash and the inner accumulator digest distinct tags.
Both take field-word lists and return four field words.
-/

namespace ProtogaLattice.Exec.Circuit

theorem fixedWidthFrame {α β : Type} {width : ℕ} {f : α → List β}
    (size : ∀ x, (f x).length = width) (inj : Function.Injective f)
    (x y : α) (tail rest : List β) :
    f x ++ tail = f y ++ rest ↔ x = y ∧ tail = rest := by
  constructor
  · intro eqn
    obtain ⟨head, same⟩ := List.append_inj eqn ((size x).trans (size y).symm)
    exact ⟨inj head, same⟩
  · rintro ⟨rfl, rfl⟩
    rfl

theorem fixedWidthVector {α β : Type} {f : α → List β} {width : ℕ}
    (size : ∀ x, (f x).length = width) (inj : Function.Injective f) (n : ℕ) :
    Function.Injective (fun v : Fin n → α => (List.ofFn v).flatMap f) := by
  induction n with
  | zero => intro _ _ _; exact funext fun i => i.elim0
  | succ n ih =>
    intro v w eqn
    simp only [List.ofFn_succ, List.flatMap_cons, fixedWidthFrame size inj] at eqn
    exact funext (Fin.cases eqn.1 (congrFun (ih eqn.2)))

theorem laneAccElems_injective {q r N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ} :
    Function.Injective (laneAccElems (q := q) (N := N) (κ := κ) (ℓ₀ := ℓ₀)
      (ℓ₁ := ℓ₁) (s := s) (ℓ₂ := ℓ₂) (t := t) r) := by
  have ringSize (x : RqC q N) : (rElems x).length = N := List.length_ofFn
  have ringInj : Function.Injective (rElems (q := q) (N := N)) :=
    fun _ _ h => RqC.ext_coeff (congrFun (List.ofFn_injective h))
  have fieldSize (x : Fq2 q r) : (eElems x).length = 2 := rfl
  have fieldInj : Function.Injective (eElems (q := q) (r := r)) := by
    intro x y h
    simp only [eElems, List.cons.injEq, and_true] at h
    exact Fq2.ext' h.1 h.2
  have frameVec (n : ℕ) (x y : Fin n → RqC q N) := fixedWidthFrame (f := vecElems)
    (width := n * N) (fun v => by simp [vecElems, List.length_flatMap, Function.comp_def,
      List.map_ofFn, ringSize]) (fixedWidthVector ringSize ringInj n) x y
  have fieldVecSize (n : ℕ) (v : Fin n → Fq2 q r) :
      ((List.ofFn v).flatMap eElems).length = n * 2 := by
    simp [List.length_flatMap, List.map_ofFn, Function.comp_def, fieldSize]
  have frameField (n : ℕ) := fixedWidthFrame (fieldVecSize n) (fixedWidthVector fieldSize fieldInj n)
  have frameTable := fixedWidthFrame (width := s * (N * 2)) (f := fun v : Fin s → Fin N → Fq2 q r =>
    (List.ofFn v).flatMap fun row => (List.ofFn row).flatMap eElems)
    (fun v => by simp [List.length_flatMap, List.map_ofFn, Function.comp_def, fieldSize])
    (fixedWidthVector (fieldVecSize N) (fixedWidthVector fieldSize fieldInj N) s)
  intro x y same
  simp only [laneAccElems, List.append_assoc, frameVec, frameField, fixedWidthFrame fieldSize fieldInj,
    frameTable, fixedWidthFrame ringSize ringInj, ringInj.eq_iff] at same
  cases x
  cases y
  simp_all

end ProtogaLattice.Exec.Circuit

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open Circuit Protocols.IVC

attribute [local instance] fact_nonSquare_v1

inductive HashDomain
  | state
  | accumulator

def HashDomain.tag : HashDomain → Fin Params.v1Modulus × Fin Params.v1Modulus
  | .state => Duplex.tag StackIVC.ivcDomainLabel Params.v1.words (StackIVC.statePattern 4 4)
  | .accumulator => Duplex.tag accDomainLabel Params.v1.words (laneAccPattern 64 17 6 19 4 3 1)

structure SpongePair where
  domain : HashDomain
  left : List (Fin Params.v1Modulus)
  right : List (Fin Params.v1Modulus)

def SpongePair.Wins (p : SpongePair) : Prop :=
  p.left ≠ p.right ∧
    Duplex.hash Duplex.v1 p.domain.tag p.left 4 = Duplex.hash Duplex.v1 p.domain.tag p.right 4

abbrev V1Lane (logCols : ℕ) := LaneIVC Params.v1Modulus 2 64 64 17 6 19 logCols 4 3 1

def spongePair {logCols : ℕ} (X : V1Lane logCols) (x y : HashInput X.types) : SpongePair :=
  if X.stateElems x = X.stateElems y then
    ⟨.accumulator, laneAccElems 2 x.running, laneAccElems 2 y.running⟩
  else ⟨.state, X.stateElems x, X.stateElems y⟩

theorem spongePair_wins {logCols : ℕ} (X : V1Lane logCols) (sponge : X.sponge = Duplex.v1)
    (params : X.params = Params.v1.words) (width : X.dk.cs.w = 4) (state : X.zw = 4)
    (x y : HashInput X.types) (hx : x.iteration < Params.v1Modulus)
    (hy : y.iteration < Params.v1Modulus) (hne : x ≠ y)
    (hash : X.scheme.hash x = X.scheme.hash y) : (spongePair X x y).Wins := by
  simp only [LaneIVC.scheme, LaneIVC.schemeWithEquality] at hash
  by_cases he : X.stateElems x = X.stateElems y
  · obtain ⟨diff, dig⟩ := (X.stateHash_binds x y hne hx hy hash).resolve_left fun z => z.1 he
    have digWords := congrArg (Duplex.elemsOfBytes (q := Params.v1Modulus)) dig
    rw [laneXof_digest X sponge, laneXof_digest X sponge, params] at digWords
    rw [spongePair, ite_eq_left he]
    exact ⟨fun same => diff (laneAccElems_injective same), digWords⟩
  · rw [spongePair, ite_eq_right he]
    refine ⟨he, ?_⟩
    have words : Duplex.hash X.sponge X.stateTag (X.stateElems x) X.dk.cs.w =
        Duplex.hash X.sponge X.stateTag (X.stateElems y) X.dk.cs.w := by
      apply List.ext_getElem (by rw [length_hash, length_hash])
      intro i hi hj
      have lt : i < X.dk.cs.w := by simpa only [length_hash] using hi
      have val := congrFun hash ⟨i, lt⟩
      simpa only [LaneIVC.stateHash, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi,
        List.getElem?_eq_getElem hj, Option.getD_some] using val
    simpa only [HashDomain.tag, LaneIVC.stateTag, sponge, params, width, state] using words

def projectEvidence {bits : ℕ → ℕ} (get : List UInt8 → List Bool → List Bool)
    (A : Run bits) : Run bits :=
  fun x r => get ((readOctets x).getD []) (A x r)

theorem projectedChance {bits : ℕ → ℕ} (n : ℕ) (A : Run bits)
    (get : List UInt8 → List Bool → List Bool) (original primitive : List UInt8 → List Bool → Prop)
    (sound : ∀ seed out, original seed out → primitive seed (get seed out)) :
    evidenceChance n A original ≤ evidenceChance n (projectEvidence get A) primitive := by
  classical
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Finset.sum_le_sum
  intro z _
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Nat.cast_le.mpr
  apply Finset.card_le_card
  apply Finset.monotone_filter_right
  intro r _ h
  simpa only [projectEvidence, readOctets_seedBits, Option.getD_some] using sound _ _ h

def spongeOutput (wire : Wire) (enc : Encoding SpongePair) (seed : List UInt8)
    (out : List Bool) : List Bool :=
  match (wire.collision seed).decode out with
  | none => []
  | some ⟨a, x, y⟩ => enc.encode (spongePair (a.lane seed) x y)

def spongeWins (enc : Encoding SpongePair) (_ : List UInt8) (out : List Bool) : Prop :=
  ∃ p, enc.decode out = some p ∧ p.Wins

theorem stateCollisionChance {bits : ℕ → ℕ} (wire : Wire) (enc : Encoding SpongePair)
    (A : Run bits) :
    evidenceChance 32 A (collisionWins wire) ≤
      evidenceChance 32 (projectEvidence (spongeOutput wire enc) A) (spongeWins enc) := by
  apply projectedChance
  rintro seed out ⟨a, x, y, read, hx, hy, ne, hash⟩
  refine ⟨spongePair (a.lane seed) x y, ?_, spongePair_wins (a.lane seed) rfl rfl rfl rfl x y hx hy ne hash⟩
  simp only [spongeOutput, read]
  exact (enc.canonical _ _).mpr rfl

def vectorOutput (wire : Wire) (seed : List UInt8) (out : List Bool) : List Bool :=
  match (wire.solution seed).decode out with
  | none => []
  | some ⟨_, v⟩ => seedBits (RqC.encodeVec v)

open ProtogaLattice.Math ProtogaLattice.Relations

/-- Definition 3 for the DR-011 key derived from the seed. The solver outputs just the
canonical ring vector. The application and its CCS do not enter this experiment. -/
def keySolutionWins (rank width bound : ℕ) (seed : List UInt8) (out : List Bool) : Prop :=
  ∃ v : WitnessVector width, (readOctets out).bind (RqC.decodeVec width) = some v ∧
    IsMSISSolution (negaNorm Params.v1Modulus 64)
      (Matrix.map (deriveKey Params.v1Modulus 64 rank width seed) RqC.toRq) bound
      (fun j => RqC.toRq (v j))

theorem vectorRoundtrip {q N n : ℕ} [NeZero q] (hq : q ≤ 2 ^ 64) (v : Fin n → RqC q N) :
    (readOctets (seedBits (RqC.encodeVec v))).bind (RqC.decodeVec n) = some v := by
  rw [readOctets_seedBits, Option.bind_some]
  exact RqC.decodeVec_encodeVec hq v

theorem v1Break_eq (a : Application) (seed : List UInt8) (v : WitnessVector (2 ^ 19)) :
    (a.relation seed).breaks v =
      IsMSISSolution (negaNorm Params.v1Modulus 64)
        (Matrix.map (deriveKey Params.v1Modulus 64 17 (2 ^ 19) seed) RqC.toRq)
        Params.v1.chainMSIS (fun j => RqC.toRq (v j)) := rfl

theorem vectorOutput_eq (wire : Wire) (seed : List UInt8) (out : List Bool)
    (a : Application) (v : WitnessVector (2 ^ 19))
    (read : (wire.solution seed).decode out = some ⟨a,v⟩) :
    vectorOutput wire seed out = seedBits (RqC.encodeVec v) :=
  congrArg (fun o => match o with
    | none => []
    | some ⟨_, w⟩ => seedBits (RqC.encodeVec w)) read

theorem keySolutionChance {bits : ℕ → ℕ} (wire : Wire) (A : Run bits) :
    evidenceChance 32 A (solutionWins wire) ≤ evidenceChance 32
      (projectEvidence (vectorOutput wire) A)
      (keySolutionWins 17 (2 ^ 19) Params.v1.chainMSIS) := by
  apply projectedChance
  rintro seed out ⟨a, v, read, win⟩
  rw [vectorOutput_eq wire seed out a v read]
  exact ⟨v, vectorRoundtrip (by decide) v, Eq.mp (v1Break_eq a seed v) win⟩

def ProjectedWithin (get : List UInt8 → List Bool → List Bool)
    (original primitive : MachineProfile) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), original.Admits bits A →
    primitive.Admits bits (projectEvidence get A)

def BoundedSuccess (event : List UInt8 → List Bool → Prop) (profile : MachineProfile)
    (δ : ℚ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), profile.Admits bits A → evidenceChance 32 A event ≤ δ

theorem stateHash_of_sponge (wire : Wire) (enc : Encoding SpongePair)
    (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (spongeOutput wire enc) attack primitive)
    (hard : BoundedSuccess (spongeWins enc) primitive δ) :
    BoundedSuccess (collisionWins wire) attack δ :=
  fun bits A adm => (stateCollisionChance wire enc A).trans (hard bits _ (cost bits A adm))

theorem applicationMSIS_of_seededKey (wire : Wire) (attack primitive : MachineProfile) (δ : ℚ)
    (cost : ProjectedWithin (vectorOutput wire) attack primitive)
    (hard : BoundedSuccess (keySolutionWins 17 (2 ^ 19) Params.v1.chainMSIS) primitive δ) :
    BoundedSuccess (solutionWins wire) attack δ :=
  fun bits A adm => (keySolutionChance wire A).trans (hard bits _ (cost bits A adm))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
