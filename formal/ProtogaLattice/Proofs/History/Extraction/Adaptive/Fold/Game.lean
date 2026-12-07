import ProtogaLattice.Implementation.IVC.Scheme.Update.Encoding.OpeningBytes
import ProtogaLattice.Proofs.IVC.Scheme.Knowledge
import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-!
# Setup-dependent attacks against the v1 lane fold

HyperNova Definition 7 and DR-018 (A1, A4). A malicious plain-model prover receives the seed
and a uniform random tape. Its output selects a fitting block and a fold claim. The extractor
receives the same seed and adversary tape, plus independent private randomness. Opening and break outputs use canonical
ring-vector bytes. The remaining encodings are experiment parameters. Uniform setup coins give the seed bytes.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Protocols.IVC ProtogaLattice.Exec.Circuit

attribute [local instance] fact_nonSquare_v1

/-- A fitting application selected after the public setup. -/
structure Application where
  logCols : ℕ
  room : 4 + 4 < 2 ^ logCols
  block : Block Params.v1Modulus 4
  spans : List Span
  fits : V1LaneFits room block spans

def Application.lane (a : Application) (seed : List UInt8) :=
  v1LaneIVC a.room seed a.block a.spans

noncomputable def Application.scheme (a : Application) (seed : List UInt8) := (a.lane seed).scheme

def Application.relation (a : Application) (seed : List UInt8) :=
  v1LaneRelations a.room seed a.block a.spans

/-- Prover claims, witness histories and adversarial evidence for the same selected application. -/
structure Wire where
  claim : (seed : List UInt8) → Encoding ((a : Application) × FoldClaim (a.lane seed).types)
  statement : (seed : List UInt8) → Encoding ((a : Application) ×
    Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
  history : (seed : List UInt8) → (a : Application) → Encoding (List (a.lane seed).types.Witness)
  collision : (seed : List UInt8) → Encoding ((a : Application) ×
    HashInput (a.lane seed).types × HashInput (a.lane seed).types)
  solution : (seed : List UInt8) → Encoding ((a : Application) × (a.lane seed).types.Break)

/-- Fixed encodings used to run the typed adversaries of Lemma 17. The tape encoder also
applies to the product tapes formed by the recursive extractor. -/
structure StageWire (T : Types) where
  tape : (τ : Type) → [Fintype τ] → Encoding τ
  fold : Encoding (Option (FoldClaim T))
  stage : Encoding (Claim T T.RunningWitness × Pending T)
  opening : Encoding (T.RunningWitness × T.FreshWitness ⊕ T.Break)

/-- An input to the extractor determines both the public seed and the adversary tape. -/
def extractorInput (s r : List Bool) : List Bool :=
  List.replicate s.length true ++ [false] ++ s ++ r

theorem extractorInput_injective {s r s' r' : List Bool}
    (same : extractorInput s r = extractorInput s' r') : s = s' ∧ r = r' := by
  have count (a b : List Bool) : ((extractorInput a b).takeWhile id).length = a.length := by
    simp [extractorInput, List.append_assoc]
  have len : s.length = s'.length := by rw [← count s r, same, count]
  simp [extractorInput, List.append_assoc, len] at same
  have lhs := congrArg (List.take s.length) same
  have rhs := congrArg (List.drop s.length) same
  simpa [len] using And.intro lhs rhs

/-- Every attack and extractor consumes a uniform finite bit tape. -/
abbrev Run (bits : ℕ → ℕ) := (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool

/-- One budgeted deterministic machine computes the typed map on every encoded tape. -/
def realizes {τ β : Type} (profile : MachineProfile) (input : Encoding τ) (output : Encoding β)
    (f : τ → β) : Prop :=
  ∃ run : Run (fun _ => 0), profile.Admits (fun _ => 0) run ∧
    ∀ t, run (input.encode t) Fin.elim0 = output.encode (f t)

def stageAdmitted {T : Types} (profile : MachineProfile) (wire : StageWire T)
    (st : Stage T T.RunningWitness) : Prop :=
  realizes profile (wire.tape st.Tape) wire.stage fun t => (st.claim t, st.pending t)

def foldAdmitted {T : Types} (profile : MachineProfile) (wire : StageWire T)
    (A : NifsAdversary T) : Prop :=
  realizes profile (wire.tape A.Tape) wire.fold A.claim

/-- The extractor's typed uniform coins are represented by equally likely finite bit tapes.
The machine computes its two openings or break for every original prover tape and private tape. -/
def extractorEfficient {T : Types} (profile : MachineProfile) (wire : StageWire T)
    (A : NifsAdversary T) (E : NifsExtractor A) : Prop :=
  ∃ (k : ℕ) (coins : (Fin k → Bool) ≃ E.Coins) (run : Run (fun _ => k)),
    profile.Admits (fun _ => k) run ∧ ∀ t r,
      run ((wire.tape A.Tape).encode t) r = wire.opening.encode (E.run t (coins r))

def failed (wire : Wire) (seed : List UInt8) (attackOutput extracted : List Bool) : Prop :=
  ∃ a c, (wire.claim seed).decode attackOutput = some ⟨a, c⟩ ∧
    c.Accepted (a.lane seed).scheme (a.relation seed) ∧
    ¬ ∃ w, openingEncoding.decode extracted = some w ∧ c.Extracted (a.relation seed) w

def missingHistory (wire : Wire) (depth : ℕ) (seed : List UInt8)
    (attackOutput extracted : List Bool) : Prop :=
  ∃ a c, (wire.statement seed).decode attackOutput = some ⟨a, c⟩ ∧ c.steps ≤ depth ∧
    (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧
    ¬ ∃ ws, (wire.history seed a).decode extracted = some ws ∧
      (Extraction.history ws).Valid (a.lane seed).scheme (a.relation seed) c

open Classical in
/-- Count failures conditional on this seed and prover tape, over the extractor's private coins. -/
noncomputable def loss {aBits eBits : ℕ → ℕ} (event : List UInt8 → List Bool → List Bool → Prop) (A : Run aBits) (E : Run eBits)
    (seed : List UInt8) (r : Fin (aBits (seedBits seed).length) → Bool) : ℚ :=
  let x := extractorInput (seedBits seed) (List.ofFn r)
  let bad := Finset.univ.filter fun coins => event seed (A (seedBits seed) r) (E x coins)
  (bad.card : ℚ) / (2 ^ eBits x.length)

/-- Average over a uniform seed of n bytes, the adversary tape and the extractor tape. -/
noncomputable def advantage {aBits eBits : ℕ → ℕ} (n : ℕ)
    (event : List UInt8 → List Bool → List Bool → Prop) (A : Run aBits) (E : Run eBits) : ℚ :=
  (∑ z : Fin n → UInt8, (∑ r, loss event A E (List.ofFn z) r) /
    (2 ^ aBits (seedBits (List.ofFn z)).length)) / Fintype.card (Fin n → UInt8)

open Classical in
/-- Success probability of a seed-dependent attack producing one encoded piece of evidence. -/
noncomputable def evidenceChance {bits : ℕ → ℕ} (n : ℕ)
    (A : Run bits) (wins : List UInt8 → List Bool → Prop) : ℚ :=
  (∑ z : Fin n → UInt8, let seed := List.ofFn z
    let x := seedBits seed
    ((Finset.univ.filter fun r => wins seed (A x r)).card : ℚ) / (2 ^ bits x.length)) /
    Fintype.card (Fin n → UInt8)

def collisionWins (wire : Wire) (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ a x y, (wire.collision seed).decode output = some ⟨a, x, y⟩ ∧
    x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus ∧ x ≠ y ∧
    (a.lane seed).scheme.hash x = (a.lane seed).scheme.hash y

def solutionWins (wire : Wire) (seed : List UInt8) (output : List Bool) : Prop :=
  ∃ a b, (wire.solution seed).decode output = some ⟨a, b⟩ ∧ (a.relation seed).breaks b

/-- The iteration read from any valid fresh opening fits even after incrementing it. -/
theorem freshCounter (a : Application) (seed : List UInt8)
    {u : (a.lane seed).types.Fresh} {w : (a.lane seed).types.FreshWitness}
    (valid : (a.relation seed).fresh u w) :
    ((a.relation seed).read w).1.iteration + 1 < Params.v1Modulus := by
  let X := a.lane seed
  let lay := v1LaneLayout a.room seed a.block a.spans
  let z := pubZC X.lay X.dk.cs u.2 w
  have snd := laneFprime_v1_sound a.room seed a.block a.spans a.fits z
    (pubZC_zero X.lay X.dk.cs u.2 w) valid.2.2
  have read : lay.read z = lay.read (X.lay.decodeLaneC w) :=
    lay.read_priv _ _ fun c hc => by
      change X.dk.cs.isPub c = false at hc
      simp only [z, pubZC, hc, Bool.false_eq_true, ↓reduceIte]
  change (lay.read (X.lay.decodeLaneC w)).1.iteration + 1 < Params.v1Modulus
  rw [← read]
  exact snd.2.2.2

/-- A reverse-extraction step from a bounded pending counter with a valid fresh opening can
only produce collisions in the state-hash security game's domain. -/
theorem collisionCounters (a : Application) (seed : List UInt8) (i : ℕ)
    (z0 zi : (a.lane seed).types.State) (ws : List (a.lane seed).types.Witness)
    (c : FoldClaim (a.lane seed).types) (W : (a.lane seed).types.RunningWitness)
    (w : (a.lane seed).types.FreshWitness) (x y : HashInput (a.lane seed).types)
    (hi : i < Params.v1Modulus) (hw : (a.relation seed).fresh c.fresh w)
    (step : (Pending.fold i z0 zi ws c).advance (a.lane seed).scheme (a.relation seed)
      (.inl (W, w)) = .done (.collision x y)) :
    x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus := by
  simp only [Pending.advance] at step
  split at step
  · split at step <;> simp at step
  · cases step
    exact ⟨hi, freshCounter a seed hw⟩

/-- Reverse extraction from the clear decider, restricted to paths whose fold openings succeed. -/
inductive Reached (a : Application) (seed : List UInt8)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) :
    Pending (a.lane seed).types → Prop
  | start : Reached a seed c (Pending.start (a.lane seed).scheme (fun _ _ W => W) c)
  | advance {p o} : Reached a seed c p →
      (∀ i z0 zi ws f, p = .fold i z0 zi ws f → f.Extracted (a.relation seed) o) →
      Reached a seed c (p.advance (a.lane seed).scheme (a.relation seed) o)

def counterSafe {T : Types} : Pending T → Prop
  | .fold i _ _ _ _ => i < Params.v1Modulus
  | .done (.collision x y) => x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus
  | .done _ => True

theorem reachedCounterSafe (a : Application) (seed : List UInt8)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (depth : c.steps < Params.v1Modulus) {p : Pending (a.lane seed).types}
    (reached : Reached a seed c p) : counterSafe p := by
  induction reached with
  | start =>
    simp only [Pending.start]
    split
    · trivial
    · split
      · exact depth
      · trivial
  | @advance p o _ good ih =>
    cases p with
    | done e => exact ih
    | fold i z0 zi ws f =>
      have ho := good i z0 zi ws f rfl
      cases o with
      | inr b => trivial
      | inl pair =>
        rcases pair with ⟨W, w⟩
        have bound := freshCounter a seed ho.2
        simp only [Pending.advance]
        split
        · split
          · trivial
          · change ((a.relation seed).read w).1.iteration < Params.v1Modulus
            omega
        · exact ⟨ih, bound⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
