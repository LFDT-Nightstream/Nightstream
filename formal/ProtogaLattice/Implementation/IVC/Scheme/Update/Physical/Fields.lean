import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.FreshRead
import ProtogaLattice.Implementation.Machines.Bits.Program

/-!
# Bounded field extraction for the physical pending-stage update
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalUpdateFields

open Protocols.IVC Circuit PhysicalTapeUpdate PhysicalChildFanout

attribute [local instance] fact_nonSquare_v1

structure Old (T : Types) where
  z0 : T.State
  zi : T.State
  running : T.Running

def oldFields {T : Types} (z0 zi : T.State) (c : FoldClaim T) : Old T :=
  ⟨z0, zi, c.running⟩

/-- `expected` uses the fresh counter so that `sameFields` compares only the bounded
components. To obtain the collision preimage, replace that counter by the parent counter. -/
structure Opened (T : Types) where
  expected : HashInput T
  next : HashInput T
  sameFields : Bool
  iteration : ℕ
  zi : T.State
  witness : T.Witness
  predecessor : FoldClaim T

abbrev Input (T : Types) := Old T × (T.RunningWitness × T.FreshWitness ⊕ T.Break)

noncomputable def shape (a : Application) (seed : List UInt8)
    (input : Input (a.lane seed).types) :
    Opened (a.lane seed).types ⊕ (a.lane seed).types.Break :=
  let old := input.1
  match PhysicalFreshRead.read a seed input.2 with
  | .inr b => .inr b
  | .inl r =>
    let expected := ⟨(a.scheme seed).key, r.next.iteration, old.z0, old.zi, old.running⟩
    letI := (a.scheme seed).decEq
    .inl ⟨expected, r.next, decide (r.next = expected), r.iteration, r.zi, r.witness,
      ⟨r.iteration - 1, r.prior.running, r.prior.fresh, r.prior.proof, old.running,
        r.prior.decider⟩⟩

def finish {T : Types} (counter : ℕ) (z0 : T.State) (history : List T.Witness) :
    Opened T ⊕ T.Break → Pending T
  | .inr b => .done (.broken b)
  | .inl r =>
    if r.sameFields = true ∧ counter = r.expected.iteration then
      if r.iteration = 0 then .done (.history (r.witness :: history))
      else .fold r.iteration z0 r.zi (r.witness :: history) r.predecessor
    else .done (.collision {r.expected with iteration := counter} r.next)

theorem advance_eq (a : Application) (seed : List UInt8) (counter : ℕ)
    (z0 zi : (a.lane seed).types.State) (history : List (a.lane seed).types.Witness)
    (c : FoldClaim (a.lane seed).types) (o : Opening (2^19)) :
    finish counter z0 history (shape a seed (oldFields z0 zi c, o)) =
      (.fold counter z0 zi history c : Pending (a.lane seed).types).advance
        (a.scheme seed) (a.relation seed) o := by
  let inst : DecidableEq (HashInput (a.lane seed).types) := (a.scheme seed).decEq
  rcases o with ⟨W,w⟩ | b
  · let next : HashInput (a.lane seed).types :=
      ((a.relation seed).read w).1.next ((a.relation seed).read w).2
    let expected : HashInput (a.lane seed).types :=
      ⟨(a.scheme seed).key, next.iteration, z0, zi, c.running⟩
    let old : HashInput (a.lane seed).types := {expected with iteration := counter}
    have eq : (next = expected ∧ counter = expected.iteration) ↔ next = old := by
      constructor
      · rintro ⟨h, hc⟩
        rw [h]
        simp only [old, hc]
      · intro h
        have hc : expected.iteration = counter := congrArg HashInput.iteration h
        exact ⟨by simpa [old, ← hc] using h, hc.symm⟩
    simp only [shape, oldFields, PhysicalFreshRead.read, finish, Pending.advance]
    change (if decide (next = expected) = true ∧ counter = expected.iteration then _ else _) =
      (if next = old then _ else _)
    simp only [decide_eq_true_eq, eq]
    rfl
  · rfl

def oldEncoding (a : Application) (seed : List UInt8) : Encoding (Old (a.lane seed).types) :=
  let acc := CanonicalStageWire.octets laneAccBytes (LaneAccCodec.parse (by decide : Params.v1Modulus ≤ 2^64))
    (LaneAccCodec.canonical (by decide))
  let state := CanonicalStageWire.state a seed
  CanonicalStageWire.transport (pairEncoding state (pairEncoding state acc))
    (fun x => (x.z0, x.zi, x.running)) (fun (z0, zi, running) => ⟨z0, zi, running⟩)
    (fun old => by cases old; rfl)

theorem old_encode (a : Application) (seed : List UInt8) (k : Old (a.lane seed).types) : (oldEncoding a seed).encode k =
    FoldProjectionMachine.frame ((CanonicalStageWire.state a seed).encode k.z0)
      (FoldProjectionMachine.frame ((CanonicalStageWire.state a seed).encode k.zi) (seedBits (laneAccBytes k.running))) := by
  simp only [oldEncoding,pairEncoding,CanonicalStageWire.transport,CanonicalStageWire.octets]
  rfl

def inputEncoding (a : Application) (seed : List UInt8) : Encoding (Input (a.lane seed).types) :=
  pairEncoding (oldEncoding a seed) openingEncoding

theorem inputEncoding_encode (a : Application) (seed : List UInt8) (i : Input (a.lane seed).types) :
    (inputEncoding a seed).encode i =
      FoldProjectionMachine.frame
        (FoldProjectionMachine.frame ((CanonicalStageWire.state a seed).encode i.1.z0)
          (FoldProjectionMachine.frame ((CanonicalStageWire.state a seed).encode i.1.zi)
            (seedBits (laneAccBytes i.1.running))))
        (openingEncoding.encode i.2) := by
  change FoldProjectionMachine.frame ((oldEncoding a seed).encode i.1) (openingEncoding.encode i.2) = _
  rw [old_encode]

private def bit : Encoding Bool :=
  CanonicalStageWire.transport CanonicalStageWire.nat Bool.toNat (· != 0) (fun b => by cases b <;> rfl)

def encoding (a : Application) (seed : List UInt8) :
    Encoding (Opened (a.lane seed).types ⊕ (a.lane seed).types.Break) :=
  let hash := CanonicalStageWire.hashInput a seed
  let fields := pairEncoding hash <| pairEncoding hash <| pairEncoding bit <|
    pairEncoding CanonicalStageWire.nat <| pairEncoding (CanonicalStageWire.state a seed) <|
    pairEncoding (CanonicalStageWire.witness a seed) (CanonicalStageWire.foldClaim a seed)
  CanonicalStageWire.sum
    (CanonicalStageWire.transport fields
      (fun r => (r.expected, r.next, r.sameFields, r.iteration, r.zi, r.witness, r.predecessor))
      (fun (expected, next, sameFields, iteration, zi, witness, predecessor) =>
        ⟨expected, next, sameFields, iteration, zi, witness, predecessor⟩)
      (fun r => by cases r; rfl)) (CanonicalStageWire.solution a seed)

def runningBits := 15824*8

def inputBits : ℕ :=
  let old := 2 * (4 * 8 * 8) + 1 + (2 * (4 * 8 * 8) + 1 + runningBits)
  2 * old + 1 + PhysicalFreshRead.inputBits

theorem state_length (a : Application) (seed : List UInt8) (z : (a.lane seed).types.State) :
    ((CanonicalStageWire.state a seed).encode z).length = 4 * 8 * 8 := by
  change (seedBits ((ClearProofCodec.coefficient (q := Params.v1Modulus) (by decide)).vector 4 |>.encode z)).length = _
  rw [seedBits_length]
  exact congrArg (· * 8) ((ClearProofCodec.coefficient (q := Params.v1Modulus) (by decide)).vector 4 |>.size z)

theorem frame_size (a b : List Bool) (m n : ℕ) (ha : a.length ≤ m) (hb : b.length ≤ n) :
    (FoldProjectionMachine.frame a b).length ≤ 2 * m + 1 + n := by
  rw [FramedMSIS.frame_length]
  omega

theorem input_bounded (a : Application) (seed : List UInt8) (i : Input (a.lane seed).types) :
    ((inputEncoding a seed).encode i).length ≤ inputBits := by
  have h : (seedBits (laneAccBytes i.1.running)).length = runningBits := by
    rw [seedBits_length,LaneCost.accumulator_size]
    rfl
  have openSize := PhysicalFreshRead.input_bounded i.2
  have inner := frame_size _ _ _ _ (state_length a seed i.1.zi).le h.le
  have middle := frame_size _ _ _ _ (state_length a seed i.1.z0).le inner
  have outer := frame_size _ _ _ _ middle openSize
  rw [inputEncoding_encode]
  exact outer

noncomputable def outputBits (a : Application) (seed : List UInt8) {β : Type}
    (out : Encoding β) (render : Opened (a.lane seed).types ⊕ (a.lane seed).types.Break → β) : ℕ :=
  Finset.univ.sup fun p : FiniteStageAdvance.Prefix inputBits =>
    (FiniteStageAdvance.tableFor (inputEncoding a seed) out (render ∘ shape a seed) p).length

noncomputable def profile (a : Application) (seed : List UInt8) {β : Type}
    (out : Encoding β) (render : Opened (a.lane seed).types ⊕ (a.lane seed).types.Break → β) : MachineProfile :=
  FiniteStageAdvance.boundedProfile inputBits (outputBits a seed out render)

/-- Render the bounded update fields on the selected output wire. The lookup charges
the maximum encoded output over its bounded keys and runs in input length plus one. -/
theorem machine (a : Application) (seed : List UInt8) {β : Type}
    (out : Encoding β) (render : Opened (a.lane seed).types ⊕ (a.lane seed).types.Break → β) :
    Nonempty (AffineMachine (profile a seed out render).control 1 1 (inputEncoding a seed) out
      (render ∘ shape a seed)) := by
  apply AffineMachine.of_realizes
    (FiniteStageAdvance.realizes_with_bounds _ _ _ inputBits (outputBits a seed out render)
      (input_bounded a seed) ?_)
  · intro n
    simp [FiniteStageAdvance.boundedProfile]
  · intro x
    let key : FiniteStageAdvance.Prefix inputBits := ⟨(inputEncoding a seed).encode x, input_bounded a seed x⟩
    have h := Finset.le_sup (f := fun p : FiniteStageAdvance.Prefix inputBits =>
      (FiniteStageAdvance.tableFor (inputEncoding a seed) out (render ∘ shape a seed) p).length)
      (Finset.mem_univ key)
    simpa only [outputBits, FiniteStageAdvance.tableFor, key,
      ((inputEncoding a seed).canonical _ x).mpr rfl, Option.map_some, Function.comp_apply,
      Option.getD_some] using h

open PhysicalBitProgram (raw Program)

noncomputable def rawTable (a : Application) (seed : List UInt8)
    (render : Opened (a.lane seed).types ⊕ (a.lane seed).types.Break → List Bool)
    (bits : List Bool) : List Bool :=
  FiniteStageAdvance.tableFor (inputEncoding a seed) raw (render ∘ shape a seed)
    (FiniteStageAdvance.take inputBits bits)

theorem rawTable_encoded (a : Application) (seed : List UInt8)
    (render : Opened (a.lane seed).types ⊕ (a.lane seed).types.Break → List Bool)
    (x : Input (a.lane seed).types) :
    rawTable a seed render ((inputEncoding a seed).encode x) = render (shape a seed x) := by
  simp only [rawTable, FiniteStageAdvance.tableFor, FiniteStageAdvance.take,
    List.take_of_length_le (input_bounded a seed x), ((inputEncoding a seed).canonical _ x).mpr rfl,
    Option.map_some, Function.comp_apply, Option.getD_some, raw, id_eq]

theorem rawLookupMachine {n m : ℕ} (table : FiniteStageAdvance.Prefix n → List Bool)
    (bound : ∀ p, (table p).length ≤ m) :
    Nonempty (AffineMachine (FiniteStageAdvance.boundedProfile n m).control 1 1 raw raw
      (fun bits => table (FiniteStageAdvance.take n bits))) := by
  obtain ⟨tape, cert, cost⟩ := FiniteStageAdvance.table_admitted table
  apply AffineMachine.of_realizes
  · exact ⟨_, ⟨tape, cert, cost.trans (FiniteStageAdvance.control_bound table _ bound)⟩,
      fun _ => rfl⟩
  · intro n
    simp [FiniteStageAdvance.boundedProfile]

/-- The bounded table realizes the raw renderer on every input, including keys outside
the typed encoding. On canonical input its output is specified by `rawTable_encoded`. -/
theorem rawMachine (a : Application) (seed : List UInt8)
    (render : Opened (a.lane seed).types ⊕ (a.lane seed).types.Break → List Bool) :
    Nonempty (AffineMachine (profile a seed raw render).control 1 1 raw raw
      (rawTable a seed render)) := by
  let table := FiniteStageAdvance.tableFor (inputEncoding a seed) raw (render ∘ shape a seed)
    (n := inputBits)
  have bound (p : FiniteStageAdvance.Prefix inputBits) : (table p).length ≤ outputBits a seed raw render :=
    Finset.le_sup (f := fun key => (table key).length) (Finset.mem_univ p)
  exact rawLookupMachine table bound

theorem rawProgram (a : Application) (seed : List UInt8)
    (render : Opened (a.lane seed).types ⊕ (a.lane seed).types.Break → List Bool) :
    Program raw raw (rawTable a seed render) :=
  ⟨_, _, _, rawMachine a seed render⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalUpdateFields
