import K30Layer
import K30PacketBound
import K30PacketRequests

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane
open ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
open ProtogaLattice.Exec.IVC.AdaptiveFoldGame (V1Lane)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30Schedule (Registered)
open Bundle.Application (probability)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
local instance fieldAlgebra : Algebra Zq E := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) E)
local instance quadratic : Degree2 E := Fresh24.challengeDegreeTwo

noncomputable section

structure Manifest {e k : ℕ} (X : Fin k → V1Lane e) (r : Registered) where
  setup : CompressSetup (ℓ₀ := 6) X
  steps : Fin k → ℕ
  link : StateLinks (ℓ₀ := 6) X
  selected : Layout.Selected r steps
  legal : ∀ i, 0 < steps i ∧ steps i ≤ 64
  enough : PrefixGame.Enough setup steps
  witness : (setup.argParams steps).witnessVars = r.wVars
  inverse : (setup.argParams steps).spanVars + (setup.vf steps).columnVars +
    (setup.vf steps).zeros = r.vVars
  rounds : (setup.argParams steps).laneVars + (setup.argParams steps).keyBlockVars = 25
  padded : ∀ i ≥ 2^30, Split.registered (setup.argParams steps) i = 0

variable {e k : ℕ} {X : Fin k → V1Lane e} {r : Registered}

def manifest (h8 : 4+4 < 2^e) (seed : List UInt8)
    (B : Fin k → Circuit.Block Params.v1Modulus 4) (spans : Fin k → List Span)
    (steps : Fin k → ℕ) (link : StateLinks (v1Runs h8 seed B spans))
    (legal : ∀ i, 0 < steps i ∧ steps i ≤ 64) (selected : Layout.Selected r steps) :
    Manifest (v1Runs h8 seed B spans) r where
  setup := Layout.setup h8 seed B spans
  steps := steps
  link := link
  selected := selected
  legal := legal
  enough := ⟨Layout.premises h8 seed B spans (selected.size legal).2, legal, rfl,
    selected.claims h8 seed B spans, selected.span h8 seed B spans, rfl⟩
  witness := selected.witness h8 seed B spans
  inverse := selected.table h8 seed B spans
  rounds := rfl
  padded := Layout.keyTable_zero h8 seed B spans steps

structure Format (X : Fin k → V1Lane e) (r : Registered) (Wire : Type) where
  names : Wire → Runs (ℓ₀ := 6) X
  payload : (g : Fin 3) → Wire → (r.root.shape g).Payload
  read : Reader Wire
  tower : Tower r E Wire maxStages

namespace Format
variable {Wire : Type} (f : Format X r Wire) (m : Manifest X r)

def track : Track r.root Wire Coord Slot E (PrefixGame.Middle m.setup m.steps) maxStages where
  layer := PrefixGame.layer m.setup m.steps m.link f.names
  read := f.read
  bound p g := f.payload g (p.wire (if g = 2 then 27*k+1 else 0))

theorem commitment_times (p : Path E Wire maxStages) (g : Fin 3) :
    (f.track m).bound p g =
      f.payload g (p.wire (if g = 2 then (f.track m).front.finish else 0)) := by
  have eq : (f.track m).front.finish = 27*k+1 := by
    simp only [track, Track.front, Segment.finish, PrefixGame.layer, List.length_replicate, zero_add]
  rw [eq]
  rfl

theorem prefix_length : (f.track m).root ≤ 922 := by
  have fit := (m.selected.size m.legal).2
  have width : r.wVars ≤ 30 := by cases r <;> decide
  rw [Track.root_eq]
  change 27*k+1 + ((m.setup.argParams m.steps).witnessVars +
    ((m.setup.argParams m.steps).laneVars + (m.setup.argParams m.steps).keyBlockVars) + 2) ≤ 922
  rw [m.witness, m.rounds]
  omega

def packet : Packet r E Wire (PrefixGame.Middle m.setup m.steps) maxStages where
  track := f.track m
  tower := f.tower
  sized := by
    refine ⟨PrefixGame.sound _ _ m.enough, ?_, (f.prefix_length m).trans (by decide)⟩
    intro p g ne
    simp only [track, ne, ite_false, Prefix.wire_take le_rfl]
  padded := m.padded
  length := f.prefix_length m
  room := (Nat.add_le_add (f.prefix_length m) (stages_le r)).trans (by decide)

variable (s : Supply) (p : Packet.Prover Wire E maxStages)

def slice (runs : Runs (ℓ₀ := 6) X) (W : Table) (j : Fin k) : (X j).types.FreshWitness :=
  sliceWitnessC (q := Params.v1Modulus) (lv := 6) (ℓ₁ := 19) W
    ((m.setup.layout (stepsOf runs)).witness (claimIndex (stepsOf runs) (j, false) (mem_fresh _ j)))

noncomputable def witnesses (coin : Packet.Coins Wire E maxStages retries) (j : Fin k) :
    (X j).types.FreshWitness :=
  slice m (f.names (p.run coin.1 0)) ((f.packet m).recover s p coin) j

def Failed (coin : Packet.Coins Wire E maxStages retries) : Prop :=
  (f.packet m).Accepted s (p.run coin.1) coin.1 ∧
    ¬ ∀ j, FreshOK (ℓ₀ := 6) (X j) (f.names (p.run coin.1 0) j).fresh (f.witnesses m s p coin j)

theorem clear (coin : Packet.Coins Wire E maxStages retries) (ok : (f.packet m).Good s p coin) :
    ∀ j, FreshOK (ℓ₀ := 6) (X j) (f.names (p.run coin.1 0) j).fresh (f.witnesses m s p coin j) := by
  unfold Packet.Good at ok
  simp only [packet, track, PrefixGame.layer, PrefixGame.clear] at ok
  obtain ⟨fresh, st, h⟩ := ok
  exact fun j => (h j).2.2

theorem bound [Finite Wire] {q : ℕ} (bounded : p.QueryBound q) (limit : q ≤ queries) :
    probability (f.Failed m s p) ≤ 1 / 2 ^ 20 + probability ((f.packet m).Hit s p) := by
  refine le_trans ?_ ((f.packet m).failure_le s p bounded limit)
  refine Finset.expect_le_expect fun coin _ => ?_
  split
  · rename_i miss
    have bad : (f.packet m).Failed s p coin := ⟨miss.1, fun ok => miss.2 (f.clear m s p coin ok)⟩
    rw [ite_eq_left bad]
  · split <;> norm_num

end Format
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Format.commitment_times
#audit_axioms ProtogaLattice.Akita.K30.Format.prefix_length
#audit_axioms ProtogaLattice.Akita.K30.Format.clear
#audit_axioms ProtogaLattice.Akita.K30.Format.bound
