import K30RomSealRepackBinding
import NightstreamFPrime.Spec.Compression.Akita.Extract.GroupComplete

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open K30V29W29 (decode₁)
open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

theorem wideShape : (batch.shape 1).Bounded := by
  constructor
  · constructor <;> decide
  · decide
  · decide
  · decide
  · unfold PathFits
    exact ⟨by decide,by decide⟩

def FitsTable (x : SetupFold.Input) : Prop :=
  ∀ i, Encodable 8 1 ((batch.shape 1).pack x.table i)

theorem decoded (x : SetupFold.Input) (valid : FitsTable x) :
    (batch.shape 1).decode x.src = (batch.shape 1).pad x.table := by
  rw [← decode_embed_pack wideShape]
  funext i
  unfold Shape.decode
  split
  · rw [gadget_embed wideShape.digit]
    rename_i inside
    have eq := gadget_decompose_of_encodable (by constructor <;> decide) (valid ⟨_,inside⟩)
    exact congrArg (fun f => sequence f (i % (2048 * 1024))) eq
  · rfl

variable (s : V29W29.Supply) (x : SetupFold.Input)

def state (g : Fin 2) := commit (keys s g) (if g = 0 then V29W29.flat s else x.table)

theorem opens (valid : FitsTable x) (g : Fin 2) :
    (state s x g).2.Opens (keys s g) (state s x g).1
      (if g = 0 then V29W29.flat s else (batch.shape 1).pad x.table) := by
  fin_cases g
  · exact (registered s).opens
  · have h := commitSource_opens wideShape (keys s 1) x.src
    rw [decoded x valid] at h
    exact h

def challenges (a : Reply) : batch.Challenge :=
  fun g i => (decode₁ E g (Extract.view a (index ⟨g,i⟩))).getD 0

variable (β : ∀ g, Module.Basis (Fin (batch.planes g)) Zq E)
    (point : (g : Fin 2) → Point (batch.opening g) E) (weight : Fin 2 → E)

def Satisfies (a : Reply) : Prop :=
  let k := Batch.OpenKey.ofSetup s batch
  (Batch.honest (B := batch) β k point (challenges a) fun g => (state s x g).2).Satisfies β
    ((Batch.stateClaim β k (state s x) point weight).statement (keys s) k) (challenges a)

theorem satisfies (valid : FitsTable x) (a : Reply) (hit : keep s x a) :
    Satisfies s x β point weight a := by
  refine Batch.stateClaim_satisfies (B := batch) (state s x) point weight (challenges a)
    ?_ ?_ ?_ ?_ ?_ (fun g => ⟨_,opens s x valid g⟩) ?_
  · intro g; fin_cases g <;> constructor <;> decide
  · intro g; fin_cases g <;> decide
  · intro g; fin_cases g <;> constructor <;> decide
  · intro g; fin_cases g <;> decide
  · unfold PathFits
    exact ⟨by decide,by decide⟩
  · intro g
    fin_cases g
    · exact hit.2.1
    · exact hit.2.2

def Generated (h : Oracle Body) (test : Path E (Word Body) maxStages → Prop) : Prop :=
  ∃ n, search s x h = some n ∧
    let c := Pages.put x.cert 86 x.slots n
    let p := (transcript maxStages test).final (.done (stream (present x.targets c))) h
    ∃ a, p.reply 144 = some a ∧ a none ∈ workZeros (Replay.CodeSlot E) bits ∧
      (∀ g i, decode₁ E g (Extract.view a (index ⟨g,i⟩)) = some (challenges a g i)) ∧
      Satisfies s x β point weight a

theorem generated (valid : FitsTable x) (h : Oracle Body)
    (test : Path E (Word Body) maxStages → Prop) {n : Fin 4096}
    (found : search s x h = some n) : Generated s x β point weight h test := by
  obtain ⟨a,recd,hit⟩ := kept s x h found test
  refine ⟨n,found,a,recd,hit.1,?_,satisfies s x β point weight valid a hit⟩
  intro g i
  have ok : (decode₁ E g (Extract.view a (index ⟨g,i⟩))).isSome :=
    Replay.open_isSome K30Decoder.open256_fits rfl (by decide) _
  unfold challenges
  cases e : decode₁ E g (Extract.view a (index ⟨g,i⟩)) with
  | some v => rfl
  | none => rw [e] at ok; exact (Bool.false_ne_true ok).elim

theorem generation_bound (gen : Oracle Body → SetupFold.Input)
    (prior : ∀ h g : Oracle Body, (∀ k : Key Body, k.rest.length < 144 → h k = g k) → gen h = gen g)
    (valid : ∀ h, FitsTable (gen h))
    (test : Path E (Word Body) maxStages → Prop) :
    mass {h | ¬ Generated s (gen h) β point weight h test} < 1/2^180 := by
  refine lt_of_le_of_lt (mass_mono ?_) (bound s gen prior)
  intro h failed
  cases e : search s (gen h) h with
  | none => exact e
  | some n => exact (failed (generated s _ β point weight (valid h) h test e)).elim

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.wideShape
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.FitsTable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.decoded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.state
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.opens
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.challenges
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Satisfies
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.satisfies
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Generated
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.generated
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.generation_bound
