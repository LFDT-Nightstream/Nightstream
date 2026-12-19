import K30RomSealRepackStages

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open Fresh24.W24Link (Row)
open K30V29W29 hiding mass
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

def splitRow {a b : ℕ} (r : Row E a b 7 6) : Row E a b 6 7 :=
  ⟨r.pack,r.tail,Fin.init r.position,Fin.cons (r.position (Fin.last 6)) r.block,r.value⟩

theorem split_coords {a b : ℕ} (r : Row E a b 7 6) : (splitRow r).coords = r.coords := by
  simp only [Row.coords, splitRow, List.ofFn_cons]
  rw [List.ofFn_succ' r.position, List.concat_eq_append, List.append_assoc]
  rfl

def rows (m : Data) (g : Fin 2) : Readers.Packed E (batch.opening g) :=
  Batch.pairOf (F := fun j => Readers.Packed E (batch.opening j))
    (splitRow (m.row₁ 0)) (m.row₁ 1) g

theorem coords (m : Data) (g : Fin 2) : (rows m g).coords = (m.row₁ g).coords := by
  fin_cases g
  · exact split_coords (m.row₁ 0)
  · rfl

variable (s : Supply) (A : Fresh.Key)

def commits (w : Word Body) (g : Fin 2) : (batch.shape g).Payload :=
  Batch.pairOf (F := fun j => (batch.shape j).Payload)
    (registry (supply .v29w29 s)).1 w.opening.commit₁ g

def setupClaim (w : Word Body) : batch.Claim E :=
  let m := w.opening
  ⟨commits s w,m.opening₁,fun g => (rows m g).segment (batch.opening g),
    m.weight₁,∑ g, m.weight₁ g * (rows m g).value⟩

def coefficientClaim (w : Word Body) : Claim coefficient.opening E :=
  let f := w.opening.fold 0
  let r : Readers.Packed E coefficient.opening := f.row
  ⟨f.payload,f.opening,r.segment coefficient.opening,r.value⟩

def first :=
  let u := supply .v29w29 s
  let o := Registered.tower s A
  Tier.pinned (liftBatch (B := batch) o.β₁ (keys u) (Batch.OpenKey.ofSetup u batch)
    (setupClaim s) vars₁ sizes.2.2.2.1 8 quotientDigits sizes.2.2.2.2.1 batch₁
    sizes.2.2.2.2.2.1 index (decode₁ E) (track A reader).read mass₁ 144)
    (Batch.Pinned 0 (registry u).1 o.flat)
    (fun ω _ => Batch.pinBreak (keys u) (Batch.OpenKey.ofSetup u batch) _ 0 (registry u).2 ω)

def second :=
  let u := supply .v29w29 s
  let o := Registered.tower s A
  Tier.tensored (liftFold (O := coefficient.opening) (fold := coefficient.fold) o.β₂ (Lift.key u) (Lift.openKey u)
    coefficientClaim coefficient.vars (by decide) quotientDigits (by decide)
    coefficient.batch (by decide) Lift.index Coefficient.decode (track A reader).read 51 200)
    coefficient.tail

def tier₃ :=
  let o := Registered.tower s A
  Tier.tensored (committedTraceSq (fold := level₃.fold) o.key₃ o.openKey₃ o.claim₃ level₃.vars
    (And.left level₃_sized) level₃.batch (And.left (And.right level₃_sized)) o.block₃ (Replay.CodeSlot.kept128 : Replay.CodeSlot E → Option (Rq level₃.shape.innerDegree)) (track A reader).read
    31 norm₃.operator norm₃.limit 272) level₃.tail

def tier₄ :=
  let o := Registered.tower s A
  Tier.tensored (committedTraceSq (fold := level₄.fold) o.key₄ o.openKey₄ o.claim₄ level₄.vars
    (And.left level₄_sized) level₄.batch (And.left (And.right level₄_sized)) o.block₄ (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₄.shape.innerDegree)) (track A reader).read
    53 norm₄.operator norm₄.limit 357) level₄.tail

def tier₅ :=
  let o := Registered.tower s A
  Tier.tensored (committedTraceSq (fold := level₅.fold) o.key₅ o.openKey₅ o.claim₅ level₅.vars
    (And.left level₅_sized) level₅.batch (And.left (And.right level₅_sized)) o.block₅ (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₅.shape.innerDegree)) (track A reader).read
    53 norm₅.operator norm₅.limit 438) level₅.tail

def tier₆ :=
  let o := Registered.tower s A
  Tier.tensored (committedTraceSq (fold := level₆.fold) o.key₆ o.openKey₆ o.claim₆ level₆.vars
    (And.left level₆_sized) level₆.batch (And.left (And.right level₆_sized)) o.block₆ (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₆.shape.innerDegree)) (track A reader).read
    53 norm₆.operator norm₆.limit 532) level₆.tail
def links :=
  let o := Registered.tower s A
  TraceFrom3.offLinks (weight₃ := 31) (weight₄ := 53)
    (weight₅ := 53) (weight₆ := 53) (route₃ := Route.euclidean norm₃.operator norm₃.limit)
    (route₄ := Route.euclidean norm₄.operator norm₄.limit)
    (route₅ := Route.euclidean norm₅.operator norm₅.limit)
    (route₆ := Route.euclidean norm₆.operator norm₆.limit)
    (Registered.first s A) (first s A) (second s A) (tier₃ s A) (tier₄ s A)
    (tier₅ s A) (tier₆ s A) o.terminal 57 (track A reader).read o.commit o.value o.place
    (commits s) o.values o.places (registry (supply .v29w29 s)).1 o.commit₁
    (fun w => (w.opening.fold 0).payload) o.commit₃ quarter₃ quarter₄ quarter₅ quarter₆ quarter₇
    o.commit₄ o.commit₅ o.commit₆ o.stateOf

def accept (p : Path E (Word Body) maxStages) : Prop :=
  let o := Registered.tower s A
  let t := track A reader
  links s A p ∧ t.Ran o.commit o.value o.place p ∧
    t.bound (p.take 0) 0 = schedule.registeredKey (supply .v29w29 s) t.layer.key

def checked (h : Oracle Body) (proof : Proof Body) : Prop :=
  accept s A ((transcript maxStages (accept s A)).final (.done (stream proof)) h)

theorem terminal (p : Path E (Word Body) maxStages) (ok : accept s A p) :
    (Registered.tower s A).terminal.Passed p :=
  ok.1.2.2.2.2.2.2.2.2.2

theorem schedule_times :
    (Registered.first s A).finish = 143 ∧ (first s A).start = 144 ∧
    (first s A).finish = (second s A).start ∧ (second s A).finish = (tier₃ s A).start ∧
    (tier₃ s A).finish = (tier₄ s A).start ∧ (tier₄ s A).finish = (tier₅ s A).start ∧
    (tier₅ s A).finish = (tier₆ s A).start ∧
    (tier₆ s A).finish = (Registered.tower s A).terminal.start ∧
    (Registered.tower s A).terminal.start = 626 := by
  exact ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩

theorem setup_pinned (w : Word Body) :
    (setupClaim s w).payload 0 = (registry (supply .v29w29 s)).1 := rfl

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.splitRow
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.split_coords
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.rows
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.coords
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.commits
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.setupClaim
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.coefficientClaim
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.first
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.second
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.tier₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.tier₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.tier₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.tier₆
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.links
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.accept
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.checked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.terminal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.schedule_times
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Packet.setup_pinned
