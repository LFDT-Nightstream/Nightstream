import K30RomSealRepackSearch
import K30RomSealProfile

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open Fresh24.W24Link (Row)
open K30V29W29 hiding mass
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (s : Supply) (A : Fresh.Key) (p : Path E (Word Body) maxStages) (m : Data)

structure Frames : Prop where
  length : 626 ≤ p.rest.length
  released : ∀ k : ℕ, k ≤ 627 → (p.wire k).opening = Wire.visible m (108+k)

theorem frames (x : Last.Input) (n : Fin 4096) (h : Oracle Body) :
    Frames (Last.recordedPath s A x n h)
      (Last.result s x.targets x.cert x.table x.slot n h).opening := by
  refine ⟨?_,Last.visible s A x.targets x.cert x.table x.slot n h⟩
  have hit := Last.sampled s A x.targets x.cert x.table x.slot n h
  unfold Last.recordedPath
  by_contra! short
  simp [Prefix.reply,List.getElem?_eq_none short.le] at hit

variable (a : Frames p m)
include a
local notation "towerAt" => Registered.tower s A

theorem bound :
    (towerAt).commit (p.wire (track A reader).root) =
      (track A reader).bound (p.take (track A reader).front.finish) := by
  rw [start]
  funext g
  change (p.wire 57).opening.commit g =
    ((p.take _).wire (if g = 2 then 1 else 0)).opening.commit g
  rw [Prefix.wire_take (by change _ ≤ 1; fin_cases g <;> decide),a.released 57 (by decide),
    a.released _ (by fin_cases g <;> decide)]
  fin_cases g <;> rfl

theorem pinned :
    (track A reader).bound (p.take 0) 0 = m.commit 0 := by
  change ((p.take 0).wire 0).opening.commit 0 = _
  rw [Prefix.wire_take (level := 0) le_rfl p,a.released _ (by decide)]
  rfl

theorem carry₀ (dec : (Registered.first s A).Decodes p)
    (h : (Registered.first s A).game (fun _ => 0) p = .pure (some (((m.row₁ 1).coords,(m.row₁ 1).value),((m.row₁ 0).coords,(m.row₁ 0).value)))) :
    (Registered.first s A).Offloaded (Packet.commits s) (towerAt).values (towerAt).places (registry (supply .v29w29 s)).1 (towerAt).commit₁ p := by
  have le : 143 ≤ p.rest.length := le_trans (by decide) a.length
  refine ⟨le,dec,(m.row₁ 1).coords,(m.row₁ 1).value,(m.row₁ 0).coords,(m.row₁ 0).value,h,?_,?_,rfl,?_⟩
  · change (fun g => (((p.wire 143).opening).row₁ g).coords) = _
    rw [a.released _ (by decide)]
    funext g; fin_cases g <;> rfl
  · change (fun g => (((p.wire 143).opening).row₁ g).value) = _
    rw [a.released _ (by decide)]
    funext g; fin_cases g <;> rfl
  · change ((p.wire 143).opening).commit₁ = ((p.wire 59).opening).commit₁
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₁ (dec : (Packet.first s A).Decodes p)
    (h : (Packet.first s A).game (fun _ => 0) p = .pure (some (Row.result (m.fold 0).row))) :
    (Packet.first s A).Linked (Packet.second s A) (fun w => (w.opening.fold 0).payload) p := by
  have le : 200 ≤ p.rest.length := le_trans (by decide) a.length
  let r : Readers.Packed E coefficient.opening := (m.fold 0).row
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,List.ofFn r.tail,r.value,h,
    ?_,?_,?_,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change (((p.wire 200).opening).fold 0).payload = (((p.wire 145).opening).fold 0).payload
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl
  · change (Fresh24.W24Link.Row.segment (((p.wire 200).opening).fold 0).row coefficient.opening) = _
    rw [a.released _ (by decide)]
    rfl
  · change Fresh24.W24Link.Row.value (a := 1) (b := 6) (c := 11) (d := 7)
      (((p.wire 200).opening).fold 0).row = _
    rw [a.released _ (by decide)]
    rfl

theorem carry₂ (dec : (Packet.second s A).Decodes p)
    (h : (Packet.second s A).game (fun _ => 0) p = .pure (some (Row.tensor (m.fold 1).row.1 (m.fold 1).row.2))) :
    (Packet.second s A).TraceLinked (Packet.tier₃ s A) quarter₃ (towerAt).commit₃ p := by
  have le : 272 ≤ p.rest.length := le_trans (by decide) a.length
  let pair : Readers.Tensor E level₃.shape × E := (m.fold 1).row
  let r := pair.1
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,pair.2,r.value,
    (m.fold 1).opening,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change Readers.Fold.claim (Readers.quarters .v29w29 1) (((p.wire 272).opening).fold 1) =
      TraceClaim.ofPoint quarter₃ (((p.wire 201).opening).fold 1).payload (m.fold 1).opening
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) pair.2 r.value
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₃ (dec : (Packet.tier₃ s A).Decodes p)
    (h : (Packet.tier₃ s A).game (fun _ => 0) p = .pure (some (Row.tensor (m.fold 2).row.1 (m.fold 2).row.2))) :
    (Packet.tier₃ s A).TraceLinked (Packet.tier₄ s A) quarter₄ (towerAt).commit₄ p := by
  have le : 357 ≤ p.rest.length := le_trans (by decide) a.length
  let pair : Readers.Tensor E level₄.shape × E := (m.fold 2).row
  let r := pair.1
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,pair.2,r.value,
    (m.fold 2).opening,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change Readers.Fold.claim (Readers.quarters .v29w29 2) (((p.wire 357).opening).fold 2) =
      TraceClaim.ofPoint quarter₄ (((p.wire 273).opening).fold 2).payload (m.fold 2).opening
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) pair.2 r.value
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₄ (dec : (Packet.tier₄ s A).Decodes p)
    (h : (Packet.tier₄ s A).game (fun _ => 0) p = .pure (some (Row.tensor (m.fold 3).row.1 (m.fold 3).row.2))) :
    (Packet.tier₄ s A).TraceLinked (Packet.tier₅ s A) quarter₅ (towerAt).commit₅ p := by
  have le : 438 ≤ p.rest.length := le_trans (by decide) a.length
  let pair : Readers.Tensor E level₅.shape × E := (m.fold 3).row
  let r := pair.1
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,pair.2,r.value,
    (m.fold 3).opening,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change Readers.Fold.claim (Readers.quarters .v29w29 3) (((p.wire 438).opening).fold 3) =
      TraceClaim.ofPoint quarter₅ (((p.wire 358).opening).fold 3).payload (m.fold 3).opening
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) pair.2 r.value
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

theorem carry₅ (dec : (Packet.tier₅ s A).Decodes p)
    (h : (Packet.tier₅ s A).game (fun _ => 0) p = .pure (some (Row.tensor (m.fold 4).row.1 (m.fold 4).row.2))) :
    (Packet.tier₅ s A).TraceLinked (Packet.tier₆ s A) quarter₆ (towerAt).commit₆ p := by
  have le : 532 ≤ p.rest.length := le_trans (by decide) a.length
  let pair : Readers.Tensor E level₆.shape × E := (m.fold 4).row
  let r := pair.1
  refine ⟨le,dec,List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,pair.2,r.value,
    (m.fold 4).opening,h,?_,?_,?_,?_⟩
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · rw [List.length_ofFn]; decide
  · change Readers.Fold.claim (Readers.quarters .v29w29 4) (((p.wire 532).opening).fold 4) =
      TraceClaim.ofPoint quarter₆ (((p.wire 439).opening).fold 4).payload (m.fold 4).opening
        (List.ofFn r.block) (List.ofFn r.position) (List.ofFn r.pack) pair.2 r.value
    rw [a.released _ (by decide),a.released _ (by decide)]
    rfl

omit a in
def SetupLinked (x : Path E (Word Body) maxStages) : Prop :=
  let o := Registered.tower s A
  RootLinked (Packet.first s A) 143 (Packet.commits s) o.values o.places
    ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 143
      (track A reader).read o.values o.places).weights x) x

omit a in
theorem setup_of_reply (x : Path E (Word Body) maxStages) (m : Data) (r : Reply)
    (recd : x.reply 143 = some r)
    (work : r none ∈ workZeros (Replay.CodeSlot E) 2)
    (matched : m.weight₁ = sample (Coord → Replay.CodeSlot E) (Fin 2 → E) (Extract.view r))
    (rel : ∀ k : ℕ, k ≤ 627 → (x.wire k).opening = Wire.visible m (108+k)) :
    SetupLinked s A x := by
  let o := Registered.tower s A
  have weight : (claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 143
      (track A reader).read o.values o.places).weights x = m.weight₁ := by
    unfold Root.weights
    simp only [claimsRoot,recd,Option.map_some,Option.getD_some]
    exact matched.symm
  unfold SetupLinked
  dsimp only
  rw [weight]
  refine ⟨?_,?_,?_,?_,_,recd,?_⟩
  · change (Packet.setupClaim s (x.wire 144)).payload = Packet.commits s (x.wire 143)
    unfold Packet.setupClaim Packet.commits
    rw [rel _ (by decide), rel _ (by decide)]
    rfl
  · change (Packet.setupClaim s (x.wire 144)).weight = m.weight₁
    unfold Packet.setupClaim
    rw [rel _ (by decide)]
    rfl
  · change (Packet.setupClaim s (x.wire 144)).value =
      ∑ g, m.weight₁ g * ((x.wire 143).opening.row₁ g).value
    unfold Packet.setupClaim
    rw [rel _ (by decide), rel _ (by decide)]
    change (∑ g, m.weight₁ g * (Packet.rows m g).value) = _
    apply Finset.sum_congr rfl
    intro i _
    fin_cases i <;> rfl
  · intro g
    let r := Packet.rows m g
    refine ⟨List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,List.ofFn r.tail,?_,?_,?_,?_,?_,?_⟩
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · change (Packet.setupClaim s (x.wire 144)).point g = _
      unfold Packet.setupClaim
      rw [rel _ (by decide)]
      fin_cases g <;> rfl
    · change ((x.wire 143).opening.row₁ g).coords = _
      rw [rel _ (by decide)]
      exact (Packet.coords m g).symm
  · rw [SetupFold.batch_bits]
    exact work


omit a in
def Work (atStage bits count : ℕ) (charges : List ℕ) : Prop :=
  (∃ r, p.reply atStage = some r ∧ r none ∈ workZeros (Replay.CodeSlot E) bits) ∧
    ∀ i < count, ∀ r, p.reply (atStage + 1 + i) = some r →
      r none ∈ workZeros (Replay.CodeSlot E) (charges.getD i 0)

omit a in
structure Rounds : Prop where
  root : ∃ r, p.reply 57 = some r ∧ r none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 3) ∧
    m.weight = Restart.weights r
  setup : ∃ r, p.reply 143 = some r ∧ r none ∈ workZeros (Replay.CodeSlot E) 2 ∧
    m.weight₁ = sample (Coord → Replay.CodeSlot E) (Fin 2 → E) (Extract.view r)
  key : m.commit 0 = schedule.registeredKey (supply .v29w29 s) (track A reader).layer.key
  front : ∃ mid, (track A reader).front.game 0 p = .pure (some mid)
  back : (track A reader).back.game (fun _ _ => 0) p =
    .pure (some (fun g => ((m.row g).coords,(m.row g).value)))
  work₀ : let t := Registered.first s A
          Work p t.start t.foldBits t.costs.length t.bits
  work₁ : let t := Packet.first s A
          Work p t.start t.foldBits t.costs.length t.bits
  work₂ : let t := Packet.second s A
          Work p t.start t.foldBits t.costs.length t.bits
  work₃ : let t := Packet.tier₃ s A
          Work p t.start t.foldBits t.costs.length t.bits
  work₄ : let t := Packet.tier₄ s A
          Work p t.start t.foldBits t.costs.length t.bits
  work₅ : let t := Packet.tier₅ s A
          Work p t.start t.foldBits t.costs.length t.bits
  work₆ : let t := Packet.tier₆ s A
          Work p t.start t.foldBits t.costs.length t.bits
  game₀ : (Registered.first s A).game (fun _ => 0) p = .pure
    (some (((m.row₁ 1).coords,(m.row₁ 1).value),((m.row₁ 0).coords,(m.row₁ 0).value)))
  game₁ : (Packet.first s A).game (fun _ => 0) p = .pure (some (Row.result (m.fold 0).row))
  game₂ : (Packet.second s A).game (fun _ => 0) p =
    .pure (some (Row.tensor (m.fold 1).row.1 (m.fold 1).row.2))
  game₃ : (Packet.tier₃ s A).game (fun _ => 0) p =
    .pure (some (Row.tensor (m.fold 2).row.1 (m.fold 2).row.2))
  game₄ : (Packet.tier₄ s A).game (fun _ => 0) p =
    .pure (some (Row.tensor (m.fold 3).row.1 (m.fold 3).row.2))
  game₅ : (Packet.tier₅ s A).game (fun _ => 0) p =
    .pure (some (Row.tensor (m.fold 4).row.1 (m.fold 4).row.2))
  game₆ : (Packet.tier₆ s A).game (fun _ => 0) p = .pure (some (m.last.tensor m.scale))

omit a in
theorem decoded (ok : Rounds s A p m) (kept : Key20.Kept) :
    (Registered.first s A).Decodes p ∧
    (Packet.first s A).Decodes p ∧
    (Packet.second s A).Decodes p ∧
    (Packet.tier₃ s A).Decodes p ∧
    (Packet.tier₄ s A).Decodes p ∧
    (Packet.tier₅ s A).Decodes p ∧
    (Packet.tier₆ s A).Decodes p := by
  refine ⟨?_,?_,?_,?_,?_,?_,?_⟩
  · obtain ⟨⟨r,read,hit⟩,rounds⟩ := ok.work₀
    refine ⟨⟨r,read,hit,fun b => ?_⟩,rounds,nonce_bound (p.wire 58).body⟩
    exact Replay.open_isSome Key20.open128_fits rfl (by decide) _
  · obtain ⟨⟨r,read,hit⟩,rounds⟩ := ok.work₁
    refine ⟨⟨r,read,hit,fun b => ?_⟩,rounds,nonce_bound (p.wire 144).body⟩
    exact Replay.open_isSome K30Decoder.open256_fits rfl (by decide) _
  · obtain ⟨⟨r,read,hit⟩,rounds⟩ := ok.work₂
    refine ⟨⟨r,read,hit,fun b => ?_⟩,rounds,nonce_bound (p.wire 200).body⟩
    exact Replay.open_isSome Key20.open64_fits rfl (by decide) _
  · obtain ⟨⟨r,read,hit⟩,rounds⟩ := ok.work₃
    refine ⟨⟨r,read,hit,fun b => ?_⟩,rounds,nonce_bound (p.wire 272).body⟩
    exact Replay.kept128_isSome kept _
  · obtain ⟨⟨r,read,hit⟩,rounds⟩ := ok.work₄
    refine ⟨⟨r,read,hit,fun b => ?_⟩,rounds,nonce_bound (p.wire 357).body⟩
    exact Replay.kept64_isSome kept _
  · obtain ⟨⟨r,read,hit⟩,rounds⟩ := ok.work₅
    refine ⟨⟨r,read,hit,fun b => ?_⟩,rounds,nonce_bound (p.wire 438).body⟩
    exact Replay.kept64_isSome kept _
  · obtain ⟨⟨r,read,hit⟩,rounds⟩ := ok.work₆
    refine ⟨⟨r,read,hit,fun b => ?_⟩,rounds,nonce_bound (p.wire 532).body⟩
    exact Replay.kept64_isSome kept _

theorem ran (ok : Rounds s A p m) :
    (track A reader).Ran (towerAt).commit (towerAt).value (towerAt).place p := by
  refine ⟨ok.front,bound s A p m a,_,ok.back,?_,?_⟩
  · rw [start]
    change (fun g => ((p.wire 57).opening.row g).coords) = _
    rw [a.released 57 (by decide)]
    rfl
  · rw [start]
    change (fun g => ((p.wire 57).opening.row g).value) = _
    rw [a.released 57 (by decide)]
    rfl

theorem collect (ok : Rounds s A p m) (kept : Key20.Kept)
    (last : Terminal.Linked (Packet.tier₆ s A) (towerAt).terminal quarter₇ (towerAt).stateOf p) :
    Last.upstream s A p := by
  obtain ⟨d₀,d₁,d₂,d₃,d₄,d₅,_⟩ := decoded s A p m ok kept
  obtain ⟨r,read,hit,weight⟩ := ok.root
  obtain ⟨u,seen,work,match₁⟩ := ok.setup
  refine ⟨⟨?_,Registered.of_record s A p m r read hit weight a.released⟩,
    carry₀ s A p m a d₀ ok.game₀,⟨?_,setup_of_reply s A p m u seen work match₁ a.released⟩,
    carry₁ s A p m a d₁ ok.game₁,carry₂ s A p m a d₂ ok.game₂,carry₃ s A p m a d₃ ok.game₃,
    carry₄ s A p m a d₄ ok.game₄,carry₅ s A p m a d₅ ok.game₅,last,
    ran s A p m a ok,(pinned A p m a).trans ok.key⟩
  · exact lt_of_lt_of_le (by decide) a.length
  · exact lt_of_lt_of_le (show 143 < 626 by decide) a.length

omit a in
theorem checked (x : Last.Input) (n : Fin 4096) (h : Oracle Body)
    (ok : Rounds s A (Last.recordedPath s A x n h)
      (Last.result s x.targets x.cert x.table x.slot n h).opening)
    (kept : Key20.Kept) (live : Last.Live x.table) (found : Last.search s x h = some n) :
    Packet.checked s A h (present x.targets (Last.result s x.targets x.cert x.table x.slot n h)) := by
  have dec := (decoded s A _ _ ok kept).2.2.2.2.2.2
  have last := Last.linked s A x n h dec ok.game₆
  exact Last.packet s x A h live kept found (collect s A _ _ (frames s A x n h) ok kept last)

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.Frames
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.frames
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.pinned
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.carry₀
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.carry₁
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.carry₂
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.carry₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.carry₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.carry₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.SetupLinked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.setup_of_reply
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.Work
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.Rounds
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.decoded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.ran
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.collect
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Carry.checked

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

variable (b : Setup) (i : Seed)
variable (s : Supply) (h : Oracle) (test : Serialized.Test) (fs : Serialized.Oracle b i)
  (hash : Compact.Hash)

noncomputable section
open Ajtai.Repack.Last (Handoff)

variable (w : Inputs b i) (z : Handoff)

def finalInput := Ajtai.Repack.Last.handoff s (Origin.key (matrix b i))
  {z with targets := targets b i (headers b i w)}

def finish (n : Fin 4096) :=
  let x := finalInput b i s w z
  Ajtai.Repack.Last.result s x.targets x.cert x.table x.slot n h

def played (n : Fin 4096) :=
  let x := finalInput b i s w z
  let A := Origin.key (matrix b i)
  Ajtai.Repack.Carry.Rounds s A (Ajtai.Repack.Last.recordedPath s A x n h)
    (finish b i s h w z n).opening

attribute [local irreducible] registered revisedCheck

theorem registered_tail (raw : Serialized.Submission) (v : Compact.Reading Serialized.Parsed)
    (read : (Compact.verify (Serialized.config b i s) raw).eval fs hash = some v)
    (run : matchesRun b i w v.packet)
    (base : registered b i s h test fs hash .kind15 (.inl raw))
    (kept : Key20.Kept) (n : Fin 4096)
    (found : Ajtai.Repack.Last.search s (finalInput b i s w z) h = some n)
    (rounds : played b i s h w z n) :
    registered b i s h test fs hash .maskedChangeV2
      (.inr (raw,headers b i w,finish b i s h w z n)) := by
  refine (revised_honest b i s h test fs hash w raw (finish b i s h w z n) v read run).mpr ⟨base,?_⟩
  let A := Origin.key (matrix b i)
  have live := Ajtai.Repack.Last.from_six s A {z with targets := targets b i (headers b i w)}
  unfold revisedCheck get
  dsimp only
  exact Ajtai.Repack.Carry.checked s A (finalInput b i s w z) n h rounds kept live found

open NightstreamFPrime.Spec.RandomOracle (mass mass_mono)
open Ajtai.Repack.Last (search)

private theorem retry :
    ((127/128 : ℝ)^4096) < 1/2^46 := by
  rw [show 4096 = 64 * 64 by decide,pow_mul]
  have h : (127/128 : ℝ)^64 < 606/1000 := by norm_num
  calc
    _ < (606/1000 : ℝ)^64 := by gcongr
    _ < _ := by norm_num

include s in
private theorem one_input (x : Ajtai.Repack.Last.Input) :
    (1 - 1/8 * Ajtai.Repack.Last.rate x)^4096 ≤
      (if Ajtai.Repack.Last.rate x < 1/16 then (1 : ℝ) else 0) + (127/128 : ℝ)^4096 := by
  have limits : 0 ≤ 1 - 1/8 * Ajtai.Repack.Last.rate x ∧ 1 - 1/8 * Ajtai.Repack.Last.rate x ≤ 1 := by
    rw [← Ajtai.Repack.Last.miss_exact s x]
    constructor
    · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
    · exact le_trans (Finset.expect_le_expect fun _ _ => by split <;> norm_num)
        (Finset.expect_const Finset.univ_nonempty _).le
  split
  · exact (pow_le_one₀ limits.1 limits.2).trans (le_add_of_nonneg_right (by positivity))
  · rw [zero_add]
    exact pow_le_pow_left₀ limits.1 (by linarith) _

private theorem indicator {Ω : Type} [Fintype Ω] (f : Ω → ℝ) :
    (𝔼 u : Ω, if f u < 1/16 then (1 : ℝ) else 0) = mass {u | f u < 1/16} := by
  unfold mass
  apply Finset.expect_congr rfl
  intro u _
  simp

include s in
private theorem rare (input : Oracle → Ajtai.Repack.Last.Input) :
    (𝔼 u : Oracle, (1 - 1/8 * Ajtai.Repack.Last.rate (input u))^4096) ≤
      mass {u | Ajtai.Repack.Last.rate (input u) < 1/16} + 1/2^46 := by
    refine le_trans (Finset.expect_le_expect fun u _ => one_input s (input u)) ?_
    rw [Finset.expect_add_distrib,Finset.expect_const Finset.univ_nonempty]
    refine add_le_add (le_of_eq ?_) retry.le
    exact indicator (fun u => Ajtai.Repack.Last.rate (input u))

variable (select : Oracle → Handoff) (raw : Serialized.Submission)

def issued : Prop :=
  ∃ n, Ajtai.Repack.Last.search s (finalInput b i s w (select h)) h = some n ∧
    registered b i s h test fs hash .maskedChangeV2
      (.inr (raw,headers b i w,finish b i s h w (select h) n))

theorem registered_failure (v : Compact.Reading Serialized.Parsed)
    (read : (Compact.verify (Serialized.config b i s) raw).eval fs hash = some v)
    (run : matchesRun b i w v.packet)
    (base : ∀ u, registered b i s u test fs hash .kind15 (.inl raw))
    (early : ∀ u v : Oracle, (∀ k : Ajtai.Key Ajtai.Body, k.rest.length < 626 → u k = v k) →
      select u = select v) (kept : Key20.Kept) :
    let input := fun u => finalInput b i s w (select u)
    mass {u | ¬issued b i s u test fs hash w select raw} ≤
      mass {u | ∃ n, search s (input u) u = some n ∧ ¬played b i s u w (select u) n} +
      (mass {u | Ajtai.Repack.Last.rate (input u) < 1/16} + 1/2^46) := by
  intro input
  have miss := Ajtai.Repack.Last.exhaustion_exact s input
    (fun u v eq => congrArg (finalInput b i s w) (early u v eq))
  refine le_trans (mass_mono ?_) ((mass_or_le _ {u | search s (input u) u = none}).trans
    (add_le_add le_rfl ?_))
  · intro u failed
    cases found : search s (input u) u with
    | none => exact .inr found
    | some n => exact .inl ⟨n,found,fun ok => failed ⟨n,found,
        registered_tail b i s u test fs hash w (select u) raw v read run (base u) kept n found ok⟩⟩
  · rw [miss]
    exact rare s input

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.finalInput
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.finish
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.played
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.registered_tail
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.issued
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.registered_failure
