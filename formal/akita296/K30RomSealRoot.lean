import K30RomSealRestart
import K30ChangeOpeningTiers

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered

open NightstreamFPrime.Spec.Compression.Akita
open Extract
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

open K30V29W29
open Fresh24.Starstream (finalWire)

theorem recorded {W R : Type} [Nonempty R] {total : ℕ}
    (test : Prefix W R total → Prop) (w : ℕ → W) (h : Address W total → R)
    (k : ℕ) (room : k < total) :
    ((transcript total test).final (.done w) h).reply k =
      some (h ((transcript total test).path w h k).address) := by
  let t := transcript total test
  suffices ∀ n, k < n → n ≤ total →
      (t.path w h n).reply k = some (h (t.path w h k).address) from this total room le_rfl
  intro n
  induction n with
  | zero => omega
  | succ n ih =>
    intro lo hi
    have len : (t.path w h n).rest.length = n := t.stage_path w h (by change n ≤ total; omega)
    have lt : (t.path w h n).rest.length < total := by omega
    rw [NightstreamFPrime.Spec.Checkpoint.Protocol.path, transcript_step _ _ _ lt]
    by_cases eq : k = n
    · subst n
      simp only [Prefix.reply, Prefix.snoc, List.getElem?_append_right (le_of_eq len),
        len, Nat.sub_self, List.getElem?_cons_zero, Option.map_some]
      rfl
    · rw [Prefix.reply_snoc _ _ _ (by omega)]
      exact ih (by omega) (by omega)

variable (s : Supply) (A : Fresh.Key)

local notation "data" => (Joint.Envelope.opening : Word Body → Data)

def indexed := V29W29.indexed (Readers.tower (total := maxStages) .v29w29 s 57 (track A reader).read data) 57
def tower := V29W29.pin (supply .v29w29 s) (indexed s A)
theorem shared : (tower s A).Shared := V29W29.shared (supply .v29w29 s) (indexed s A)

def first :=
  let o := tower s A
  offBatch o.β o.key o.openKey o.claim rootVars (And.left root_sized) 8 quotientDigits₀
    (And.left (And.right root_sized)) rootBatch
    (And.left (And.right (And.right root_sized))) o.block (rootDecode E) (track A reader).read mass
    58 setupVars o.flat (Tower.scan (shared s A))

variable (gen : Oracle Body → Targets × Certificate) (h : Oracle Body) (p : Fin 4 × Fin 4096)
    (test : Path E (Word Body) maxStages → Prop)

def point := (transcript maxStages test).final
  (.done (stream (present (gen h).1 (Restart.select gen h p)))) h

theorem released (k : ℕ) (le : k ≤ 627) :
    ((point gen h p test).wire k).opening = Wire.visible (Restart.select gen h p).opening (108+k) := by
  unfold point
  rw [finalWire _ _ _ _ (by change k ≤ 2048; omega), staged _ _ _ le]


theorem of_record (x : Path E (Word Body) maxStages) (m : Data) (r : Reply)
    (recd : x.reply 57 = some r)
    (work : r none ∈ workZeros (Replay.CodeSlot E) (Root.rootBits 3))
    (matched : m.weight = Restart.weights r)
    (rel : ∀ k : ℕ, k ≤ 627 → (x.wire k).opening = Wire.visible m (108+k)) :
    let o := tower s A
    RootLinked (first s A) 57 o.commit o.value o.place
      ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 57 (track A reader).read o.value o.place).weights x) x := by
  let o := tower s A
  have weight : (claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 57 (track A reader).read
      o.value o.place).weights x = m.weight := by
    unfold Root.weights
    simp only [claimsRoot,recd,Option.map_some,Option.getD_some]
    exact matched.symm
  change RootLinked _ _ _ _ _ _ x
  rw [weight]
  refine ⟨?_,?_,?_,?_,_,recd,work⟩
  · change (((x.wire 58).opening).rootClaim).payload = ((x.wire 57).opening).commit
    rw [rel _ (by decide), rel _ (by decide)]
    funext g; fin_cases g <;> rfl
  · change (((x.wire 58).opening).rootClaim).weight = m.weight
    rw [rel _ (by decide)]
    rfl
  · change (((x.wire 58).opening).rootClaim).value =
      ∑ g, m.weight g * (((x.wire 57).opening).row g).value
    rw [rel _ (by decide), rel _ (by decide)]
    rfl
  · intro g
    let r := m.row g
    refine ⟨List.ofFn r.block,List.ofFn r.position,List.ofFn r.pack,List.ofFn r.tail,?_,?_,?_,?_,?_,?_⟩
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · rw [List.length_ofFn]; fin_cases g <;> decide
    · change (((x.wire 58).opening).rootClaim).point g = _
      rw [rel _ (by decide)]
      rfl
    · change (((x.wire 57).opening).row g).coords = _
      rw [rel _ (by decide)]
      rfl

theorem linked (found : Restart.run gen h = some p) :
    let x := point gen h p test
    let o := tower s A
    RootLinked (first s A) 57 o.commit o.value o.place
      ((claimsRoot (Coord := Coord) (Slot := Replay.CodeSlot E) (total := maxStages) 57 (track A reader).read o.value o.place).weights x) x := by
  exact of_record s A _ _ _ (recorded _ _ _ _ (by decide))
    (Restart.worked gen h p found test).1 (Restart.selected_weights gen h p test)
    (released gen h p test)

private theorem decoded_at (x : Path E (Word Body) maxStages) (r : Reply)
    (recd : x.reply 58 = some r)
    (worked : r none ∈ workZeros (Replay.CodeSlot E) Pages.firstBits) :
    let t := first s A
    DecodesAt t.decode t.block t.start t.foldBits x ∧
      t.read.nonce (x.wire t.start) < responseTries := by
  constructor
  · have bits : (first s A).foldBits = Pages.firstBits := by
      simp only [first, offBatch, Pages.firstBits]
    rw [bits]
    refine ⟨r,recd,worked,?_⟩
    intro b
    exact Replay.open_isSome Key20.open128_fits rfl (by decide) _
  · exact nonce_bound (x.wire 58).body

theorem decoded (found : Restart.run gen h = some p) :
    let x := point gen h p test
    let t := first s A
    DecodesAt t.decode t.block t.start t.foldBits x ∧
      t.read.nonce (x.wire t.start) < responseTries := by
  let w := stream (present (gen h).1 (Restart.select gen h p))
  have recd : (point gen h p test).reply 58 = some (h ((transcript maxStages test).path w h 58).address) :=
    recorded _ _ _ _ (by decide)
  exact decoded_at s A _ _ recd (Restart.worked gen h p found test).2

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.recorded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.indexed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.tower
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.shared
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.first
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.point
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.released
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.of_record
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.linked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Registered.decoded
