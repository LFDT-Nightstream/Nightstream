import W24CanonicalData
import W24CausalState

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CausalData

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Terminal
open CanonicalData
open Work.Law (Stage stage)
open Timeline (sponge answer)

noncomputable section

variable {pub : Public} {proof : ByteArray} {ms : Array Replay.Message}

theorem index_mono {i j : ℕ} (le : i ≤ j) (hi : j < 568) : Work.index i ≤ Work.index j := by
  change stageCut (i - 75) ≤ stageCut (j - 75)
  rcases (Nat.sub_le_sub_right le 75).eq_or_lt with h | h
  · rw [h]
  exact (stageCut_lt h (by omega)).le

private theorem checkpoint {n k : ℕ} {A : Type} {v v' next next' : A}
    (low : v = v') (high : n ≤ k → next = next') :
    (if k < n then v else next) = (if k < n then v' else next') := by
  split
  · exact low
  · exact high (by omega)

variable {y y' : Coupling.Y} {k zMax rice : ℕ}
    (initial : pub.sponge = sponge y)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (replayed : (replay pub pub.ops proof ms).1 = none)
    (lo : 75 ≤ k) (hi : k < 568) (same : ∀ i : Stage, stage i < k → y i = y' i)

include initial layout scripted replayed lo hi same

theorem nonce32_eq :
    nonce32 {pub with sponge := sponge y'} proof ms k = nonce32 pub proof ms k := by
  unfold nonce32
  rw [CausalState.nonce_eq initial layout scripted replayed lo hi same _ (Nat.sub_le _ 1)]

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

theorem fromLog_eq (log : Log) (z' z : Array ℤ) (row : Row E 3 7 7 7) :
    fromLog {pub with sponge := sponge y'} proof ms log z' row k =
      fromLog pub proof ms log z row k := by
  let other := {pub with sponge := sponge y'}
  have earlier := CanonicalData.earlier layout
  have atPage (j : ℕ) (le : j ≤ k) :
      current other proof ms j = reideal (current pub proof ms j) (some (answer y')) :=
    (CausalState.replace initial layout scripted replayed lo hi same _ (index_mono le hi)).2
  have opened (j : Fin 6) (le : openPage j ≤ k) :
      CanonicalData.opening other proof ms j = CanonicalData.opening pub proof ms j := by
    unfold CanonicalData.opening
    rw [atPage _ le]
    rfl
  have committed (j : Fin 5) (le : commitPage j ≤ k) (S : Shape) :
      CanonicalData.handle other proof ms j S = CanonicalData.handle pub proof ms j S := by
    unfold CanonicalData.handle
    rw [atPage _ le]
    rfl
  have folded (j : Fin 6) (le : fusedIndex pub.layout j ≤ Work.index k) :
      foldState other proof ms j = reideal (foldState pub proof ms j) (some (answer y')) :=
    (CausalState.replace initial layout scripted replayed lo hi same _ le).2
  have staged (j : ℕ) (le : stageCut j ≤ Work.index k) :
      atStage other proof ms j = reideal (atStage pub proof ms j) (some (answer y')) :=
    (CausalState.replace initial layout scripted replayed lo hi same _ le).2
  change fromLog other proof ms log z' row k = _
  apply checkpoint rfl
  intro h75
  let update75 (p : Public) : Data E :=
    { CanonicalData.initial row with opening₀ := payloadOf root.chain _ _ (CanonicalData.opening p proof ms 0) }
  have e75 : fromLog other proof ms log z' row 75 = fromLog pub proof ms log z row 75 := by
    change update75 other =
      update75 pub
    unfold update75
    rw [opened 0 lo]
  apply checkpoint e75
  intro h76
  let update76 (p : Public) (prev : Data E) : Data E :=
    { prev with commit₁ := CanonicalData.handle p proof ms 0 (offload.shape 1) }
  have e76 : fromLog other proof ms log z' row 76 = fromLog pub proof ms log z row 76 := by
    change update76 other (fromLog other proof ms log z' row 75) =
      update76 pub (fromLog pub proof ms log z row 75)
    unfold update76
    rw [e75, committed 0 h76]
  apply checkpoint e76
  intro h149
  let update149 (p : Public) (prev : Data E) : Data E :=
    { prev with
      opening₁ := payloadOf offload.chain _ _ (CanonicalData.opening p proof ms 1)
      prefixRow := unpack (prefixResult E (foldState p proof ms 0))
      witnessRow := unpack (foldResult E (foldState p proof ms 0) 0) }
  have e149 : fromLog other proof ms log z' row 149 = fromLog pub proof ms log z row 149 := by
    change update149 other (fromLog other proof ms log z' row 76) =
      update149 pub (fromLog pub proof ms log z row 76)
    unfold update149
    rw [e76, opened 1 h149, folded 0 (earlier.1.trans (index_mono h149 hi))]
    rfl
  apply checkpoint e149
  intro h150
  let update150 (p : Public) (prev : Data E) : Data E :=
    { prev with weight := fun g => ((recordedIn (current p proof ms 150)
      ⟨1, "row_coefficients", none⟩).getD g.val Ext.zero).into }
  have e150 : fromLog other proof ms log z' row 150 = fromLog pub proof ms log z row 150 := by
    change update150 other (fromLog other proof ms log z' row 149) =
      update150 pub (fromLog pub proof ms log z row 149)
    unfold update150
    rw [e149, atPage 150 h150]
    rfl
  apply checkpoint e150
  intro h151
  let update151 (p : Public) (prev : Data E) : Data E :=
    { prev with commit₂ := CanonicalData.handle p proof ms 1 packing.shape }
  have e151 : fromLog other proof ms log z' row 151 = fromLog pub proof ms log z row 151 := by
    change update151 other (fromLog other proof ms log z' row 150) =
      update151 pub (fromLog pub proof ms log z row 150)
    unfold update151
    rw [e150, committed 1 h151]
  apply checkpoint e151
  intro h223
  let update223 (p : Public) (prev : Data E) : Data E :=
    { prev with
      opening₂ := payloadOf packing.opening.chain _ _ (CanonicalData.opening p proof ms 2)
      row₂ := unpack (foldResult E (foldState p proof ms 1) 1) }
  have e223 : fromLog other proof ms log z' row 223 = fromLog pub proof ms log z row 223 := by
    change update223 other (fromLog other proof ms log z' row 151) =
      update223 pub (fromLog pub proof ms log z row 151)
    unfold update223
    rw [e151, opened 2 h223, folded 1 (earlier.2.trans (index_mono h223 hi))]
    rfl
  apply checkpoint e223
  intro h224
  let update224 (p : Public) (prev : Data E) : Data E :=
    { prev with commit₃ := CanonicalData.handle p proof ms 2 trace₃.shape }
  have e224 : fromLog other proof ms log z' row 224 = fromLog pub proof ms log z row 224 := by
    change update224 other (fromLog other proof ms log z' row 223) =
      update224 pub (fromLog pub proof ms log z row 223)
    unfold update224
    rw [e223, committed 2 h224]
  apply checkpoint e224
  intro h310
  let update310 (p : Public) (prev : Data E) : Data E :=
    let x := tensorResult E (current p proof ms 310) 2
    { prev with
      opening₃ := payloadOf trace₃.opening.chain _ _ (CanonicalData.opening p proof ms 3)
      row₃ := unpack (x.1, x.2.2)
      scale₃ := x.2.1 }
  have e310 : fromLog other proof ms log z' row 310 = fromLog pub proof ms log z row 310 := by
    change update310 other (fromLog other proof ms log z' row 224) =
      update310 pub (fromLog pub proof ms log z row 224)
    unfold update310
    rw [e224, opened 3 h310, atPage 310 h310]
    rfl
  apply checkpoint e310
  intro h311
  let update311 (p : Public) (prev : Data E) : Data E :=
    { prev with commit₄ := CanonicalData.handle p proof ms 3 trace₄.shape }
  have e311 : fromLog other proof ms log z' row 311 = fromLog pub proof ms log z row 311 := by
    change update311 other (fromLog other proof ms log z' row 310) =
      update311 pub (fromLog pub proof ms log z row 310)
    unfold update311
    rw [e310, committed 3 h311]
  apply checkpoint e311
  intro h395
  let update395 (p : Public) (prev : Data E) : Data E :=
    let x := tensorResult E (current p proof ms 395) 3
    { prev with
      opening₄ := payloadOf trace₄.opening.chain _ _ (CanonicalData.opening p proof ms 4)
      row₄ := unpack (x.1, x.2.2)
      scale₄ := x.2.1 }
  have e395 : fromLog other proof ms log z' row 395 = fromLog pub proof ms log z row 395 := by
    change update395 other (fromLog other proof ms log z' row 311) =
      update395 pub (fromLog pub proof ms log z row 311)
    unfold update395
    rw [e311, opened 4 h395, atPage 395 h395]
    rfl
  apply checkpoint e395
  intro h396
  let update396 (p : Public) (prev : Data E) : Data E :=
    { prev with commit₅ := CanonicalData.handle p proof ms 4 trace₅.shape }
  have e396 : fromLog other proof ms log z' row 396 = fromLog pub proof ms log z row 396 := by
    change update396 other (fromLog other proof ms log z' row 395) =
      update396 pub (fromLog pub proof ms log z row 395)
    unfold update396
    rw [e395, committed 4 h396]
  apply checkpoint e396
  intro h473
  let update473 (p : Public) (prev : Data E) : Data E :=
    let x := tensorResult E (current p proof ms 473) 4
    { prev with
      opening₅ := payloadOf trace₅.opening.chain _ _ (CanonicalData.opening p proof ms 5)
      row₅ := unpack (x.1, x.2.2)
      scale₅ := x.2.1 }
  have e473 : fromLog other proof ms log z' row 473 = fromLog pub proof ms log z row 473 := by
    change update473 other (fromLog other proof ms log z' row 396) =
      update473 pub (fromLog pub proof ms log z row 396)
    unfold update473
    rw [e396, opened 5 h473, atPage 473 h473]
    rfl
  apply checkpoint e473
  intro h474
  let update474 (p : Public) (prev : Data E) : Data E :=
    { prev with state := stateFrom log (atStage p proof ms 399) }
  have e474 : fromLog other proof ms log z' row 474 = fromLog pub proof ms log z row 474 := by
    change update474 other (fromLog other proof ms log z' row 473) =
      update474 pub (fromLog pub proof ms log z row 473)
    unfold update474
    rw [e473, staged 399 (index_mono h474 hi)]
    rfl
  apply checkpoint e474
  intro h567
  let update567 (p : Public) (prev : Data E) : Data E :=
    at567 p proof ms log prev
  have e567 : fromLog other proof ms log z' row 567 = fromLog pub proof ms log z row 567 := by
    change update567 other (fromLog other proof ms log z' row 474) =
      update567 pub (fromLog pub proof ms log z row 474)
    unfold update567 at567
    rw [e474, staged 492 (index_mono h567 hi)]
    rfl
  apply checkpoint e567
  intro h568
  omega

omit initial layout scripted replayed lo hi same in
theorem fromLog_congr {left right : Log}
    (early : stateFrom left (atStage pub proof ms 399) = stateFrom right (atStage pub proof ms 399))
    (late : ∀ v : Data E, at567 pub proof ms left v = at567 pub proof ms right v)
    (z : Array ℤ) (row : Row E 3 7 7 7) :
    fromLog pub proof ms left z row = fromLog pub proof ms right z row := by
  have first : fromLog pub proof ms left z row 474 = fromLog pub proof ms right z row 474 :=
    congrArg (fun t => { fromLog pub proof ms left z row 473 with state := t }) early
  have last : fromLog pub proof ms left z row 567 = fromLog pub proof ms right z row 567 :=
    (late _).trans (congrArg (at567 pub proof ms right) first)
  funext page
  iterate 13
    apply checkpoint rfl
    intro
  apply checkpoint first
  intro
  apply checkpoint last
  intro
  exact congrArg (fun v => { v with response := zSource terminal z }) last

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.index_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.nonce32_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.fromLog_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CausalData.fromLog_congr

end
end ProtogaLattice.Akita.Fresh24.W24Link.CausalData
