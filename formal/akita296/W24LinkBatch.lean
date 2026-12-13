import W24LinkGroup

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

noncomputable section


open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)
open NightstreamFPrime.Spec.Compression.Game

variable {E Wire : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {s : Supply} {read : Reader Wire} {d : Wire → Data E}
  {payload : Wire → (g : Fin 1) → (root.shape g).Payload}
  {x : Wire} {w : Table} {r : Reply (Replay.CodeSlot E)}


theorem passTo₂ (carries : CanSend read d)
    (low : read.nonce x < responseTries)
    (dec : Ready (tier₁ s read d) r (draw (tier₁ s read d) r))
    (live : ∀ i, offload.quotientRoom 16 ≤ i → w i = 0)
    (wins : WinsAt (Send E) 4 ((tier₁ s read d).check x (draw (tier₁ s read d) r) w)
      (tier₁ s read d).costs.length 0 fun o _ _ =>
        ∃ ρ : List E, ρ.length = 22 ∧ o = some (ρ, mle ρ (lifted E w))) :
    ∃ y, read.nonce y < responseTries ∧ Received₂ s w (d y) ∧ Pass 150 223 x y
      (Handoff (tier₁ s read d) d Data.commit₂ (fun z => z.row₂.result)) := by
  let held := (commitSource (Key.ofSetup s packing.shape)
    (fun i => packing.shape.embed (packing.shape.pack w i))).1
  refine handoff (tier₁ s read d) d Data.commit₂ (fun z => z.row₂.result)
    (playable₁ s read d) carries low dec wins {d x with commit₂ := held} (Received₂ s w) ?_
  rintro _ ⟨ρ, len, rfl⟩
  obtain ⟨row, eq, hv⟩ := rowExists (a := 1) (b := 6) (c := 10) (k := 5) len (mle ρ (lifted E w))
  let cl := sourceClaim (Replay.basis20 E) (Key.ofSetup s packing.shape)
    (OpeningKey.ofSetup s packing.opening) (fun i => packing.shape.embed (packing.shape.pack w i))
    (row.segment packing.opening)
  refine ⟨{d x with row₂ := row, commit₂ := held, opening₂ := cl.openPayload}, ?_, rfl, ?_⟩
  · change some (row.coords, row.value) = _
    rw [eq, hv]
  · have value : cl.value = mle row.coords (lifted E w) := sourceClaim_value
      (O := packing.opening) (β := Replay.basis20 E) (key := Key.ofSetup s packing.shape)
      (openKey := OpeningKey.ofSetup s packing.opening) bounded₂ w
      (List.ofFn row.block) (List.ofFn row.position) (List.ofFn row.pack) (List.ofFn row.tail)
      (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
      (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
      (fun i h => live i (le_trans (by decide) h))
    change (⟨held, cl.openPayload, row.segment packing.opening, row.value⟩ : Claim _ E) = cl
    rw [hv, ← eq, ← value]
    rfl

theorem send₀ (carries : CanSend read d) (use : Usable r)
    (nonce : read.nonce x < responseTries) (fits : Fits E s w)
    (committed : payload x = fun g => (commit (keys s g) w).1)
    (opened : (d x).opening₀ = openRoot s w (d x).row₀)
    (valued : (d x).row₀.value = mle (d x).row₀.coords (lifted E w))
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) :
    ∃ y w', read.nonce y < responseTries ∧ Fits₁ E s w' ∧ Received₁ s w' (d y) ∧ Pass 75 150 x y
      (fun p => Handoff (tier₀ s read d payload) d Data.commit₁ answers p ∧ Weight d p) := by
  have dec := canDraw (tier₀ s read d payload) use
    (fun _ => Replay.open_isSome Key20.open128_fits rfl (by decide) _)
  obtain ⟨fit, zeros, wins⟩ := offLevel_wins (claim := claim₀ d payload) (room := by decide)
    (batch := 4) (rowsFit := by decide) (block := index₀) (read := read) (mass := fun _ => 31)
    (start := 75) (ν := 20) (flat := flat s) (scan := scan s d payload) (slots := 4)
    sends (by decide) (by decide) (by decide) rootHonest
    (fun g => by fin_cases g; exact ⟨by decide, by decide, by decide⟩)
    (fun g => by fin_cases g; decide) (pathFits_of (by decide) (by decide))
    (fun g => by fin_cases g; decide) ⟨by decide, by decide, by decide⟩ (by decide)
    (wire := x) (rootReady committed opened valued live) fits
    (c := draw (tier₀ s read d payload) r) (fun i => ⟨_, dec.2 i⟩)
  obtain ⟨y, low, received, pass⟩ := passTo₁ carries use nonce dec zeros wins
  exact ⟨y, _, low, fit, received, pass⟩

theorem send₁ (carries : CanSend read d) (use : Usable r)
    (nonce : read.nonce x < responseTries) (fits : Fits₁ E s w)
    (ready : Received₁ s w (d x)) :
    ∃ y w', read.nonce y < responseTries ∧ Fits₂ E s w' ∧ Received₂ s w' (d y) ∧ Pass 150 223 x y
      (Handoff (tier₁ s read d) d Data.commit₂ (fun z => z.row₂.result)) := by
  have dec := canDraw (tier₁ s read d) use
    (fun _ => Replay.open_isSome Key20.open128_fits rfl (by decide) _)
  obtain ⟨fit, zeros, wins⟩ := stateLevel_wins (claim := claim₁ s d) (room := by decide)
    (batch := 5) (rowsFit := by decide) (block := index₁) (read := read) (mass := fun _ => 31)
    (start := 150) (slots := 4) sends (by decide) (by decide) (by decide) offOpen offBase
    offRadix offCertified (pathFits_of (by decide) (by decide)) (fun g => by fin_cases g <;> decide)
    ⟨by decide, by decide, by decide⟩ (by decide) (statesOpen s w)
    (wire := x) (point := offPoint (d x).prefixRow (d x).witnessRow) (weight := (d x).weight)
    ready fits (c := draw (tier₁ s read d) r) (fun i => ⟨_, dec.2 i⟩)
  obtain ⟨y, low, received, pass⟩ :=
    passTo₂ carries nonce dec zeros (wins.mono fun _ _ _ h => h.2)
  exact ⟨y, _, low, fit, received, pass⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.send₀
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.send₁
end
end ProtogaLattice.Akita.Fresh24.W24Link
