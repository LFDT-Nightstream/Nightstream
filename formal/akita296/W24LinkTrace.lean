import W24LinkTensor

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


section
variable (s : Supply) (read : Reader Wire) (d : Wire → Data E)
def base₂ :=
  liftFold (fold := packing.fold) (Replay.basis20 E) (Key.ofSetup s packing.shape)
    (OpeningKey.ofSetup s packing.opening) (claim₂ d) 20 (by decide) 16 (by decide) 4 (by decide)
    index₂ (Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits) read 51 223

def base₃ :=
  committedTraceSq (fold := trace₃.fold) (Key.ofSetup s trace₃.shape)
    (OpeningKey.ofSetup s trace₃.opening) (claim₃ d) 19 (by decide) 4 (by decide) index₃
    (Replay.CodeSlot.kept128 (E := E)) read 31 norm₃.operator norm₃.limit 310

def base₄ :=
  committedTrace (fold := trace₄.fold) (Key.ofSetup s trace₄.shape)
    (OpeningKey.ofSetup s trace₄.opening) (claim₄ d) 18 (by decide) 3 (by decide) index₄
    (Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits) read 31 395

def base₅ :=
  committedTraceSq (fold := trace₅.fold) (Key.ofSetup s trace₅.shape)
    (OpeningKey.ofSetup s trace₅.opening) (claim₅ d) 17 (by decide) 4 (by decide) index₅
    (Replay.CodeSlot.kept64 (E := E)) read 53 norm₅.operator norm₅.limit 473

end

theorem sends {E : Type} [Finite E] [Zero E] : Sends (Send E) E 33 3029804899 :=
  Page.sends (by decide)

theorem send₂ (carries : CanSend read d) (use : Usable r)
    (nonce : read.nonce x < responseTries) (fits : Fits₂ E s w)
    (ready : Received₂ s w (d x)) :
    ∃ y w', read.nonce y < responseTries ∧ Fits₃ E s w' ∧ Live E trace₃.shape 32 w' ∧
      Received₃ s w' (d y) ∧ Pass 223 310 x y
        (Handoff (tier₂ s read d) d Data.commit₃ (fun z => z.row₃.tensor z.scale₃)) := by
  have dec := canDraw (tier₂ s read d) use
    (fun _ => Replay.open_isSome Key20.open64_fits rfl (by decide) _)
  obtain ⟨fit, zeros, win⟩ := liftLevel_wins (claim := claim₂ d) (room := by decide)
    (batch := 4) (rowsFit := by decide) (block := index₂) (read := read) (weight := 51)
    (start := 223) (slots := 4) sends (by decide) (by decide) (by decide) bounded₂
    ⟨by decide, by decide, by decide⟩ (by decide) (pathFits_of (by decide) (by decide))
    ⟨by decide, by decide, by decide⟩ (by decide) (wire := x) ready fits
    (c := draw (tier₂ s read d) r) (fun i => ⟨_, dec.2 i⟩)
  have wins := Tier.tensored_winsAt (T := base₂ s read d) (ν := 19) (wire := x)
    (challenge := draw (tier₂ s read d) r) sends (by decide) win (by decide) rfl
  obtain ⟨y, low, received, pass⟩ :=
    passTo₃ (tier₂ s read d) s (playable₂ s read d) carries nonce dec wins
  refine ⟨y, _, low, fit, fun cell large => packed_of_le zeros ?_, received, pass⟩
  exact le_trans (by decide) (Nat.mul_le_mul_left 2 large)

theorem send₃ (carries : CanSend read d) (use : Usable r)
    (nonce : read.nonce x < responseTries) (fits : Fits₃ E s w)
    (live : Live E trace₃.shape 32 w) (ready : Received₃ s w (d x)) :
    ∃ y w', read.nonce y < responseTries ∧ Fits₄ E s w' ∧ Live E trace₄.shape 32 w' ∧
      Received₄ s w' (d y) ∧ Pass 310 395 x y
        (Handoff (tier₃ s read d) d Data.commit₄ (fun z => z.row₄.tensor z.scale₄)) := by
  have dec := canDraw (tier₃ s read d) use
    (fun _ => use.wide _)
  obtain ⟨fit, zeros, win⟩ := traceLevel_wins (B := base₃ s read d)
    (admissible := fun z => vecNormSq z ≤ norm₃.limit) (ν := 18) (slots := 4)
    (fun wire c wt satisfies admitted =>
      committedTraceSq_winsAt sends (by decide) (by decide) sized₃.two sized₃.small
        (by decide) (by decide) satisfies admitted (by decide))
    (by decide : 4 * 32 = trace₃.shape.innerDegree) source₃.shape source₃.unit
    sized₃.radix sized₃.certified sized₃.path sized₃.wide
    (block := List.ofFn (d x).row₃.block) (position := List.ofFn (d x).row₃.position)
    (pack := List.ofFn (d x).row₃.pack) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    live (wire := x) (θ := (d x).scale₃) ready fits (c := draw (tier₃ s read d) r)
    (fun i => ⟨_, dec.2 i⟩)
  have wins := Tier.tensored_winsAt (T := base₃ s read d) (ν := 18) (wire := x)
    (challenge := draw (tier₃ s read d) r) sends (by decide) win (by decide) rfl
  obtain ⟨y, low, received, pass⟩ :=
    passTo₄ (tier₃ s read d) s (playable₃ s read d) carries nonce dec wins
  refine ⟨y, _, low, fit, fun cell large => packed_of_le zeros ?_, received, pass⟩
  exact le_trans (by decide) (Nat.mul_le_mul_left 2 large)

theorem send₄ (carries : CanSend read d) (use : Usable r)
    (nonce : read.nonce x < responseTries) (fits : Fits₄ E s w)
    (live : Live E trace₄.shape 32 w) (ready : Received₄ s w (d x)) :
    ∃ y w', read.nonce y < responseTries ∧ Fits₅ E s w' ∧ Live E trace₅.shape 16 w' ∧
      Received₅ s w' (d y) ∧ Pass 395 473 x y
        (Handoff (tier₄ s read d) d Data.commit₅ (fun z => z.row₅.tensor z.scale₅)) := by
  have dec := canDraw (tier₄ s read d) use
    (fun _ => Replay.open_isSome Key20.open128_fits rfl (by decide) _)
  obtain ⟨fit, zeros, win⟩ := traceLevel_wins (B := base₄ s read d)
    (admissible := fun _ => True) (ν := 17) (slots := 4)
    (fun wire c wt satisfies _ =>
      committedTrace_winsAt sends (by decide) (by decide) sized₄.two sized₄.small
        (by decide) satisfies)
    (by decide : 4 * 32 = trace₄.shape.innerDegree) source₄.shape source₄.unit
    sized₄.radix sized₄.certified sized₄.path sized₄.wide
    (block := List.ofFn (d x).row₄.block) (position := List.ofFn (d x).row₄.position)
    (pack := List.ofFn (d x).row₄.pack) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    live (wire := x) (θ := (d x).scale₄) ready fits (c := draw (tier₄ s read d) r)
    (fun i => ⟨_, dec.2 i⟩)
  have wins := Tier.tensored_winsAt (T := base₄ s read d) (ν := 17) (wire := x)
    (challenge := draw (tier₄ s read d) r) sends (by decide) win (by decide) rfl
  obtain ⟨y, low, received, pass⟩ :=
    passTo₅ (tier₄ s read d) s (playable₄ s read d) carries nonce dec wins
  refine ⟨y, _, low, fit, fun cell large => packed_of_le zeros ?_, received, pass⟩
  exact le_trans (by decide) (Nat.mul_le_mul_left 2 large)

theorem send₅ (carries : CanSend read d) (use : Usable r)
    (nonce : read.nonce x < responseTries) (fits : Fits₅ E s w)
    (live : Live E trace₅.shape 16 w) (ready : Received₅ s w (d x)) :
    ∃ y w', read.nonce y < responseTries ∧ FitsL E w' ∧ Live E terminal 16 w' ∧
      ReceivedL s w' (d y) ∧ Pass 473 567 x y
        (Handoff (tier₅ s read d) d Data.state (fun z => z.rowL.tensor z.scaleL)) := by
  have dec := canDraw (tier₅ s read d) use
    (fun _ => use.narrow _)
  obtain ⟨fit, zeros, win⟩ := traceLevel_wins (B := base₅ s read d)
    (admissible := fun z => vecNormSq z ≤ norm₅.limit) (ν := 16) (slots := 4)
    (fun wire c wt satisfies admitted =>
      committedTraceSq_winsAt sends (by decide) (by decide) sized₅.two sized₅.small
        (by decide) (by decide) satisfies admitted (by decide))
    (by decide : 4 * 16 = trace₅.shape.innerDegree) source₅.shape source₅.unit
    sized₅.radix sized₅.certified sized₅.path sized₅.wide
    (block := List.ofFn (d x).row₅.block) (position := List.ofFn (d x).row₅.position)
    (pack := List.ofFn (d x).row₅.pack) (by rw [List.length_ofFn]; decide)
    (by rw [List.length_ofFn]; decide) (by rw [List.length_ofFn]; decide)
    live (wire := x) (θ := (d x).scale₅) ready fits (c := draw (tier₅ s read d) r)
    (fun i => ⟨_, dec.2 i⟩)
  have wins := Tier.tensored_winsAt (T := base₅ s read d) (ν := 16) (wire := x)
    (challenge := draw (tier₅ s read d) r) sends (by decide) win (by decide) rfl
  obtain ⟨y, low, received, pass⟩ :=
    passToL (tier₅ s read d) s (playable₅ s read d) carries nonce dec wins
  refine ⟨y, _, low, fit, fun cell large => packed_of_le zeros ?_, received, pass⟩
  exact le_trans (by decide) (Nat.mul_le_mul_left 2 large)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.send₂
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.send₃
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.send₄
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.send₅
end
end ProtogaLattice.Akita.Fresh24.W24Link
