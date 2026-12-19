import W24LinkHandoff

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


variable {Block Stmt Brk Wit Wk : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  (T : Tier Block Ring Stmt Brk Wit Wk Wire Coord (Replay.CodeSlot E) (Option (List E × E × E)) Table)

omit [DecidableEq E]

theorem passTo₃ (s : Supply) (play : Playable T) (carries : CanSend T.read d)
    (low : T.read.nonce x < responseTries) (ready : Ready T r (draw T r))
    (wins : WinsAt (Send E) 4 (T.check x (draw T r) w) T.costs.length 0
      fun o _ _ => ∃ (ρ : List E) (θ : E), ρ.length = 19 ∧ o = some (ρ, θ, θ * mle ρ (packed w))) :
    ∃ y, T.read.nonce y < responseTries ∧ Received₃ s w (d y) ∧ Pass T.start T.finish x y
      (Handoff T d Data.commit₃ (fun z => z.row₃.tensor z.scale₃)) := by
  let held := (commitSource (Key.ofSetup s trace₃.shape)
    (traceSource (by decide : 4 * 32 = trace₃.shape.innerDegree) (packed w : ℕ → E))).1
  refine handoff T d Data.commit₃ (fun z => z.row₃.tensor z.scale₃) play carries low ready wins
    {d x with commit₃ := held} (Received₃ s w) ?_
  rintro _ ⟨ρ, θ, len, rfl⟩
  obtain ⟨row, eq, hv⟩ := shortExists (a := 6) (c := 9) (k := 4) len (θ * mle ρ (packed w))
  let claim := honestTraceClaim (by decide : 4 * 32 = trace₃.shape.innerDegree)
    (Key.ofSetup s trace₃.shape) (OpeningKey.ofSetup s trace₃.opening) (packed w)
    (List.ofFn row.block) (List.ofFn row.position) (List.ofFn row.pack) θ
  refine ⟨{d x with row₃ := row, scale₃ := θ, commit₃ := held, opening₃ := claim.openPayload},
    ?_, rfl, ?_⟩
  · change some (row.short, θ, row.value) = _
    rw [eq, hv]
  · change row.trace (m := 32) rfl held claim.openPayload θ = claim
    unfold Row.trace
    rw [hv, ← eq]
    rfl

theorem passTo₄ (s : Supply) (play : Playable T) (carries : CanSend T.read d)
    (low : T.read.nonce x < responseTries) (ready : Ready T r (draw T r))
    (wins : WinsAt (Send E) 4 (T.check x (draw T r) w) T.costs.length 0
      fun o _ _ => ∃ (ρ : List E) (θ : E), ρ.length = 18 ∧ o = some (ρ, θ, θ * mle ρ (packed w))) :
    ∃ y, T.read.nonce y < responseTries ∧ Received₄ s w (d y) ∧ Pass T.start T.finish x y
      (Handoff T d Data.commit₄ (fun z => z.row₄.tensor z.scale₄)) := by
  let held := (commitSource (Key.ofSetup s trace₄.shape)
    (traceSource (by decide : 4 * 32 = trace₄.shape.innerDegree) (packed w : ℕ → E))).1
  refine handoff T d Data.commit₄ (fun z => z.row₄.tensor z.scale₄) play carries low ready wins
    {d x with commit₄ := held} (Received₄ s w) ?_
  rintro _ ⟨ρ, θ, len, rfl⟩
  obtain ⟨row, eq, hv⟩ := shortExists (a := 6) (c := 8) (k := 4) len (θ * mle ρ (packed w))
  let claim := honestTraceClaim (by decide : 4 * 32 = trace₄.shape.innerDegree)
    (Key.ofSetup s trace₄.shape) (OpeningKey.ofSetup s trace₄.opening) (packed w)
    (List.ofFn row.block) (List.ofFn row.position) (List.ofFn row.pack) θ
  refine ⟨{d x with row₄ := row, scale₄ := θ, commit₄ := held, opening₄ := claim.openPayload},
    ?_, rfl, ?_⟩
  · change some (row.short, θ, row.value) = _
    rw [eq, hv]
  · change row.trace (m := 32) rfl held claim.openPayload θ = claim
    unfold Row.trace
    rw [hv, ← eq]
    rfl

theorem passTo₅ (s : Supply) (play : Playable T) (carries : CanSend T.read d)
    (low : T.read.nonce x < responseTries) (ready : Ready T r (draw T r))
    (wins : WinsAt (Send E) 4 (T.check x (draw T r) w) T.costs.length 0
      fun o _ _ => ∃ (ρ : List E) (θ : E), ρ.length = 17 ∧ o = some (ρ, θ, θ * mle ρ (packed w))) :
    ∃ y, T.read.nonce y < responseTries ∧ Received₅ s w (d y) ∧ Pass T.start T.finish x y
      (Handoff T d Data.commit₅ (fun z => z.row₅.tensor z.scale₅)) := by
  let held := (commitSource (Key.ofSetup s trace₅.shape)
    (traceSource (by decide : 4 * 16 = trace₅.shape.innerDegree) (packed w : ℕ → E))).1
  refine handoff T d Data.commit₅ (fun z => z.row₅.tensor z.scale₅) play carries low ready wins
    {d x with commit₅ := held} (Received₅ s w) ?_
  rintro _ ⟨ρ, θ, len, rfl⟩
  obtain ⟨row, eq, hv⟩ := shortExists (a := 5) (c := 9) (k := 3) len (θ * mle ρ (packed w))
  let claim := honestTraceClaim (by decide : 4 * 16 = trace₅.shape.innerDegree)
    (Key.ofSetup s trace₅.shape) (OpeningKey.ofSetup s trace₅.opening) (packed w)
    (List.ofFn row.block) (List.ofFn row.position) (List.ofFn row.pack) θ
  refine ⟨{d x with row₅ := row, scale₅ := θ, commit₅ := held, opening₅ := claim.openPayload},
    ?_, rfl, ?_⟩
  · change some (row.short, θ, row.value) = _
    rw [eq, hv]
  · change row.trace (m := 16) rfl held claim.openPayload θ = claim
    unfold Row.trace
    rw [hv, ← eq]
    rfl

theorem passToL (s : Supply) (play : Playable T) (carries : CanSend T.read d)
    (low : T.read.nonce x < responseTries) (ready : Ready T r (draw T r))
    (wins : WinsAt (Send E) 4 (T.check x (draw T r) w) T.costs.length 0
      fun o _ _ => ∃ (ρ : List E) (θ : E), ρ.length = 16 ∧ o = some (ρ, θ, θ * mle ρ (packed w))) :
    ∃ y, T.read.nonce y < responseTries ∧ ReceivedL s w (d y) ∧ Pass T.start T.finish x y
      (Handoff T d Data.state (fun z => z.rowL.tensor z.scaleL)) := by
  let held := fun j => (Key.ofSetup s terminal).inner.mulVec (finalSource E w j)
  refine handoff T d Data.state (fun z => z.rowL.tensor z.scaleL) play carries low ready wins
    {d x with state := held} (ReceivedL s w) ?_
  rintro _ ⟨ρ, θ, len, rfl⟩
  obtain ⟨row, eq, hv⟩ := shortExists (a := 5) (c := 8) (k := 3) len (θ * mle ρ (packed w))
  let partials := fun i => traceContract (subfield (E := E)
    (by decide : 4 * 16 = terminal.innerDegree)).toRingHom
    (fun j : Fin terminal.blockLength => eqAt (List.ofFn row.position) j)
    (gadget terminal.sourceBase (finalSource E w i))
  refine ⟨{d x with rowL := row, scaleL := θ, state := held, partials := partials}, ?_,
    rfl, rfl, rfl, ?_⟩
  · change some (row.short, θ, row.value) = _
    rw [eq, hv]
  · change row.value = θ * mle row.short (packed w)
    rw [hv, eq]

end
end ProtogaLattice.Akita.Fresh24.W24Link
