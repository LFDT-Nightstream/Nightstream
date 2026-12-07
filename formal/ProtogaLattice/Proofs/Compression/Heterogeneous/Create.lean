import ProtogaLattice.Proofs.Compression.Heterogeneous.Fresh
import ProtogaLattice.Implementation.Compression.Piecewise.Wire
import ProtogaLattice.Implementation.Nebula.Circuit.JoinedCells
import ProtogaLattice.Implementation.Nebula.Circuit.LaneBlock

/-!
# Joint extraction of the linked create runs

The two Medium circuits supply adjacent pieces. The interleaving supplies one piece.
The joined-cell application refines memory on each piece's native geometry.
The wire theorem compares the ideal outcome with the five decoded public statements.
Concrete package and codec registration and the real Akita reduction are separate premises
of a theorem about the production verifier.
-/

namespace ProtogaLattice.Exec.IVC.HeterogeneousCreate

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory ProtogaLattice.Exec.Memory
  ProtogaLattice.Compression.Game HeterogeneousFresh
open Fin.CommRing Circuit

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => fieldModulus

structure Run (cols : ℕ) where
  plan : Plan
  app : PortApp plan.toGeometry
  cells : CellBlock Q
  n : ℕ
  spans : List Span
  colFits : 4 + 4 < 2 ^ cols
  slot : 0 < n
  fieldValid : plan.toGeometry.FieldValid
  planValid : plan.Valid
  reads : cells.ReadsView plan.toGeometry app
  laneFits : Circuit.V1LaneFits colFits
    (Circuit.Block.ofCells (MemoryApp.joinCells plan.toGeometry app n cells)) spans

namespace Run

variable {cols : ℕ} (R : Run cols)

abbrev block : Circuit.Block Q 4 :=
  Circuit.Block.ofCells (MemoryApp.joinCells R.plan.toGeometry R.app R.n R.cells)

def lane (seed : List UInt8) : LaneIVC Q 2 64 64 17 6 19 cols 4 3 1 :=
  v1LaneIVC R.colFits seed R.block R.spans

abbrev model := MemoryApp.joinedModel R.plan.toGeometry R.app R.cells
abbrev binding := MemoryApp.blockBinding R.plan.toGeometry R.app
abbrev read := MemoryApp.joinedRead R.plan.toGeometry R.app R.n R.cells
abbrev startWords := carryVector (startCarry (context R.plan))
abbrev claim := MemoryClaim (Fin R.app.width → F) (Fin 42 → F) Digest

structure Checked (steps : ℕ) where
  start : Digest
  final : Digest
  claim : R.claim
  checks : ClaimChecks (context R.plan) R.binding R.startWords R.n steps start final claim

noncomputable def memoryData (seed : List UInt8) {steps : ℕ} (m : R.Checked steps) :
    PieceMemoryData (Fin 3 → F) Digest (Fin R.app.width → F) (Fin 42 → F) (R.lane seed).types where
  scheme := (R.lane seed).scheme
  ctx := context R.plan
  app := R.model
  binding := R.binding
  n := R.n
  read := R.read
  Reach := Reach R.plan.toGeometry
  startWords := R.startWords
  initial := m.start
  final := m.final
  claim := m.claim
  planValid := R.planValid
  refines := MemoryApp.joinCells_refines R.n R.plan R.app R.cells R.fieldValid R.reads R.slot
  startDecode := MemoryApp.start_decode R.plan R.app R.fieldValid

def CarryLink (m : R.Checked 2) (a b : Fin (4 + R.block.k) → F) : Prop :=
  (R.read a).output = (R.read b).input ∨
    R.binding.Collision (R.read a).input (m.claim.initial, R.startWords) ∨
    R.binding.Collision (R.read a).output (R.read b).input

theorem carryLink (seed : List UInt8) (m : R.Checked 2) (mid : Digest)
    {a b : (R.lane seed).types.Witness}
    (ha : evidenceValid (R.lane seed).scheme m.start mid (.inl a))
    (hb : evidenceValid (R.lane seed).scheme mid m.final (.inl b)) :
    R.CarryLink m a b := by
  let data := R.memoryData seed m
  have inputDigest := (data.refines.opens _ _ ha.1).symm.trans m.checks.start
  rcases R.binding.eq_or_collision (x := (R.read a).input)
      (y := (m.claim.initial, R.startWords)) inputDigest with same | collision
  · have carry : (R.read a).carryIn = R.startWords := congrArg Prod.snd same
    have reach : Reach R.plan.toGeometry (R.binding.decode (R.read a).carryIn) := by
      rw [carry, MemoryApp.start_decode R.plan R.app R.fieldValid]
      exact data.refines.start
    obtain ⟨holds, _⟩ := data.refines.holds m.start a ha.1 reach
    have hOut := holds.stateOut.symm.trans ha.2
    have hIn := (data.refines.opens _ _ hb.1).symm
    rcases R.binding.eq_or_collision (x := (R.read a).output)
        (y := (R.read b).input) (hOut.trans hIn.symm) with same | collision
    · exact Or.inl same
    · exact Or.inr (Or.inr collision)
  · exact Or.inr (Or.inl collision)

theorem twoPieces (seed : List UInt8) (m : R.Checked 2) (mid : Digest)
    {a b : (R.lane seed).types.Witness}
    (ha : evidenceValid (R.lane seed).scheme m.start mid (.inl a))
    (hb : evidenceValid (R.lane seed).scheme mid m.final (.inl b)) :
    PieceMemoryOutcome (R.memoryData seed m) [a, b] :=
  twoPieces_attests (R.lane seed).scheme R.planValid (R.memoryData seed m).refines
    (R.memoryData seed m).startDecode ha.1 ha.2 hb.1 hb.2 m.checks

theorem onePiece (seed : List UInt8) (m : R.Checked 1)
    {w : (R.lane seed).types.Witness}
    (h : evidenceValid (R.lane seed).scheme m.start m.final (.inl w)) :
    PieceMemoryOutcome (R.memoryData seed m) [w] :=
  attests_or_collision (R.lane seed).scheme R.planValid (R.memoryData seed m).refines
    (R.memoryData seed m).startDecode ⟨h.1, trivial⟩ h.2 m.checks

def wireDigest (state : List F) (words : Fin 42 → F) : Digest :=
  fun i => (stateWords state (List.ofFn words)).getD i 0

noncomputable def wireStart (seed : List UInt8) (initial : List F) : PieceWire.Start Digest Q :=
  ⟨(R.lane seed).scheme.key, initial, R.startWords, R.app.width, R.n, R.plan.n, R.plan.sMax⟩

theorem readState {xs : List F} {w : ℕ} (size : xs.length = w) :
    List.ofFn (fun i : Fin w => xs.getD i.val 0) = xs := by
  apply List.ext_getElem
  · simp [size]
  · intro i _ hi
    simp only [List.getElem_ofFn]
    rw [List.getD_eq_getElem _ _ hi]

noncomputable def ofWire (seed : List UInt8) {steps : ℕ} (initial : List F)
    (c : PieceWire.Claim Q) (checked : PieceWire.ClaimChecks wireDigest (R.wireStart seed initial) c)
    (stepCount : c.steps.toNat = steps) : R.Checked steps := by
  let claim : R.claim := ⟨fun j => initial.getD j.val 0, fun j => c.finalState.getD j.val 0,
    c.finalWords, c.segments.toNat, (c.finalWords 2).val, readDigest c.finalWords 38 (by decide)⟩
  have holds : ClaimChecks (context R.plan) R.binding R.startWords R.n steps c.z0 c.zn claim := by
    obtain ⟨len₀, lenₙ, h₀, hₙ, closed, lower, upper, count, index⟩ := checked
    refine ⟨?_, ?_, closed, ⟨lower, upper⟩, ?_, index, rfl, rfl⟩
    · change initial.length = R.app.width at len₀
      change c.z0 = wireDigest (List.ofFn fun j : Fin R.app.width => initial.getD j.val 0) R.startWords
      rw [readState len₀]
      exact h₀
    · change c.finalState.length = R.app.width at lenₙ
      change c.zn = wireDigest (List.ofFn fun j : Fin R.app.width => c.finalState.getD j.val 0) c.finalWords
      rw [readState lenₙ]
      exact hₙ
    · change steps * R.n = c.segments.toNat * R.plan.n
      rw [← stepCount]
      exact count
  exact ⟨c.z0, c.zn, claim, holds⟩

end Run

structure Create where
  seed : List UInt8
  coord : Run 22
  utxo : Run 22
  interleaving : Run 21

namespace Create

variable (C : Create)

def columns (c : Fin 5) : ℕ := if c.val = 4 then 21 else 22

def runFor (c : Fin 5) : Run (columns c) :=
  Fin.cases C.coord (fun j => Fin.cases C.coord (fun j =>
    Fin.cases C.utxo (fun j => Fin.cases C.utxo (fun j =>
      Fin.cases C.interleaving (fun i => i.elim0) j) j) j) j) c

def lanes (c : Fin 5) : LaneIVC Q 2 64 64 17 6 19 (columns c) 4 3 1 :=
  (C.runFor c).lane C.seed

def read (c : Fin 5) : (C.lanes c).Layout :=
  let r := C.runFor c
  v1LaneLayout r.colFits C.seed r.block r.spans

theorem circuitSound (c : Fin 5) : (C.lanes c).FPrimeSound (C.read c) :=
  Circuit.laneFprime_v1_sound _ _ _ _ (C.runFor c).laneFits

noncomputable def profile (layout : Compress.Layout 5) (zeros : ℕ) : Profile (ℓ₀ := 6) C.lanes :=
  Profile.ofSeed C.seed (fun _ => rfl) layout 5 4 2 zeros

structure Checked where
  coord : C.coord.Checked 2
  utxo : C.utxo.Checked 2
  interleaving : C.interleaving.Checked 1
  midpoint0 : Digest
  midpoint1 : Digest

private def starts (m : C.Checked) : Fin 5 → Digest :=
  ![m.coord.start, m.midpoint0, m.utxo.start, m.midpoint1, m.interleaving.start]

private def ends (m : C.Checked) : Fin 5 → Digest :=
  ![m.midpoint0, m.coord.final, m.midpoint1, m.utxo.final, m.interleaving.final]

def Matches (m : C.Checked) (o : Profile.Outcome (ℓ₀ := 6) C.lanes) : Prop :=
  ∀ c, (o.1 c).z0 = C.starts m c ∧ (o.1 c).zn = C.ends m c

def Joined (m : C.Checked) (e : ∀ c, OneStepEvidence (C.lanes c).types) : Prop :=
  (∃ a b u v w, e 0 = .inl a ∧ e 1 = .inl b ∧ e 2 = .inl u ∧ e 3 = .inl v ∧ e 4 = .inl w ∧
    C.coord.CarryLink m.coord a b ∧ C.utxo.CarryLink m.utxo u v ∧
    PieceMemoryOutcome (C.coord.memoryData C.seed m.coord) [a, b] ∧
    PieceMemoryOutcome (C.utxo.memoryData C.seed m.utxo) [u, v] ∧
    PieceMemoryOutcome (C.interleaving.memoryData C.seed m.interleaving) [w]) ∨
  ∃ c x y, e c = .inr (x, y) ∧ x ≠ y ∧ (C.lanes c).scheme.hash x = (C.lanes c).scheme.hash y

theorem join (m : C.Checked) {o : Profile.Outcome (ℓ₀ := 6) C.lanes} (aligned : C.Matches m o)
    (e : ∀ c, OneStepEvidence (C.lanes c).types)
    (valid : ∀ c, evidenceValid (C.lanes c).scheme (o.1 c).z0 (o.1 c).zn (e c)) :
    C.Joined m e := by
  have atEndpoint : ∀ c, evidenceValid (C.lanes c).scheme (C.starts m c) (C.ends m c) (e c) :=
    fun c => (aligned c).1 ▸ (aligned c).2 ▸ valid c
  by_cases collision : ∃ c x y, e c = .inr (x, y)
  · obtain ⟨c, x, y, h⟩ := collision
    have proof := atEndpoint c
    rw [h] at proof
    exact Or.inr ⟨c, x, y, h, proof.1, proof.2⟩
  · have step : ∀ c, ∃ w, e c = .inl w := by
      intro c
      rcases h : e c with w | ⟨x, y⟩
      · exact ⟨w, rfl⟩
      · exact (collision ⟨c, x, y, h⟩).elim
    obtain ⟨a, ha⟩ := step 0
    obtain ⟨b, hb⟩ := step 1
    obtain ⟨u, hu⟩ := step 2
    obtain ⟨v, hv⟩ := step 3
    obtain ⟨w, hw⟩ := step 4
    exact Or.inl ⟨a, b, u, v, w, ha, hb, hu, hv, hw,
      C.coord.carryLink C.seed m.coord m.midpoint0 (ha ▸ atEndpoint 0) (hb ▸ atEndpoint 1),
      C.utxo.carryLink C.seed m.utxo m.midpoint1 (hu ▸ atEndpoint 2) (hv ▸ atEndpoint 3),
      C.coord.twoPieces C.seed m.coord m.midpoint0 (ha ▸ atEndpoint 0) (hb ▸ atEndpoint 1),
      C.utxo.twoPieces C.seed m.utxo m.midpoint1 (hu ▸ atEndpoint 2) (hv ▸ atEndpoint 3),
      C.interleaving.onePiece C.seed m.interleaving (hw ▸ atEndpoint 4)⟩

def Failed (P : Profile (ℓ₀ := 6) C.lanes)
    (s : Strategy (Profile.Result (ℓ₀ := 6) C.lanes)) (queries : ℕ)
    (t : Draws s (restore P.game queries [])) : Prop :=
  ∃ o, play s (restore P.game queries []) t = some (some o) ∧ ∃ m : C.Checked, C.Matches m o ∧
    ¬ ∃ e, P.extractOn C.read s queries t = some e ∧ C.Joined m e

theorem extraction_common_tape (P : Profile (ℓ₀ := 6) C.lanes)
    {ε : ℝ} (nonneg : 0 ≤ ε) (fits : P.Fits ε)
    (s : Strategy (Profile.Result (ℓ₀ := 6) C.lanes)) (queries : ℕ) :
    let g := restore P.game queries []
    (Nat.card {t : Draws s g // C.Failed P s queries t} : ℝ) ≤
      queries * ε * Nat.card (Draws s g) := by
  dsimp only
  refine le_trans ?_ (P.extraction_common_tape nonneg fits C.read C.circuitSound s queries)
  exact_mod_cast Nat.card_le_card_of_injective
    (fun t : {t // C.Failed P s queries t} => (⟨t.val, by
      obtain ⟨o, accepted, m, aligned, failed⟩ := t.property
      refine ⟨o, accepted, fun valid => failed ?_⟩
      exact ⟨_, P.extractOn_of_accepts C.read s queries t.val accepted,
        C.join m aligned (P.evidence C.read o) valid⟩⟩ :
          {t // P.Failed C.read (play s (restore P.game queries []) t)}))
    (fun _ _ h => Subtype.ext (congrArg
      (fun t : {t // P.Failed C.read (play s (restore P.game queries []) t)} => t.val) h))

section Wire

variable {Meta : Type} {codec : PieceWire.Interfaces Meta (PieceWire.InnerProof Q)}
  {ctx : PieceWire.Context Meta Digest Q} {env : PieceWire.Envelope Meta (PieceWire.InnerProof Q) codec Q}

/-- Registration identifies the verifier's resolved starts with the circuit and plan inputs. -/
structure WireRegistration (wire : PieceWire.Checked codec ctx env) : Prop where
  digest : ctx.digest = Run.wireDigest
  coord : wire.a = C.coord.wireStart C.seed wire.a.initial
  utxo : wire.b = C.utxo.wireStart C.seed wire.b.initial
  interleaving : ctx.interleaving = C.interleaving.wireStart C.seed ctx.interleaving.initial

noncomputable def checkedOfWire (wire : PieceWire.Checked codec ctx env)
    (registered : C.WireRegistration wire) : C.Checked := by
  have counts : wire.x.steps.toNat = 2 ∧ wire.y.steps.toNat = 2 := by
    obtain ⟨_, _, _, _, _, _, _, hxs, hys, _⟩ := wire.valid
    exact ⟨hxs, hys⟩
  have checks : PieceWire.ClaimChecks Run.wireDigest (C.coord.wireStart C.seed wire.a.initial) wire.x ∧
      PieceWire.ClaimChecks Run.wireDigest (C.utxo.wireStart C.seed wire.b.initial) wire.y ∧
      PieceWire.ClaimChecks Run.wireDigest (C.interleaving.wireStart C.seed ctx.interleaving.initial) wire.z := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hx, hy, hz, _⟩ := wire.valid
    rw [registered.digest, registered.coord] at hx
    rw [registered.digest, registered.utxo] at hy
    rw [registered.digest, registered.interleaving] at hz
    exact ⟨hx, hy, hz⟩
  exact ⟨C.coord.ofWire C.seed wire.a.initial wire.x checks.1 counts.1,
    C.utxo.ofWire C.seed wire.b.initial wire.y checks.2.1 counts.2,
    C.interleaving.ofWire C.seed ctx.interleaving.initial wire.z checks.2.2 wire.interleavingShape.1,
    env.midpoint0, env.midpoint1⟩

noncomputable def publicStatements (out : Profile.Outcome (ℓ₀ := 6) C.lanes) :
    Fin 5 → PieceWire.Statement Digest Q :=
  fun c => ⟨(C.lanes c).scheme.key, (out.1 c).steps, (out.1 c).z0, (out.1 c).zn⟩

theorem wireMatches (wire : PieceWire.Checked codec ctx env) (registered : C.WireRegistration wire)
    {out : Profile.Outcome (ℓ₀ := 6) C.lanes} (same : C.publicStatements out = wire.statements) :
    C.Matches (C.checkedOfWire wire registered) out := by
  intro c
  have h := congrFun same c
  have first : C.starts (C.checkedOfWire wire registered) c = (wire.statements c).z0 := by
    fin_cases c <;> rfl
  have last : C.ends (C.checkedOfWire wire registered) c = (wire.statements c).zn := by
    fin_cases c <;> rfl
  exact ⟨(congrArg PieceWire.Statement.z0 h).trans first.symm,
    (congrArg PieceWire.Statement.zn h).trans last.symm⟩

def WireFailed (P : Profile (ℓ₀ := 6) C.lanes)
    (codec : PieceWire.Interfaces Meta (PieceWire.InnerProof Q)) (ctx : PieceWire.Context Meta Digest Q)
    (s : Strategy (Profile.Result (ℓ₀ := 6) C.lanes))
    (queries : ℕ) (t : Draws s (restore P.game queries [])) : Prop :=
  ∃ o, play s (restore P.game queries []) t = some (some o) ∧
    ∃ (bs : PieceWire.Bytes) (v : PieceWire.VerifiedBytes codec ctx bs)
      (registered : C.WireRegistration v.checked),
      C.publicStatements o = v.checked.statements ∧
      ¬ ∃ e, P.extractOn C.read s queries t = some e ∧
        C.Joined (C.checkedOfWire v.checked registered) e

/-- The ideal game binds all three logical claims on one tape, even for adaptively chosen bytes. -/
theorem extraction_wire_common_tape (P : Profile (ℓ₀ := 6) C.lanes)
    (codec : PieceWire.Interfaces Meta (PieceWire.InnerProof Q)) (ctx : PieceWire.Context Meta Digest Q)
    {ε : ℝ} (nonneg : 0 ≤ ε) (fits : P.Fits ε)
    (s : Strategy (Profile.Result (ℓ₀ := 6) C.lanes)) (queries : ℕ) :
    let g := restore P.game queries []
    (Nat.card {t : Draws s g // C.WireFailed P codec ctx s queries t} : ℝ) ≤
      queries * ε * Nat.card (Draws s g) := by
  dsimp only
  refine le_trans ?_ (C.extraction_common_tape P nonneg fits s queries)
  have sub : ∀ t, C.WireFailed P codec ctx s queries t → C.Failed P s queries t := by
    intro t ⟨o, opened, _, v, registered, same, failure⟩
    exact ⟨o, opened, C.checkedOfWire v.checked registered, C.wireMatches v.checked registered same, failure⟩
  exact_mod_cast Nat.card_le_card_of_injective
    (fun t : {t // C.WireFailed P codec ctx s queries t} =>
      (⟨t.val, sub t.val t.property⟩ : {t // C.Failed P s queries t}))
    (fun _ _ h => Subtype.ext (congrArg (fun t : {t // C.Failed P s queries t} => t.val) h))

end Wire

end Create

end ProtogaLattice.Exec.IVC.HeterogeneousCreate
