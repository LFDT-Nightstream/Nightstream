import W24CreateReplay
import W24ShortDigestSHA

set_option autoImplicit false
set_option maxRecDepth 4096
set_option synthInstance.maxSize 512
set_option maxHeartbeats 550000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable {l : Ledger} (r : Registration l) (raw : ByteArray)

def Accepts : Prop :=
  ∃ o : Opening l, readOpening l raw = some o ∧
    o.body.Checked (r.statement o.packet.entry).rows o.challenges ∧
    o.replay r.schedule = .verdict .accept

theorem accepts_iff (y : W24Link.Coupling.Y) :
    Accepts r raw ↔ ∃ o : Opening l,
      Parsed l raw ⟨o.packet.entry.claims, o.packet.bytes⟩ ∧
      proofInputs o.packet.bytes = some o.packet.entry.inputs ∧
      check l.tx (endpoints l ⟨o.packet.entry.claims, o.packet.bytes⟩) = true ∧
      Factored.Small.compact (r.statement o.packet.entry) o.packet.bytes = some o.body ∧
      o.body.Checked (r.statement o.packet.entry).rows o.challenges ∧
      verifyProof { (o.typed r).publicFor o.challenges y with
        sponge := Duplex.empty, digest := Keccak.sha3_256 } (o.typed r).proof = .verdict .accept := by
  apply exists_congr
  intro o
  rw [readOpening_iff r, checked_iff, Opening.replay_eq r o y, and_assoc, and_assoc, and_assoc]

theorem Opening.checked_iff (o : Opening l) :
    let rows := (r.statement o.packet.entry).rows
    let d := o.challenges
    o.body.Checked rows d ↔
      (∀ g, o.body.last d g =
        Exec.IVC.DirectFresh.terminal (rows.batches g) (o.body.result rows d g) o.body.named) ∧
      (o.body.scalarBatch d).2 = o.body.value * o.body.weight rows d := Iff.rfl

namespace Responses

open Replayer

/- Adapted from SuperNeo #296, 68b0b0d, Replay/VerifierRunTwin.lean (Apache-2.0). -/

private def SameAt {α : Type} (m : ReplayM α) (s : Replayer) (d : Duplex) : Prop :=
  ∃ out, (m.run).run { s with sponge := d } =
    (((m.run).run s).1, { ((m.run).run s).2 with sponge := out })

private def Independent {α : Type} (m : ReplayM α) := ∀ s d, SameAt m s d

private theorem bindAt {α β : Type} {m : ReplayM α} {f : α → ReplayM β} {s : Replayer} {d : Duplex}
    (hm : SameAt m s d) (hf : ∀ a, Independent (f a)) : SameAt (m >>= f) s d := by
  obtain ⟨out, eq⟩ := hm
  unfold SameAt
  rw [run_bind, run_bind, eq]
  rcases (m.run).run s with ⟨_ | a, next⟩
  · exact ⟨out, rfl⟩
  · exact hf a next out

private theorem independent_bind {α β : Type} {m : ReplayM α} {f : α → ReplayM β}
    (hm : Independent m) (hf : ∀ a, Independent (f a)) : Independent (m >>= f) :=
  fun s d => bindAt (hm s d) hf

private theorem independent_pure {α : Type} (a : α) : Independent (pure a : ReplayM α) :=
  fun _ d => ⟨d, rfl⟩

private theorem independent_throw {α : Type} (e : Stop) : Independent (throw e : ReplayM α) :=
  fun _ d => ⟨d, rfl⟩

private theorem independent_modify {g : Replayer → Replayer}
    (h : ∀ s d, g {s with sponge := d} = {g s with sponge := d}) :
    Independent (modify g : ReplayM Unit) :=
  fun s d => ⟨d, congrArg (Prod.mk (Except.ok () : Except Stop Unit)) (h s d)⟩

private theorem independent_reads {α β : Type} (g : Replayer → β)
    (h : ∀ s d, g {s with sponge := d} = g s)
    {f : β → ReplayM α} (hf : ∀ b, Independent (f b)) : Independent (get >>= fun s => f (g s)) := by
  intro s d
  unfold SameAt
  change ∃ out, ((f (g {s with sponge := d})).run).run {s with sponge := d} = _
  rw [h]
  exact hf (g s) s d

private theorem independent_read {α : Type} (g : Replayer → α)
    (h : ∀ s d, g {s with sponge := d} = g s) :
    Independent (get >>= fun s => pure (g s) : ReplayM α) :=
  independent_reads g h independent_pure

private theorem independent_mapM {α β : Type} {f : α → ReplayM β} (each : ∀ a, Independent (f a)) :
    ∀ l : List α, Independent (l.mapM f)
  | [] => independent_pure _
  | a :: l => by
      rw [List.mapM_cons]
      exact independent_bind (each a) fun _ =>
        independent_bind (independent_mapM each l) fun _ => independent_pure _

private theorem independent_foldlM {α β : Type} {f : β → α → ReplayM β}
    (each : ∀ b a, Independent (f b a)) :
    ∀ (l : List α) (b : β), Independent (l.foldlM f b)
  | [], _ => independent_pure _
  | a :: l, b => by
      rw [List.foldlM_cons]
      exact independent_bind (each b a) fun c => independent_foldlM each l c

private theorem independent_recorded (key : Key) : Independent (recorded key) :=
  independent_read (fun s => recordedIn s key) fun _ _ => rfl

private theorem independent_first (key : Key) : Independent (first key) :=
  independent_read (fun s => firstIn s key) fun _ _ => rfl

private theorem independent_fieldsOf (key : Key) : Independent (fieldsOf key) :=
  independent_read (fun s => (s.fields.get? key).getD #[]) fun _ _ => rfl

private theorem independent_pointBefore (before : Before) : Independent (pointBefore before) :=
  independent_read (fun s => pointIn s before) fun _ _ => rfl

private theorem independent_absorb (bytes : ByteArray) : Independent (absorb bytes) :=
  fun _ d => ⟨d.absorb bytes, rfl⟩

private theorem independent_record (key : Key) (values : Array Ext) : Independent (record key values) :=
  independent_modify fun _ _ => rfl

private theorem independent_message (i : ℕ) (messages : Array Message) :
    Independent (message i messages) := by
  intro s d
  refine ⟨d, ?_⟩
  rw [run_message, run_message]
  cases messages[s.next]? <;> rfl

private theorem independent_decodeExts (bytes : ByteArray) : Independent (step.decodeExts bytes) := by
  unfold step.decodeExts
  exact independent_pure _

local macro "native_independent" : tactic => `(tactic| repeat' (first
  | with_reducible exact independent_pure _ | with_reducible exact independent_throw _
  | with_reducible exact independent_absorb _ | with_reducible exact independent_message _ _
  | with_reducible exact independent_recorded _ | with_reducible exact independent_first _
  | with_reducible exact independent_fieldsOf _ | with_reducible exact independent_pointBefore _
  | with_reducible exact independent_record _ _
  | with_reducible exact independent_mapM (fun _ => independent_recorded _) _
  | with_reducible exact independent_decodeExts _
  | ((with_reducible refine independent_modify fun _ _ => ?_) <;> rfl)
  | ((with_reducible refine independent_read _ fun _ _ => ?_) <;> rfl)
  | refine independent_bind ?_ fun _ => ?_
  | split))

private theorem independent_stage2Of (pub : Public) (level : ℕ) (F : Fold) :
    Independent (stage2Of pub level F) := by
  unfold stage2Of
  native_independent

private theorem independent_value (pub : Public) (key : Key) (v : Value) : Independent (value pub key v) := by
  cases v with
  | recorded keys =>
      exact independent_bind (independent_foldlM (fun _ _ => independent_bind (independent_recorded _) fun _ =>
        independent_pure _) keys _) fun _ => independent_pure _
  | fused F =>
      simp only [value]
      refine independent_bind (independent_stage2Of pub _ F) fun _ => ?_
      native_independent
  | _ => simp only [value]; native_independent

private theorem independent_weightsOf (weights : Weights) : Independent (weightsOf weights) := by
  cases weights <;> simp only [weightsOf] <;> native_independent

private theorem independent_holds (pub : Public) (check : Check) : Independent (holds pub check) := by
  cases check <;> simp only [holds]
  · native_independent
  · refine independent_bind (independent_first _) fun _ => independent_bind (independent_weightsOf _) fun _ =>
      independent_bind (independent_recorded _) fun _ => independent_pure _
  all_goals native_independent

private theorem independent_checkWith (pub : Public) (i : ℕ) (key : Key) (check : Check)
    (out : Option StageOut) : Independent (checkWith pub i key check out) := by
  cases out with
  | some out => simp only [checkWith]; native_independent
  | none =>
      simp only [checkWith]
      refine independent_bind (independent_holds pub check) fun _ => ?_
      native_independent

private theorem independent_checkStep (pub : Public) (i : ℕ) (key : Key) (check : Check) :
    Independent (checkStep pub i key check) :=
  independent_reads (fun s => stageValue pub s check) (fun _ _ => by cases check <;> rfl)
    fun out => independent_checkWith pub i key check out

private theorem independent_draw (i level group : ℕ) (G : FoldGroup) (bytes : ByteArray) :
    Independent (Replayer.draw i level group G bytes) := by
  unfold Replayer.draw
  native_independent

private theorem independent_terminalWith (i level : ℕ) (r : Option (Except String TerminalValues)) :
    Independent (terminalWith i level r) := by
  rcases r with _ | _ | _ <;> simp only [terminalWith] <;> native_independent

private theorem same_squeeze (s : Replayer) (d : Duplex) (n : ℕ)
    (same : (s.sponge.squeeze n).1 = (d.squeeze n).1) : SameAt (squeeze n) s d := by
  refine ⟨(d.squeeze n).2, ?_⟩
  simp only [run_squeeze, same]

private theorem after_message {i : ℕ} {ms : Array Message} {f : Message → ReplayM Unit}
    {s : Replayer} {d : Duplex}
    (hf : ∀ m, ms[s.next]? = some m → SameAt (f m) {s with next := s.next + 1} d) :
    SameAt (message i ms >>= f) s d := by
  unfold SameAt
  simp only [run_bind, run_message]
  cases found : ms[s.next]? with
  | none => exact ⟨d, rfl⟩
  | some m => exact hf m found

private theorem after_absorb {b : ByteArray} {f : Unit → ReplayM Unit} {s : Replayer} {d : Duplex}
    (hf : SameAt (f ()) {s with sponge := s.sponge.absorb b} (d.absorb b)) :
    SameAt (absorb b >>= f) s d := by
  unfold SameAt
  simp only [run_bind, run_absorb]
  exact hf

def AtStep (s : Replayer) (d : Duplex) (ms : Array Message) : Op → Prop
  | .work _ _ bits => bits ≠ 0 → ∀ m nonce canonical, ms[s.next]? = some m →
      m.data = .nonce nonce canonical → (canonical ∧ nonce < 2 ^ (bits + 7)) →
      ((s.sponge.absorb (le64 nonce)).squeeze 8).1 = ((d.absorb (le64 nonce)).squeeze 8).1
  | .challenge _ count =>
      (s.sponge.squeeze (poolBytes (2 * count))).1 = (d.squeeze (poolBytes (2 * count))).1
  | .squeeze _ _ group =>
      (s.sponge.squeeze group.messageBytes).1 = (d.squeeze group.messageBytes).1
  | _ => True

private theorem same_step (pub : Public) (proof : ByteArray) (ms : Array Message) (i : ℕ)
    (op : Op) (s : Replayer) (d : Duplex) (same : AtStep s d ms op) :
    SameAt (step pub proof ms i op) s d := by
  cases op with
  | work site level bits =>
      by_cases zero : bits = 0
      · simp only [step, zero, ↓reduceIte]
        exact independent_pure _ _ _
      simp only [step, zero, ↓reduceIte]
      refine after_message fun m found => ?_
      split
      · rename_i nonce canonical data
        split
        · rename_i valid
          refine after_absorb (bindAt (same_squeeze _ _ _ (same zero m nonce canonical found data valid))
            (fun _ => by native_independent))
        · exact ⟨d, rfl⟩
      · exact independent_throw _ _ _
  | challenge key count =>
      simp only [step]
      exact bindAt (same_squeeze _ _ _ same) fun _ => by native_independent
  | squeeze level group G =>
      simp only [step]
      exact bindAt (same_squeeze _ _ _ same) (independent_draw i level group G)
  | absorb key v =>
      simp only [step]
      exact independent_bind (independent_value pub key v) (fun _ => by native_independent) s d
  | check key check => exact independent_checkStep pub i key check s d
  | terminal level =>
      exact independent_reads (fun s => terminalValue pub s level) (fun _ _ => rfl)
        (independent_terminalWith i level) s d
  | _ =>
      refine (?_ : Independent _) s d
      simp only [step]
      native_independent

variable (pub : Public) (proof : ByteArray) (ms : Array Message)

def Along : List (Op × ℕ) → Replayer → Replayer → Prop
  | [], _, _ => True
  | x :: xs, s, t =>
    let m := step pub proof ms x.2 x.1
    AtStep s t.sponge ms x.1 ∧
      ∀ u v, (m.run).run s = (.ok (), u) → (m.run).run t = (.ok (), v) →
        Along xs u v

private theorem same_run (ops : List (Op × ℕ)) (s : Replayer) (d : Duplex)
    (same : Along pub proof ms ops s {s with sponge := d}) :
    (runFrom pub proof ms ops s).1 = (runFrom pub proof ms ops {s with sponge := d}).1 := by
  induction ops generalizing s d with
  | nil => rfl
  | cons x xs ih =>
    rw [Along] at same
    obtain ⟨out, eq⟩ := same_step pub proof ms x.2 x.1 s d same.1
    rw [runFrom_cons, runFrom_cons, eq]
    rcases found : ((step pub proof ms x.2 x.1).run).run s with ⟨_ | ⟨⟩, next⟩
    · rfl
    · rw [found] at eq
      exact ih next out (same.2 _ _ found eq)

/-- Only the requests reached on the decoded proof need matching replies. -/
def Agree : Prop :=
  pub.shaped = true → ∀ ops, script pub.sealed.layout pub.sealed.plan = .ok ops →
    ∀ messages rest, Replay.decode ops proof = .ok (messages, rest) →
      Along pub.sealed proof messages ops.zipIdx.toList
        (channelStart (pub.sealed.withSponge Duplex.empty)) (channelStart pub.sealed)

theorem verify_eq (same : Agree pub proof) :
    verifyProof (pub.withSponge Duplex.empty) proof = verifyProof pub proof := by
  unfold verifyProof
  change (if pub.shaped then runProof (pub.sealed.withSponge Duplex.empty) proof else _) = _
  split
  · rename_i shaped
    unfold runProof
    have layout : (pub.sealed.withSponge Duplex.empty).layout = pub.sealed.layout := rfl
    have plan : (pub.sealed.withSponge Duplex.empty).plan = pub.sealed.plan := rfl
    rw [layout, plan]
    cases scripted : script pub.sealed.layout pub.sealed.plan with
    | error => rfl
    | ok ops =>
      simp only [verifyBytes]
      rcases decoded : Replay.decode ops proof with error | ⟨messages, rest⟩
      · rfl
      have ran := same_run pub.sealed proof messages ops.zipIdx.toList
        (channelStart (pub.sealed.withSponge Duplex.empty)) (channelStart pub.sealed).sponge
        (same shaped _ scripted _ _ decoded)
      simp only [verdict, replay_stop, runFrom_withSponge, ran]
      rfl
  · rfl

end Responses

noncomputable section

variable (fs : Short.Oracle (Entry l))

/-- Compare a single decoded opening with one run of the short verifier. -/
def Opening.Agrees (o : Opening l) : Prop :=
  let x := o.typed r
  let d := W24Link.PrefixLaw.decode ((Short.first x).run fs)
  let y := (Short.second x d).run fs
  d = o.challenges ∧ Responses.Agree ((x.publicFor d y).withDigest Keccak.sha3_256) x.proof

attribute [local irreducible] Exec.Circuit.CompactLane.rowsOf Exec.Circuit.CompactLane.slotOn
attribute [local irreducible] Exec.Circuit.CompactLane.slotFC Programs.whole

private theorem statement_eq (p : Programs l) (a b : Registration l)
    (ha : a.toPrograms = p) (hb : b.toPrograms = p) (e : Entry l) :
    a.statement e = b.statement e := by
  cases a
  cases b
  cases ha
  cases hb
  rfl

theorem same_statement (e : Entry l) :
    (bindSession r).statement e = r.statement e :=
  statement_eq r.toPrograms (bindSession r) r (by cases r; rfl) rfl e

private theorem registry_eq (e : Entry l) :
    (bindSession r).protocol.registry e = r.statement e :=
  same_statement r e

attribute [local irreducible] Factored.Small.compact Bytes.array Raw.Input.publicFor
attribute [local irreducible] Factored.Argument.Checked verifyProof Opening.challenges

private theorem read_some {α : Type} (x : α) (P : α → Prop) :
    (∃ y, some x = some y ∧ P y) ↔ P x := by
  simp

theorem Opening.reads_iff (o : Opening l)
    (parsed : Factored.Small.compact ((bindSession r).protocol.registry o.packet.entry)
      o.packet.bytes = some o.body)
    (same : o.Agrees r fs) :
    Short.ReadsBytes (bindSession r).protocol o.packet fs (fun x => Short.tag (Keccak.sha3_256 x)) ↔
      o.body.Checked (r.statement o.packet.entry).rows o.challenges ∧
      o.replay r.schedule = .verdict .accept := by
  have packed : (fun x => Bytes.array (Short.tag (Keccak.sha3_256 x))) = Keccak.sha3_256 :=
    funext fun x => Short.array_tag _ (Short.sha_size x)
  unfold Short.ReadsBytes
  simp only [parsed, registry_eq r o.packet.entry, packed]
  refine (read_some o.body _).trans ?_
  let x := o.typed r
  let d := W24Link.PrefixLaw.decode ((Short.first x).run fs)
  let y := (Short.second x d).run fs
  change o.body.Checked (r.statement o.packet.entry).rows d ∧
    verifyProof ((x.publicFor d y).withDigest Keccak.sha3_256) x.proof = .verdict .accept ↔ _
  have hd : d = o.challenges := same.1
  have eq := Responses.verify_eq ((x.publicFor d y).withDigest Keccak.sha3_256) x.proof same.2
  rw [← eq, Opening.replay_eq r o y, ← hd]
  rfl

theorem accepts_iff_reads (same : ∀ o : Opening l, readOpening l raw = some o → o.Agrees r fs) :
    Accepts r raw ↔ ∃ p, checked l raw = some p ∧
      Short.ReadsBytes (bindSession r).protocol p fs (fun x => Short.tag (Keccak.sha3_256 x)) := by
  constructor
  · rintro ⟨o, read, ok⟩
    obtain ⟨found, parsed⟩ := (readOpening_iff (bindSession r) raw o).mp read
    exact ⟨_, found, (o.reads_iff r fs parsed (same o read)).mpr ok⟩
  · rintro ⟨p, found, reads⟩
    obtain ⟨body, parsed, _⟩ := id reads
    let o : Opening l := ⟨p, body⟩
    have read := (readOpening_iff (bindSession r) raw o).mpr ⟨found, parsed⟩
    exact ⟨o, read, (o.reads_iff r fs parsed (same o read)).mp reads⟩

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.accepts_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Opening.checked_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.verify_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Opening.reads_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.accepts_iff_reads
