import K30RomAjtaiPacket
import K30ChangePrefixPage
import K30ChangeOpeningPage
import K30ChangeVisible

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai

open Exec Exec.IVC
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

inductive Body where
  | blank
  | witness (v : Fin 4 → E)
  | parts (p : Wire.Prefix.Parts)
  | key (v : Fin 3 → E)
  | final (x : E) (nonce : Fin 4096)
  | tower (p : Wire.Opening.Page)
  deriving Inhabited, Fintype

def reader : Extract.Reader Body where
  message M _ b j := match b with
    | .blank => Classical.arbitrary M
    | .witness v => Wire.Prefix.message v M
    | .parts p => Wire.Prefix.message (Wire.Prefix.parts p) M
    | .key v => Wire.Prefix.message v M
    | .final x _ => Wire.Prefix.message x M
    | .tower p => Wire.Opening.reader.message M p j
  nonce b := match b with
    | .final _ n => n.val
    | .tower p => Wire.Opening.reader.nonce p
    | _ => 0

theorem nonce_bound (b : Body) : reader.nonce b < 4096 := by
  cases b with
  | final _ n => exact n.isLt
  | tower p => exact Wire.Opening.nonce_bound p
  | _ => exact Nat.zero_lt_succ _

structure Certificate where
  values : Values
  rounds : Fin 29 → Fin 4 → E
  parts : Wire.Prefix.Parts
  keyRounds : Fin 25 → Fin 3 → E
  keyValue : E
  rootNonce : Fin 4096
  opening : Data
  pages : Fin 569 → Wire.Opening.Page

variable (V : Targets) (c : Certificate)

def Certificate.body (k : ℕ) : Body :=
  if h : 2 ≤ k ∧ k < 31 then .witness (c.rounds ⟨k-2, by omega⟩)
  else if k = 31 then .parts c.parts
  else if h : 32 ≤ k ∧ k < 57 then .key (c.keyRounds ⟨k-32, by omega⟩)
  else if k = 57 then .final c.keyValue c.rootNonce
  else if h : 58 ≤ k ∧ k < 627 then .tower (c.pages ⟨k-58, by omega⟩)
  else .blank

def present : Proof Body where
  state := (V,c.values)
  data i := (Wire.visible c.opening (108+i.val), c.body i.val)

theorem present_state : (present V c).state.1 = V := rfl

theorem staged (k : ℕ) (le : k ≤ 627) :
    stream (present V c) k = ⟨(V,c.values), Wire.visible c.opening (108+k), c.body k⟩ := by
  unfold stream
  rw [dite_eq_left (by omega)]
  rfl

theorem timing (A : Fresh.Key) :
    (track A reader).layer.before = 1 ∧ (track A reader).root = 57 ∧
      (track A reader).root + stages row = 627 :=
  ⟨rfl, start A reader, by rw [start]; rfl⟩

theorem initial :
    stream (present V c) 0 =
      ⟨(V,c.values), { Readers.Message.zero row with
        commit := fun g => if g = 2 then (Readers.Message.zero row : Data).commit g else c.opening.commit g },
        .blank⟩ := by
  rw [staged V c 0 (by decide)]
  have h (i : Fin 5) : ¬ Wire.commitAt i ≤ 108 := by fin_cases i <;> decide
  have o (i : Fin 5) : ¬ Wire.openAt i ≤ 108 := by fin_cases i <;> decide
  simp only [Wire.visible, Nat.add_zero, h, o, ite_false, show 108 < 109 by decide, and_true]
  rfl

theorem inverse :
    (stream (present V c) 1).opening.commit = c.opening.commit ∧
      (stream (present V c) 1).body = .blank := by
  refine ⟨?_, rfl⟩
  funext g
  rw [staged V c 1 (by decide)]
  simp [Wire.visible]

theorem witness_body (i : Fin 29) : c.body (2+i.val) = .witness (c.rounds i) := by
  unfold Certificate.body
  rw [dite_eq_left (by omega)]
  simp only [Nat.add_sub_cancel_left, Fin.eta]

theorem key_body (i : Fin 25) : c.body (32+i.val) = .key (c.keyRounds i) := by
  unfold Certificate.body
  rw [dite_eq_right (by omega), ite_eq_right (by omega), dite_eq_left (by omega)]
  simp only [Nat.add_sub_cancel_left, Fin.eta]

theorem tower_body (i : Fin 569) : c.body (58+i.val) = .tower (c.pages i) := by
  unfold Certificate.body
  rw [dite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
    ite_eq_right (by omega), dite_eq_left (by omega)]
  simp only [Nat.add_sub_cancel_left, Fin.eta]

theorem prefix_reads :
    (∀ i : Fin 29, reader.message (Fin 4 → E) (c.body (2+i.val)) 0 = c.rounds i) ∧
    reader.message (Compression.Verifier.Values E) (c.body 31) 0 = Wire.Prefix.parts c.parts ∧
    (∀ i : Fin 25, reader.message (Fin 3 → E) (c.body (32+i.val)) 0 = c.keyRounds i) ∧
    reader.message E (c.body 57) 0 = c.keyValue := by
  refine ⟨fun i => ?_, Wire.Prefix.message_eq (Wire.Prefix.parts c.parts), fun i => ?_,
    Wire.Prefix.message_eq c.keyValue⟩
  · rw [witness_body]
    exact Wire.Prefix.message_eq _
  · rw [key_body]
    exact Wire.Prefix.message_eq _

theorem tower_reads (i : Fin 569) :
    reader.nonce (c.body (58+i.val)) = Wire.Opening.reader.nonce (c.pages i) ∧
      ∀ (M : Type) [Nonempty M] (j : ℕ),
        reader.message M (c.body (58+i.val)) j = Wire.Opening.reader.message M (c.pages i) j := by
  rw [tower_body]
  exact ⟨rfl, fun _ _ _ => rfl⟩

theorem terminal : (stream (present V c) 627).opening = c.opening := by
  rw [staged V c 627 le_rfl]
  exact Wire.reveal c.opening

theorem presented_unique {d : Certificate}
    (eq : ∀ k ≤ 627, stream (present V c) k = stream (present V d) k) : c = d := by
  have bodies (k : ℕ) (le : k ≤ 627) : c.body k = d.body k := by
    have h := eq k le
    rw [staged V c k le, staged V d k le] at h
    exact congrArg Joint.Envelope.body h
  have values : c.values = d.values := congrArg (fun w => w.state.2) (eq 0 (by decide))
  have rounds : c.rounds = d.rounds := by
    funext i
    have h := bodies (2+i.val) (by omega)
    rw [witness_body, witness_body] at h
    exact Body.witness.inj h
  have parts : c.parts = d.parts := Body.parts.inj (bodies 31 (by decide))
  have keys : c.keyRounds = d.keyRounds := by
    funext i
    have h := bodies (32+i.val) (by omega)
    rw [key_body, key_body] at h
    exact Body.key.inj h
  have final : c.keyValue = d.keyValue ∧ c.rootNonce = d.rootNonce := Body.final.inj (bodies 57 (by decide))
  have opening : c.opening = d.opening := by
    rw [← terminal V c, ← terminal V d, eq 627 le_rfl]
  have pages : c.pages = d.pages := by
    funext i
    have h := bodies (58+i.val) (by omega)
    rw [tower_body, tower_body] at h
    exact Body.tower.inj h
  cases c
  cases d
  simp only [Certificate.mk.injEq]
  exact ⟨values, rounds, parts, keys, final.1, final.2, opening, pages⟩

theorem prefix_stable {d : Certificate} {k : ℕ} (early : k < 57)
    (values : c.values = d.values)
    (commit : ∀ g, (g ≠ 2 ∨ 1 ≤ k) → c.opening.commit g = d.opening.commit g)
    (rounds : ∀ i : Fin 29, 2+i.val ≤ k → c.rounds i = d.rounds i)
    (parts : 31 ≤ k → c.parts = d.parts)
    (keys : ∀ i : Fin 25, 32+i.val ≤ k → c.keyRounds i = d.keyRounds i) :
    stream (present V c) k = stream (present V d) k := by
  have body : c.body k = d.body k := by
    unfold Certificate.body
    split
    · exact congrArg Body.witness (rounds _ (by simp; omega))
    split
    · exact congrArg Body.parts (parts (by omega))
    split
    · exact congrArg Body.key (keys _ (by simp; omega))
    simp only [ite_eq_right early.ne, dite_eq_right (show ¬(58 ≤ k ∧ k < 627) by omega)]
  have cm : (Wire.visible c.opening (108+k)).commit =
      (Wire.visible d.opening (108+k)).commit := by
    funext g
    simp only [Wire.visible]
    split
    · rfl
    · exact commit g (by omega)
  have h (i : Fin 5) : ¬ Wire.commitAt i ≤ 108+k := by
    have : 165 ≤ Wire.commitAt i := by fin_cases i <;> decide
    omega
  have o (i : Fin 5) : ¬ Wire.openAt i ≤ 108+k := by
    have : 165 ≤ Wire.openAt i := by fin_cases i <;> decide
    omega
  rw [staged V c k (by omega), staged V d k (by omega), values, body]
  simp (disch := omega) only [Wire.visible, h, o, ite_false, ite_eq_right]
  simp only [Wire.visible] at cm
  rw [cm]

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Body
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.instFintypeBody
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.instInhabitedBody
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.reader
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.nonce_bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Certificate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Certificate.body
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.present
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.present_state
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.staged
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.timing
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.initial
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.inverse
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.witness_body
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.key_body
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.tower_body
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.prefix_reads
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.tower_reads
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.terminal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.presented_unique
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.prefix_stable
