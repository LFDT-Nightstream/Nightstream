import K30Public

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Public

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open Fresh24.Transaction
open HeterogeneousCreate (Run)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

variable (d : Deployment) {bytes : ℕ}

structure Inputs (Running Fresh Data : Type) where
  running : Running
  fresh : Fresh
  data : Data

abbrev Parts (bytes : ℕ) :=
  Inputs (∀ c, ((d.program.lane c).lane 0).types.Running)
    (∀ c, ((d.program.lane c).lane 0).types.Fresh)
    (∀ c : Fin 3, Fin 2049 → Readers.Message ((d.program.admitted c).row none) E × Body bytes)

def present (xs : Typed.ClaimsOf d) (a : Parts d bytes) : Proof d bytes where
  claims := xs
  header c := ⟨(xs c).initial, (xs c).final, a.running c, a.fresh c⟩
  data := a.data

def encodeClaims (cs : Claims) : Typed.ClaimsOf d :=
  fun c => ClaimWords.fields (cs c) (d.run c).app.width

theorem restore (cs : Claims) (valid : Terminal.Valid d cs) :
    (fun c => (encodeClaims d cs c).claim) = cs :=
  funext fun c => ClaimWords.restore (cs c) (valid c).2.2.1

theorem pre_iff (p : Proof d bytes) :
    let cs := fun c => (p.claims c).claim
    Terminal.Pre d (Terminal.stream d (expand d p)) ↔
      Terminal.Valid d cs ∧
      (∀ c, (p.header c).initial = (p.claims c).initial ∧
        (p.header c).final = (p.claims c).final) ∧
      check d.tx (Terminal.endpoints d cs) = true := by
  constructor
  · rintro ⟨cs, found, rest⟩
    obtain rfl := Option.some.inj (show some (fun c => (p.claims c).claim) = some cs from found)
    exact rest
  · exact fun rest => ⟨_, rfl, rest⟩

theorem pre_present (cs : Claims) (a : Parts d bytes) (valid : Terminal.Valid d cs)
    (checked : check d.tx (Terminal.endpoints d cs) = true) :
    Terminal.Pre d (Terminal.stream d (expand d (present d (encodeClaims d cs) a))) := by
  apply (pre_iff d _).mpr
  exact ⟨(restore d cs valid).symm ▸ valid, fun _ => ⟨rfl, rfl⟩,
    (restore d cs valid).symm ▸ checked⟩

theorem representation (cs : Claims) (a : Parts d bytes) :
    (∃ p : Proof d bytes, (fun c => (p.claims c).claim) = cs ∧
      (∀ c, (p.header c).running = a.running c ∧ (p.header c).fresh = a.fresh c) ∧
      p.data = a.data ∧ Terminal.Pre d (Terminal.stream d (expand d p))) ↔
      Terminal.Valid d cs ∧ check d.tx (Terminal.endpoints d cs) = true := by
  constructor
  · rintro ⟨p, rfl, _, _, pre⟩
    obtain ⟨valid, _, checked⟩ := (pre_iff d p).mp pre
    exact ⟨valid, checked⟩
  · rintro ⟨valid, checked⟩
    exact ⟨present d (encodeClaims d cs) a, restore d cs valid, fun _ => ⟨rfl, rfl⟩,
      rfl, pre_present d cs a valid checked⟩

theorem verify_present (cs : Claims) (a : Parts d bytes) (valid : Terminal.Valid d cs)
    (checked : check d.tx (Terminal.endpoints d cs) = true)
    (parse : Terminal.Parsing (Body bytes)) (s : Supply) (oracle : Terminal.Oracle d (Body bytes)) :
    let p := present d (encodeClaims d cs) a
    verify d parse s p oracle ↔
      ∀ c, (Terminal.packet d parse s c).Accepted s (Terminal.stream d (expand d p) c) (oracle c) :=
  and_iff_right (pre_present d cs a valid checked)

def emptyParts (bytes : ℕ) : Parts d bytes :=
  ⟨fun _ => laneInitAcc, fun _ => (0, 0), fun _ _ => (Readers.Message.zero _, fun _ => 0)⟩

theorem live (bytes : ℕ) :
    ∃ p : Proof d bytes, (fun c => (p.claims c).claim) = d.padding ∧
      Terminal.Valid d (fun c => (p.claims c).claim) ∧
      ∀ c, (p.header c).initial = (p.claims c).initial ∧
        (p.header c).final = (p.claims c).final := by
  have eq := restore d d.padding d.padding_checks
  exact ⟨present d (encodeClaims d d.padding) (emptyParts d bytes), eq,
    eq.symm ▸ d.padding_checks, fun _ => ⟨rfl, rfl⟩⟩

def claimsFor (final : Fin 3 → List Memory.F) : Claims :=
  fun c => { d.padding c with
    finalState := final c
    zn := Run.wireDigest (final c) (d.padding c).finalWords }

theorem pre_exists_iff (bytes : ℕ) (final : Fin 3 → List Memory.F) :
    (∃ p : Proof d bytes, (∀ c, List.ofFn (p.claims c).state = final c) ∧
      Terminal.Pre d (Terminal.stream d (expand d p))) ↔
      (∀ c, (final c).length = (d.run c).app.width) ∧ check d.tx ⟨d.initial, final⟩ = true := by
  constructor
  · rintro ⟨p, states, pre⟩
    obtain ⟨_, _, checked⟩ := (pre_iff d p).mp pre
    exact ⟨fun c => by rw [← states c, List.length_ofFn], by rw [← funext states]; exact checked⟩
  · rintro ⟨width, checked⟩
    have valid : Terminal.Valid d (claimsFor d final) := by
      intro c
      obtain ⟨steps, start, _, initial, _, counts⟩ := d.padding_checks c
      exact ⟨steps, start, width c, initial, rfl, counts⟩
    obtain ⟨p, eq, _, _, pre⟩ :=
      (representation d _ (emptyParts d bytes)).mpr ⟨valid, checked⟩
    exact ⟨p, fun c => congrArg PieceWire.Claim.finalState (congrFun eq c), pre⟩

theorem path_first {Wire Reply : Type} [Nonempty Reply] {n : ℕ}
    (accept : Prefix Wire Reply n → Prop) (w : ℕ → Wire)
    (oracle : Address Wire n → Reply) (k : ℕ) :
    ((transcript n accept).path w oracle k).first = w 0 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Protocol.path]
    generalize (transcript n accept).path w oracle k = point at *
    by_cases room : point.rest.length < n
    · simp only [transcript, dite_eq_left room, ih]
    · simp only [transcript, dite_eq_right room, ih]

def challengeAddress (parse : Terminal.Parsing (Body bytes)) (s : Supply)
    (p : Proof d bytes) (oracle : Terminal.Oracle d (Body bytes)) (c : Fin 3) (k : ℕ) :=
  ((transcript maxStages ((Terminal.packet d parse s c).Accept s)).path
    (Terminal.stream d (expand d p) c) (oracle c) k).address

theorem address_ne (parse : Terminal.Parsing (Body bytes)) (s : Supply)
    (p q : Proof d bytes) (left right : Terminal.Oracle d (Body bytes)) (c : Fin 3) (k l : ℕ)
    (changed : p.claims ≠ q.claims ∨ p.header ≠ q.header) :
    challengeAddress d parse s p left c k ≠ challengeAddress d parse s q right c l := by
  intro same
  have first := congrArg Address.first same
  simp only [challengeAddress, Prefix.address, path_first] at first
  exact changed.elim (fun h => h (Option.some.inj (congrArg (·.claims) first)))
    fun h => h (funext fun i => congrArg (fun w => (w.packet i).header) first)

end
end ProtogaLattice.Akita.K30.Public

#audit_axioms ProtogaLattice.Akita.K30.Public.restore
#audit_axioms ProtogaLattice.Akita.K30.Public.pre_iff
#audit_axioms ProtogaLattice.Akita.K30.Public.pre_present
#audit_axioms ProtogaLattice.Akita.K30.Public.representation
#audit_axioms ProtogaLattice.Akita.K30.Public.verify_present
#audit_axioms ProtogaLattice.Akita.K30.Public.live
#audit_axioms ProtogaLattice.Akita.K30.Public.pre_exists_iff
#audit_axioms ProtogaLattice.Akita.K30.Public.path_first
#audit_axioms ProtogaLattice.Akita.K30.Public.address_ne
