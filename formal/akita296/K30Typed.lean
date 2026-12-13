import K30Final
import K30Headers

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Typed

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open Registry (risk)
open Bundle.Application (probability)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2

variable (d : Deployment) (Msg : Type)
abbrev ClaimsOf := ∀ c, ClaimWords (d.run c).app.width

structure Value (c : Fin 3) (i : d.program.Channels c) where
  names : ∀ j, Header ((d.program.lane c).batch i j)
  opening : Readers.Message ((d.program.admitted c).row i) E
  body : Msg

structure Word where
  claims : Option (ClaimsOf d)
  packet : ∀ c i, Value d Msg c i

instance [Finite Msg] {c : Fin 3} {i : d.program.Channels c} : Finite (Value d Msg c i) :=
  Finite.of_injective (fun x => (x.names, x.opening, x.body))
    fun x y h => by cases x; cases y; simp_all

instance [Finite Msg] : Finite (Word d Msg) :=
  Finite.of_injective (fun x => (x.claims, x.packet))
    fun x y h => by cases x; cases y; simp_all

instance [Nonempty Msg] : Nonempty (Word d Msg) :=
  ⟨⟨none, fun _ _ => ⟨fun _ => Classical.choice inferInstance, Readers.Message.zero _,
    Classical.choice inferInstance⟩⟩⟩

abbrev Parsing := ∀ c, d.program.Channels c → Reader Msg

variable {Msg} (parse : Parsing d Msg)

noncomputable def readers : d.Readers (Word d Msg) where
  claims w := w.claims.map fun cs c => (cs c).claim
  decoder c i := {
    names := fun w j => ((w.packet c i).names j).statement (batchSteps (d.program.lane c) i j)
    data := fun w => (w.packet c i).opening
    read := {
      message := fun M _ w idx => (parse c i).message M (w.packet c i).body idx
      nonce := fun w => (parse c i).nonce (w.packet c i).body
    }
  }

theorem submitted (w : Word d Msg) (c : Fin 3) (i : d.program.Channels c) :
    let packet := (readers d parse).decoder c i
    stepsOf (packet.names w) = ((d.program.admitted c).plan i).steps ∧
      packet.data w = (w.packet c i).opening ∧
      (∀ j, Header.fields (packet.names w j) = (w.packet c i).names j) :=
  ⟨((d.program.admitted c).plan_steps i).symm, rfl, fun _ => rfl⟩

theorem representation (w : Word d Msg) (cs : Claims)
    (ok : (d.registration (readers d parse)).Valid cs) :
    ∃ v : Word d Msg, (readers d parse).claims v = some cs ∧ v.packet = w.packet := by
  refine ⟨{ w with claims := some fun c => ClaimWords.fields (cs c) (d.run c).app.width }, ?_, rfl⟩
  exact congrArg some (funext fun c => ClaimWords.restore (cs c) (ok c).2.2.1)

theorem live (w : Word d Msg) :
    ∃ v : Word d Msg, ((d.registration (readers d parse)).read v).isSome ∧ v.packet = w.packet := by
  obtain ⟨v, found, rest⟩ := representation d parse w _ (d.live _)
  exact ⟨v, ((d.registration (readers d parse)).read_iff v).mpr ⟨_, found, d.live _⟩, rest⟩

section Original

open Fin.CommRing Fresh24 Fresh24.Transaction

variable (s : Supply) (p : Mixed.Prover d.program (Word d Msg))
  (t : Mixed.Coins d.program (Word d Msg))

theorem original_packet (c : Fin 3) (i : d.program.Channels c) :
    (Bundle.project (Families.project p c t) i (t c)).run (t c i).1 = Mixed.original p t c i := by
  rw [Bundle.run_project, Families.run_project]
  rfl

local notation "registry" => d.registration (readers d parse)

theorem boundary (accepted : (registry).Accepted s p t) :
    let out := Mixed.original p t
    let f := (registry).protocol s
    ∃ xs, (Mixed.input out).claims = some xs ∧
      (∀ c, (xs c).steps.toNat = d.prior c + 1 ∧
        (xs c).initial = HeterogeneousCreate.Run.wireDigest (d.initial c) (d.run c).startWords ∧
        (xs c).final = HeterogeneousCreate.Run.wireDigest (List.ofFn (xs c).state) (xs c).carry ∧
        ((f.headers out c).terminal 0).z0 = (xs c).initial ∧
        ((f.headers out c).terminal 0).zn = (xs c).final) ∧
      ∃ roots io, Boundary ⟨d.initial, fun c => List.ofFn (xs c).state⟩ roots io ∧
        io = commitment d.tx roots := by
  obtain ⟨cs, submitted, valid, _, start, finish, checked⟩ := (registry).boundary s _ accepted.1
  change Option.map (fun (x : ClaimsOf d) c => (x c).claim)
    (Mixed.input (Mixed.original p t)).claims = some cs at submitted
  obtain ⟨xs, eq, rfl⟩ := Option.map_eq_some_iff.mp submitted
  exact ⟨xs, eq, fun c => ⟨(valid c).1, (valid c).2.2.2.1, (valid c).2.2.2.2.1,
    (start c).trans (valid c).2.2.2.1.symm, finish c⟩, (check_iff ..).mp checked⟩

theorem histories (receipt : (registry).Receipt s p t) :
    let out := Mixed.original p t
    let f := (registry).protocol s
    f.Openings s p t ∧ ∃ xs, (Mixed.input out).claims = some xs ∧
      ∃ h : (registry).Valid (fun c => (xs c).claim),
        ExecutesCreate d.tx ((registry).endpoints (fun c => (xs c).claim)) fun b =>
          ∀ c, let r := (d.program.atClaims ((registry).signals _ h)).lane c
               let ws := r.history (f.witnesses s p t c) 0
               ws.length = (xs c).steps.toNat ∧
               Pieces.Execution (r.data 0) ws ∧
               RunEndpoints (r.data 0) ws b c ∧
               b.initial c = d.initial c ∧ b.final c = List.ofFn (xs c).state ∧
               (r.data 0).claim.finalWords = (xs c).carry := by
  obtain ⟨opened, cs, submitted, h, runs, checked⟩ := receipt
  change Option.map (fun (x : ClaimsOf d) c => (x c).claim)
    (Mixed.input (Mixed.original p t)).claims = some cs at submitted
  obtain ⟨xs, eq, rfl⟩ := Option.map_eq_some_iff.mp submitted
  exact ⟨opened, xs, eq, h, fun c => ⟨(runs c).2.2.1.trans (h c).1.symm,
    (runs c).2.2.2.1, (runs c).2.2.2.2, rfl, rfl, rfl⟩, checked⟩

end Original

variable [Finite Msg]

private theorem joint {x y : ℝ} {work : Prop}
    (proof : x ≤ y ∧ y ≤ 777 / 2^20 ∧ (777 : ℝ) / 2^20 < 1 / 2^10 ∧ work) :
    x ≤ y ∧ y ≤ 777 / 2^20 ∧ y < 1 / 2^10 ∧ work :=
  ⟨proof.1, proof.2.1, lt_of_le_of_lt proof.2.1 proof.2.2.1, proof.2.2.2⟩

theorem pinned (s : Supply) (v : Mixed.Prover d.program (Word d Msg))
    (bounded : v.QueryBound (2^21))
    (msis : probability (fun t =>
      (((d.registration (readers d parse)).protocol s).solve s v t).isSome) ≤ 1 / 2^12)
    (hash : probability ((d.registration (readers d parse)).collision s v) ≤ 1 / 2^12)
    (memory : probability ((d.registration (readers d parse)).target s v) ≤ 1 / 2^12) :
    let r := d.registration (readers d parse)
    probability (r.Forgery s v) ≤ probability (r.Failure s v) ∧
      probability (r.Failure s v) ≤ 777 / 2^20 ∧
      probability (r.Failure s v) < 1 / 2^10 ∧ d.Resources (readers d parse) s v :=
  joint (d.pinned (readers d parse) s v bounded msis hash memory)

variable {Tape : Type} [Fintype Tape] [Nonempty Tape]
  (p : Supply → Tape → Mixed.Prover d.program (Word d Msg))

theorem reduction (bounded : ∀ s z, (p s z).QueryBound (2^21)) :
    let r := d.registration (readers d parse)
    risk p r.Forgery ≤ risk p r.Failure ∧
      risk p r.Failure ≤ 9 / 2^20 +
        ((∑ i, r.advantage p i) + risk p r.collision + risk p r.target) ∧
      (∀ s z, d.Resources (readers d parse) s (p s z)) := by
  obtain ⟨first, loss⟩ := (d.registration (readers d parse)).reduction p d.standard bounded
  exact ⟨first, loss, fun s z => d.resources _ s _ (bounded s z)⟩

theorem security (bounded : ∀ s z, (p s z).QueryBound (2^21))
    (msis : (∑ i, (d.registration (readers d parse)).advantage p i) ≤ 1 / 2^12)
    (hash : risk p (d.registration (readers d parse)).collision ≤ 1 / 2^12)
    (memory : risk p (d.registration (readers d parse)).target ≤ 1 / 2^12) :
    let r := d.registration (readers d parse)
    risk p r.Forgery ≤ risk p r.Failure ∧ risk p r.Failure ≤ 777 / 2^20 ∧
      risk p r.Failure < 1 / 2^10 ∧
      (∀ s z, d.Resources (readers d parse) s (p s z)) :=
  joint (d.security (readers d parse) p bounded msis hash memory)

end ProtogaLattice.Akita.K30.Typed

#audit_axioms ProtogaLattice.Akita.K30.Typed.submitted
#audit_axioms ProtogaLattice.Akita.K30.Typed.representation
#audit_axioms ProtogaLattice.Akita.K30.Typed.live
#audit_axioms ProtogaLattice.Akita.K30.Typed.pinned
#audit_axioms ProtogaLattice.Akita.K30.Typed.reduction
#audit_axioms ProtogaLattice.Akita.K30.Typed.security
#audit_axioms ProtogaLattice.Akita.K30.Typed.original_packet
#audit_axioms ProtogaLattice.Akita.K30.Typed.boundary
#audit_axioms ProtogaLattice.Akita.K30.Typed.histories
