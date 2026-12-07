import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport
import ProtogaLattice.Proofs.History.Extraction.Stage.Bounded.Closure
import Mathlib.Data.Finset.Preimage

/-!
# One recursive stage budget for the supported setup and application choices

HyperNova Lemma 18 and DR-018 A4. The statement wire, attack profile and depth
determine the possible initial clear-proof records before either tape is drawn.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveScopedClosure

open Protocols.IVC OutputSupport

attribute [local irreducible] decoded

abbrev ClaimAt (z : Seed) (a : Application) := Claim (a.lane (List.ofFn z)).types (a.lane (List.ofFn z)).types.RunningWitness

abbrev Wires := (z : Seed) → (a : Application) → StageWire (a.lane (List.ofFn z)).types

variable (wire : Wire) (attack : MachineProfile) (d : ℕ)

open Classical in
noncomputable def statements (z : Seed) :=
  (decoded attack (wire.statement (List.ofFn z))).filter fun v => v.2.steps ≤ d

noncomputable def claims (z : Seed) (a : Application) : Finset (ClaimAt z a) :=
  (statements wire attack d z).preimage (Sigma.mk a) sigma_mk_injective.injOn

theorem mem_claims (z : Seed) (a : Application) (c : ClaimAt z a) :
    c ∈ claims wire attack d z a ↔
      ⟨a,c⟩ ∈ decoded attack (wire.statement (List.ofFn z)) ∧ c.steps ≤ d := by
  classical
  simp only [claims, statements, Finset.mem_preimage, Finset.mem_filter]

noncomputable def initial (z : Seed) (a : Application) (c : ClaimAt z a) : StageReachBudget.Record a (List.ofFn z) :=
  (c, Pending.start (a.scheme (List.ofFn z)) (fun _ _ w => w) c)

open Classical in
noncomputable def scope (z : Seed) (a : Application) : BoundedStageClosure.Scope (StageReachBudget.Record a (List.ofFn z)) :=
  ⟨(claims wire attack d z a).image (initial z a),attack.tape.eval 256,d⟩

open Classical in
noncomputable def setups : Finset (Seed × Application) :=
  Finset.univ.biUnion fun z : Seed => (statements wire attack d z).image fun v => (z,v.1)

theorem support {z : Seed} {a : Application} {c : ClaimAt z a} (h : c ∈ claims wire attack d z a) :
    (z,a) ∈ setups wire attack d ∧ initial z a c ∈ (scope wire attack d z a).initial := by
  classical
  have member : (⟨a,c⟩ : (_ : Application) × _) ∈ statements wire attack d z := Finset.mem_preimage.mp h
  constructor
  · simp only [setups,Finset.mem_biUnion,Finset.mem_univ,true_and,Finset.mem_image]
    exact ⟨z,_,member,rfl⟩
  · exact Finset.mem_image_of_mem (initial z a) h

/-- A successful decode within the depth limit puts both the selected application and
the initial reverse-extraction record in the scope used to calibrate the budget. -/
theorem actual_support {bits : ℕ → ℕ} {A : Run bits} (adm : attack.Admits bits A)
    (z : Seed) (r : Fin (bits (seedBits (List.ofFn z)).length) → Bool) {a : Application} {c : ClaimAt z a}
    (read : (wire.statement (List.ofFn z)).decode (A (seedBits (List.ofFn z)) r) = some ⟨a,c⟩)
    (depth : c.steps ≤ d) :
    (z,a) ∈ setups wire attack d ∧ initial z a c ∈ (scope wire attack d z a).initial :=
  support wire attack d ((mem_claims wire attack d z a c).mpr ⟨decoded_output adm z r _ read,depth⟩)

theorem actual_tapes {bits : ℕ → ℕ} {A : Run bits} (adm : attack.Admits bits A) (z : Seed) :
    Fintype.card (Fin (bits (seedBits (List.ofFn z)).length) → Bool) ≤ 2^(attack.tape.eval 256) := by
  rw [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,seedBits_length,List.length_ofFn]
  exact Nat.pow_le_pow_right (by decide) (adm.1 256)

variable (sw : Wires) (ext : MachineProfile)

noncomputable def localControl (p : Seed × Application) :=
  (BoundedStageClosure.budget (scope wire attack d p.1 p.2) (sw p.1 p.2) ext).control

noncomputable def budget : MachineProfile where
  control := (setups wire attack d).sup (localControl wire attack d sw ext)
  tape := 0
  time := Polynomial.X+1

attribute [local irreducible] setups

theorem realizes_control {α β : Type} (enc : Encoding α) (out : Encoding β) (f : α → β)
    (p q : MachineProfile) (coins : p.tape = q.tape) (time : p.time = q.time) (cost : p.control ≤ q.control)
    (h : realizes p enc out f) : realizes q enc out f := by
  obtain ⟨run,⟨tape,cert,control⟩,correct⟩ := h
  cases p
  cases q
  cases coins
  cases time
  exact ⟨run,⟨tape,cert,control.trans cost⟩,correct⟩

theorem realizes_uniform {z : Seed} {a : Application} (h : (z,a) ∈ setups wire attack d)
    {α β : Type} (enc : Encoding α) (out : Encoding β) (f : α → β)
    (localCost : realizes (BoundedStageClosure.budget (scope wire attack d z a) (sw z a) ext) enc out f) :
    realizes (budget wire attack d sw ext) enc out f := by
  apply realizes_control enc out f (BoundedStageClosure.budget (scope wire attack d z a) (sw z a) ext)
    (budget wire attack d sw ext) rfl rfl _ localCost
  exact Finset.le_sup (s := setups wire attack d) (b := (z,a)) (f := localControl wire attack d sw ext) h

noncomputable abbrev Indexed (sw : Wires) (z : Seed) (a : Application) := StageIndexedTape.wire (sw z a)

def Knowledge (ε : ℝ) : Prop :=
  ∀ z a, (z,a) ∈ setups wire attack d → Assumption1 (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
    (foldAdmitted (budget wire attack d sw ext) (Indexed sw z a)) (extractorEfficient ext (Indexed sw z a)) ε

/-- For any typed adversary supported by the statement outputs at its selected setup
and application, charge missing histories to depth times fold error and valid evidence.
A1 uses the same fold profile at every supported setup and application. -/
theorem history (ε : ℝ) (fold : Knowledge wire attack d sw ext ε) (z : Seed) (a : Application)
    (A : Adversary (a.lane (List.ofFn z)).types (a.lane (List.ofFn z)).types.RunningWitness)
    (card : Fintype.card A.Tape ≤ 2^(attack.tape.eval 256))
    (decodedClaims : ∀ t, ⟨a,A.claim t⟩ ∈ decoded attack (wire.statement (List.ofFn z)))
    (depth : ∀ t, (A.claim t).steps ≤ d) :
    ∃ ch : Chain (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
        (A.stage (a.scheme (List.ofFn z)) fun _ _ w => w) d,
      ch.Efficient (extractorEfficient ext (Indexed sw z a)) ∧
      ((ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z))).card : ℝ) ≤
        d * ε * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))).card := by
  classical
  have roots (t : A.Tape) := support wire attack d ((mem_claims wire attack d z a (A.claim t)).mpr
    ⟨decodedClaims t,depth t⟩)
  have inside : (z,a) ∈ setups wire attack d := (roots (Classical.choice A.nonempty)).1
  apply BoundedStageClosure.history (scope wire attack d z a) (sw z a) ext ε _ A card (fun t => (roots t).2) depth
  intro adversary localCost
  exact fold z a inside adversary (realizes_uniform wire attack d sw ext inside _ _ _ localCost)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveScopedClosure
