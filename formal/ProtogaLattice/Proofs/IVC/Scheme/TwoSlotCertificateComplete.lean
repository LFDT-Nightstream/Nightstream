import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotCertificate
import ProtogaLattice.Proofs.Accumulation.Hash.CertificateLog.Complete

/-!
# Completeness of the final verifier of variant L

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, "Variant L". The honest prover
keeps the assignment of every step circuit it ran. For each kind it accumulates the steps of that
kind into a chain from the dummy accumulator, and the log names for each step its certificate.

The theorem takes the assignments of the steps as given: each satisfies its kind's CCS with `1`
in column `0`, consecutive public inputs chain, and the last carries the final fresh instance's
output. Each step has a certificate of its own here, the step's pair in every place of the
pending set, which is the simplest log that the final verifier accepts.

* `getElem?_filter_take`: the `i`-th element of a list, when it passes a filter, is the element
  of the filtered list at the number of earlier elements that pass.
* `stepFamily`, `stepFamily_sat`: a step's public input and witness in every place of a pending
  set, a family that satisfies the kind's system.
* `certAccepts_complete`: **completeness.** A claim that the two-slot verifier accepts, with the
  assignments of its steps, has a log with which the final verifier of variant L accepts it.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

/-- The `i`-th element of a list, when it passes a filter, is the element of the filtered list
at the number of earlier elements that pass. -/
theorem getElem?_filter_take {α : Type} (p : α → Bool) (l : List α) {i : ℕ} {e : α}
    (he : l[i]? = some e) (hp : p e = true) :
    (l.filter p)[((l.take i).filter p).length]? = some e := by
  obtain ⟨hi, rfl⟩ := List.getElem?_eq_some_iff.mp he
  have hsplit : l.filter p = (l.take i).filter p ++ l[i] :: (l.drop (i + 1)).filter p := by
    conv_lhs => rw [← List.take_append_drop i l, List.filter_append, List.drop_eq_getElem_cons hi]
    rw [List.filter_cons_of_pos hp]
  rw [hsplit, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self]
  rfl

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
  {K : Type} [Field K] [Algebra (ZMod q) K] [DecidableEq K] [Fintype K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}

/-- A step's public input and witness in every place of a pending set of its kind. -/
def stepFamily (Zs : X.StepCompilers K cp ν lam l₂ sp tq ρ) (kind : CircuitKind)
    (z : Fin (2 ^ ℓz) → Fin q) :
    (Fin (Zs kind).fresh.width → Fin (X.w + X.w) → ZMod q) ×
      (Fin (Zs kind).fresh.width → Fin (2 ^ ℓz) → ZMod q) :=
  (fun _ j => toZ ((X.cs kind).pubOf z j), fun _ col => toZ (z col))

omit [DecidableEq K] [Fintype K] in
/-- The family of a step whose assignment satisfies its kind's CCS with `1` in column `0`
satisfies the kind's system. -/
theorem stepFamily_sat (hsys : X.Compiles Zs) {kind : CircuitKind} {z : Fin (2 ^ ℓz) → Fin q}
    (h0 : ∀ j : Fin (2 ^ ℓz), j.val = 0 → z j = 1) (hsat : (X.cs kind).satC z = true) :
    (Zs kind).step.system.FamilySat (stepFamily Zs kind z).1 (stepFamily Zs kind z).2 := by
  intro _
  rw [hsys kind]
  exact ((X.cs kind).toSystem_sat_iff _ _).mpr (by rwa [FqCCS.assign_pubOf _ h0])

variable [Fact (NonSquare q r)] [NeZero N]

/-- **Completeness of the final verifier of variant L.** Let the two-slot verifier accept a
claim, and let `zs` be the kinds and assignments of its steps in order: at most `bound` of them,
as many as the claim's steps, each satisfying its kind's CCS with `1` in column `0`, each
carrying as output state the next one's input state, and the last carrying the output of the
final fresh instance. Then there is a log with which the final verifier of variant L accepts the
claim on `O`. -/
theorem certAccepts_complete (hsys : X.Compiles Zs)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (hcode : ∀ kind, (Zs kind).step.code = (C₀.extend K).onCube)
    (hdeg : ∀ kind, (Zs kind).step.system.degree ≤ (Zs kind).step.degree)
    (hnF : ∀ kind, 2 ^ ν ≤ (Zs kind).fresh.arity ^ (Zs kind).freshHeight)
    (hnA : ∀ kind, 2 ^ ν ≤ (Zs kind).acc.arity ^ (Zs kind).accHeight)
    (hwidth : ∀ kind, 0 < (Zs kind).fresh.width)
    {c : Claim X.types (Slots X.shape.AccWitness)}
    (hacc : X.scheme.Accepts X.finalCheck c)
    (zs : List (CircuitKind × (Fin (2 ^ ℓz) → Fin q))) {bound : ℕ} (hbound : zs.length ≤ bound)
    (hlen : zs.length = c.steps)
    (h0 : ∀ e ∈ zs, ∀ j : Fin (2 ^ ℓz), j.val = 0 → e.2 j = 1)
    (hsat : ∀ e ∈ zs, (X.cs e.1).satC e.2 = true)
    (hlink : ∀ j e e', zs[j]? = some e → zs[j + 1]? = some e' →
      outState ((X.cs e.1).pubOf e.2) = inState ((X.cs e'.1).pubOf e'.2))
    (hlast : ∀ p, c.proof = some p → ∀ e, zs[c.steps - 1]? = some e →
      outState ((X.cs e.1).pubOf e.2) = X.scheme.out p.fresh) :
    ∃ log : X.CertLog Zs, X.CertAccepts Zs O bound
      ⟨c.steps, c.z0, c.zn, c.proof.map fun p => ⟨p.running, p.fresh, p.proof, p.decider, log⟩⟩ := by
  have hchain : ∀ kind, ∃ L : (Zs kind).CertChain,
      L.certs.map (·.xs) =
        ((zs.filter fun e => decide (e.1 = kind)).map fun e => stepFamily Zs kind e.2).map
          Prod.fst ∧ (L.checkM bound).run O = true := fun kind => by
    obtain ⟨L, -, hxs, hrun⟩ := CertChain.checkM_complete_dummy (O := O) C₀ (hcode kind)
      (hdeg kind) (hnF kind) (hnA kind)
      ((zs.filter fun e => decide (e.1 = kind)).map fun e => stepFamily Zs kind e.2)
      (bound := bound)
      (by rw [List.length_map]; exact (List.length_filter_le _ _).trans hbound)
      (fun f hf => by
        obtain ⟨e, he, rfl⟩ := List.mem_map.mp hf
        have hk : e.1 = kind := of_decide_eq_true (List.mem_filter.mp he).2
        subst hk
        exact stepFamily_sat hsys (h0 e (List.mem_filter.mp he).1)
          (hsat e (List.mem_filter.mp he).1))
    exact ⟨L, hxs, hrun⟩
  choose chains hxs hrun using hchain
  let entry : Fin zs.length → X.StepEntry := fun i =>
    ⟨(X.cs zs[i].1).pubOf zs[i].2, zs[i].1,
      ((zs.take i).filter fun e => decide (e.1 = zs[i].1)).length, 0⟩
  have hentry : ∀ j e, (List.ofFn entry)[j]? = some e → ∃ h : j < zs.length, e = entry ⟨j, h⟩ :=
    fun j e he => by
      obtain ⟨h, rfl⟩ := List.getElem?_eq_some_iff.mp he
      rw [List.length_ofFn] at h
      exact ⟨h, by simp⟩
  have hbinds : ∀ p, c.proof = some p →
      (⟨List.ofFn entry, chains⟩ : X.CertLog Zs).Binds c.steps (X.scheme.out p.fresh) :=
    fun p proof => by
      refine ⟨by rw [List.length_ofFn, hlen], fun e he => ?_, fun j e e' he he' => ?_,
        fun e he => ?_⟩
      · obtain ⟨h, rfl⟩ := hentry _ e he
        exact hlast p proof _ (List.getElem?_eq_getElem h)
      · obtain ⟨h, rfl⟩ := hentry _ e he
        obtain ⟨h', rfl⟩ := hentry _ e' he'
        exact hlink j _ _ (List.getElem?_eq_getElem h) (List.getElem?_eq_getElem h')
      · obtain ⟨i, rfl⟩ := (List.mem_ofFn' _ _).mp he
        have hget := getElem?_filter_take (fun e => decide (e.1 = zs[i].1)) zs
          (List.getElem?_eq_getElem i.isLt) (decide_eq_true rfl)
        have hmap := congrArg (fun l => l[((zs.take i).filter
          fun e => decide (e.1 = zs[i].1)).length]?) (hxs zs[i].1)
        simp only [List.getElem?_map, hget, Option.map_some] at hmap
        obtain ⟨C, hC, hCxs⟩ := Option.map_eq_some_iff.mp hmap
        exact ⟨C, hC, hwidth _, congrFun hCxs _⟩
  refine ⟨⟨List.ofFn entry, chains⟩, ?_, ?_, ?_⟩
  · cases proof : c.proof with
    | none =>
      simp only [IVC.Scheme.Accepts, proof] at hacc
      simpa only [IVC.Scheme.Accepts, Option.map_none] using hacc
    | some p =>
      simp only [IVC.Scheme.Accepts, proof] at hacc
      simpa only [IVC.Scheme.Accepts, Option.map_some] using hacc
  · cases proof : c.proof with
    | none => simp [claimCheckM]
    | some p => simp [claimCheckM, CertLog.checkM, hrun]
  · intro p' proof'
    cases proof : c.proof with
    | none => simp [proof] at proof'
    | some p =>
      simp only [proof, Option.map_some, Option.some.injEq] at proof'
      subst proof'
      exact hbinds p proof

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
