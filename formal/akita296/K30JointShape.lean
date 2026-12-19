import K30JointPublic

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Public

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open K30Schedule (Registered)
open Terminal.Shape (HeaderFields)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic rqFinite runningFinite
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

def openingBound := Registered.all.toFinset.sup fun r => Nat.card (Readers.Message r E)

def openingCode (r : Registered) : Readers.Message r E ↪ Fin openingBound :=
  (Finite.equivFin (Readers.Message r E)).toEmbedding.trans (Fin.castLEEmb
    (Finset.le_sup (f := fun i => Nat.card (Readers.Message i E))
      (show r ∈ Registered.all.toFinset by cases r <;> decide)))

abbrev OutputFields (width ramSize : ℕ) :=
  (Fin width → Fin Params.v1Modulus) × (Fin ramSize → Fin (2^32))

abbrev StateFields (width ramSize : Fin 3 → ℕ) :=
  (Fin 3 → Fin UInt32.size) × (∀ c, OutputFields (width c) (ramSize c)) × (Fin 3 → HeaderFields)

abbrev Layout (width ramSize : Fin 3 → ℕ) (bytes : ℕ) :=
  StateFields width ramSize × (Fin 2049 → Fin openingBound × Body bytes)

variable (d : Deployment) {bytes : ℕ}

def widths (c : Fin 3) := (d.run c).program.width

def ramSizes (c : Fin 3) := (d.run c).geometry.ramSize

def headerFields (c : Fin 3) (x : Header (d.lane c)) : HeaderFields :=
  (x.initial, x.final, x.running, x.fresh)

theorem headerFields_injective (c : Fin 3) : Function.Injective (headerFields d c) := by
  rintro ⟨_, _, _, _⟩ ⟨_, _, _, _⟩ h
  simp only [headerFields] at h
  obtain ⟨rfl, rfl, rfl, rfl⟩ := h
  rfl

def packState (a : PublicState d) : StateFields (widths d) (ramSizes d) :=
  (fun c => (a.steps c).toFin, fun c => ((a.output c).final, (a.output c).ram),
    fun c => headerFields d c (a.header c))

theorem packState_injective : Function.Injective (packState d) := by
  rintro ⟨s, o, h⟩ ⟨t, p, g⟩ eq
  obtain ⟨steps, rest⟩ := Prod.mk.inj eq
  obtain ⟨output, header⟩ := Prod.mk.inj rest
  have hs : s = t := funext fun c => UInt32.toFin_inj.mp (congrFun steps c)
  have ho : o = p := by
    funext c
    obtain ⟨a, b⟩ := Prod.mk.inj (congrFun output c)
    exact congrArg₂ JointHistory.RunSpec.Output.mk a b
  have hh : h = g := funext fun c => headerFields_injective d c (congrFun header c)
  rw [hs, ho, hh]

def packProof (p : Proof d bytes) : Layout (widths d) (ramSizes d) bytes :=
  (packState d p.state, fun k => (openingCode d.row (p.data k).1, (p.data k).2))

theorem packProof_injective : Function.Injective (packProof d (bytes := bytes)) := by
  rintro ⟨a, x⟩ ⟨b, y⟩ eq
  obtain ⟨state, data⟩ := Prod.mk.inj eq
  have same : a = b := packState_injective d state
  have slots : x = y := by
    funext k
    obtain ⟨op, body⟩ := Prod.mk.inj (congrFun data k)
    exact Prod.ext ((openingCode d.row).injective op) body
  rw [same, slots]

theorem layout_finite (width ramSize : Fin 3 → ℕ) (bytes : ℕ) :
    Finite (Layout width ramSize bytes) := inferInstance

theorem card_le (bytes : ℕ) :
    Nat.card (Proof d bytes) ≤ Nat.card (Layout (widths d) (ramSizes d) bytes) :=
  Nat.card_le_card_of_injective (packProof d) (packProof_injective d)

theorem word_count (p : Proof d bytes) : (List.ofFn (packProof d p).2).length = 2049 :=
  List.length_ofFn

end
end ProtogaLattice.Akita.K30.Joint.Public

#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.headerFields_injective
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.packState_injective
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.packProof_injective
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.layout_finite
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.card_le
#audit_axioms ProtogaLattice.Akita.K30.Joint.Public.word_count
