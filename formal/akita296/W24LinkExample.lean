import W24LinkExtend
import W24LinkPositive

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



def blank (E : Type) [Zero E] {a b c k : ℕ} : Row E a b c k :=
  ⟨0, 0, 0, 0, 0⟩

def dataAt (s : Supply) (w : Table) (row : Row E 3 7 7 7) : Data E where
  opening₀ := openRoot s w row
  row₀ := row
  commit₁ := fun _ => 0
  opening₁ := fun _ => 0
  prefixRow := blank E
  witnessRow := blank E
  weight := 0
  commit₂ := fun _ => 0
  opening₂ := fun _ => 0
  row₂ := blank E
  commit₃ := fun _ => 0
  opening₃ := fun _ => 0
  row₃ := blank E
  scale₃ := 0
  commit₄ := fun _ => 0
  opening₄ := fun _ => 0
  row₄ := blank E
  scale₄ := 0
  commit₅ := fun _ => 0
  opening₅ := fun _ => 0
  row₅ := blank E
  scale₅ := 0
  state := 0
  rowL := blank E
  scaleL := 0
  partials := 0
  response := 0

abbrev Input (E : Type) := ((g : Fin 1) → (root.shape g).Payload) × Data E
abbrev Message (E : Type) := Page (Input E) E 4 33 3029804899

def opening (x : Message E) := x.data.2
def handle (x : Message E) := x.data.1

def suffix (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E] (s : Supply)
    (q : Path E (Message E)) :=
  Checks s Page.read opening handle (fun x _ => (opening x).row₀.value)
    (fun x _ => (opening x).row₀.coords) q

theorem suffixPath (s : Supply) (w : Table) (row : Row E 3 7 7 7)
    (live : ∀ i, 2 ^ 24 ≤ i → w i = 0) (fits : Fits E s w) :
    ∃ q, suffix E s q ∧ handle (q.wire 75) = (fun g => (commit (keys s g) w).1) ∧
      (opening (q.wire 75)).row₀.coords = row.coords := by
  let exactRow := {row with value := mle row.coords (lifted E w)}
  let x : Message E := ⟨(fun g => (commit (keys s g) w).1, dataAt s w exactRow), fun _ => (0, 0), 0, fun _ => none⟩
  let p : Path E (Message E) := ⟨x, List.replicate 75 ((legalReply E).choose, x),
    by rw [List.length_replicate]; decide⟩
  have first : p.wire 75 = x := by
    change (p.rest[74]?.map Prod.snd).getD x = x
    simp [p]
  have car : CanSend Page.read (@opening E) :=
    pageCanSend Prod.snd fun z => ⟨(x.data.1, z), rfl⟩
  obtain ⟨q, kept, ok⟩ := extend car s w handle (fun t _ => (opening t).row₀.value)
    (fun t _ => (opening t).row₀.coords) p (List.length_replicate)
    (by rw [first]; exact (by decide : 0 < responseTries)) (by rw [first]; rfl)
    rfl rfl (by rw [first]; rfl) (by rw [first]; rfl) live fits
  refine ⟨q, ok, ?_⟩
  rw [← Prefix.wire_take le_rfl q, kept, first]
  exact ⟨rfl, rfl⟩

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

/-- Even with no prover queries, the uniform setup and random oracle assign
positive probability to passing the entire suffix. This concerns the opening
checks alone, the application has its own prefix conditions. -/
theorem suffixPositive (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E] :
    ∃ prover : OracleComp (Address (Message E) 568) (Reply (Replay.CodeSlot E)) (ℕ → Message E),
      prover.QueryBound 0 ∧
        0 < 𝔼 setup, 𝔼 table : Address (Message E) 568 → Reply (Replay.CodeSlot E),
          if suffix E setup ((transcript 568 (suffix E setup)).final prover table)
          then (1 : ℝ) else 0 := by
  obtain ⟨q, ok, _⟩ := suffixPath 0 0 (blank E) (fun _ _ => rfl) (fits_zero E)
  exact positive (suffix E) 0 q ok.complete ok

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.suffixPositive
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.suffixPath
end
end ProtogaLattice.Akita.Fresh24.W24Link
