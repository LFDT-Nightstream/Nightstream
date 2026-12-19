import W24AdaptiveOracle
import W24PrefixLaw
import W24Submission
import W24Witness

/-! DR-034 Small. The challenge address includes exactly the submitted
pages through the current request, in their original order. -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open ProtogaLattice.Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address Prefix transcript)
open Starstream (Transcript Oracle)
open W24Link.Work.Law (Stage stage)
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

abbrev Key (Id : Type) := Address (Starstream.Message Id) 568
abbrev Reply := W24Link.PrefixLaw.R
variable {Id : Type}

namespace Pages
variable {Wire Answer : Type} {n : ℕ}

def last (n : ℕ) (pages : ℕ → Wire) : Address Wire n :=
  ⟨pages 0, List.ofFn fun i : Fin n => pages (i.val + 1), by simp⟩

def request (n : ℕ) (pages : ℕ → Wire) (k : ℕ) : Address Wire n := (last n pages).take k

theorem rank (pages : ℕ → Wire) {k : ℕ} (h : k ≤ n) :
    (request n pages k).rest.length = k :=
  Address.length_take (by simpa [last] using h)

def frame (pages : ℕ → Wire) (table : Address Wire n → Answer) : Prefix Wire Answer n :=
  Address.rebuild table (last n pages)

theorem complete (pages : ℕ → Wire) (table : Address Wire n → Answer) :
    (frame pages table).rest.length = n := by
  simp [frame, Address.rebuild, last]

theorem wire (pages : ℕ → Wire) (table : Address Wire n → Answer) {k : ℕ} (h : k ≤ n) :
    (frame pages table).wire k = pages k := by
  cases k with
  | zero => rfl
  | succ k =>
    rw [Prefix.wire, List.getElem?_eq_getElem (show k < (frame pages table).rest.length by
      rw [complete]; exact h)]
    simp [frame, Address.rebuild, last]

theorem reply (pages : ℕ → Wire) (table : Address Wire n → Answer) {k : ℕ} (h : k < n) :
    (frame pages table).reply k = some (table (request n pages k)) := by
  rw [Prefix.reply, List.getElem?_eq_getElem (show k < (frame pages table).rest.length by
    rw [complete]; exact h)]
  simp [frame, Address.rebuild, request]

variable [Nonempty Answer] (accept : Prefix Wire Answer n → Prop)


theorem path_length (pages : ℕ → Wire) (table : Address Wire n → Answer) :
    ((transcript n accept).path pages table n).rest.length = n :=
  (transcript n accept).stage_path pages table
    (le_refl n)

theorem path_key (pages : ℕ → Wire) (table : Address Wire n → Answer) :
    ((transcript n accept).path pages table n).address = last n pages := by
  let p := (transcript n accept).path pages table n
  have length : p.rest.length = n := path_length accept pages table
  have sent (k : ℕ) (hk : k ≤ n) : p.wire k = pages k :=
    Starstream.finalWire accept pages table k hk
  refine Address.ext (sent 0 (Nat.zero_le n)) ?_
  change p.rest.map Prod.snd = List.ofFn (fun i : Fin n => pages (i.val + 1))
  apply List.ext_getElem
  · simp [length]
  intro k left _
  have hk : k < p.rest.length := by simpa using left
  have h := sent (k + 1) (by omega)
  rw [Prefix.wire, List.getElem?_eq_getElem hk] at h
  rw [List.getElem_map, List.getElem_ofFn]
  exact h

theorem path_frame (pages : ℕ → Wire) (table : Address Wire n → Answer) :
    (transcript n accept).path pages table n = frame pages table := by
  have h := (transcript n accept).rebuild_path pages table (le_refl n)
  change Address.rebuild table ((transcript n accept).path pages table n).address = (transcript n accept).path pages table n at h
  rw [path_key] at h
  exact h.symm

end Pages

def request (sub : Submission Id) := Pages.request 568 sub.pages
def frame (sub : Submission Id) (table : Oracle Id) : Transcript Id := Pages.frame sub.pages table

theorem rank (sub : Submission Id) {k : ℕ} (h : k ≤ 568) : (request sub k).rest.length = k :=
  Pages.rank sub.pages h

theorem complete (sub : Submission Id) (table : Oracle Id) :
    (frame sub table).rest.length = 568 := Pages.complete sub.pages table

theorem wire (sub : Submission Id) (table : Oracle Id) {k : ℕ} (h : k ≤ 568) :
    (frame sub table).wire k = sub.pages k := Pages.wire sub.pages table h

theorem reply (sub : Submission Id) (table : Oracle Id) {k : ℕ} (h : k < 568) :
    (frame sub table).reply k = some (table (request sub k)) := Pages.reply sub.pages table h

theorem path_frame (registry : Id → Compact.Statement) (s : W24.SetupVector)
    (sub : Submission Id) (table : Oracle Id) :
    path registry s sub table = frame sub table :=
  Pages.path_frame (Starstream.Accepted registry s) sub.pages table

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Pages.rank
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.rank
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Pages.complete
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.complete
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Pages.wire
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.wire
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Pages.reply
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.reply
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Pages.path_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Pages.path_key
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Pages.path_frame
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.path_frame

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
