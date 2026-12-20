import W22Selection

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Log (R : Registry) (r : Seed) (bytes : ℕ) :=
  List (Σ i, Key R r bytes i × Reply R r bytes i)

structure Programs (R : Registry) (bytes : ℕ) (Tape : Type) where
  Code : Fin 3 → Type
  idle : ∀ c, Code c
  eval : ∀ c, Code c → ∀ r, Folded → Supply → Tape → Log R r bytes →
    K30.Raw.Project (R.run c).app (List.ofFn r)

variable (R : Registry) {bytes : ℕ} {Tape : Type}
  (p : Family R bytes Tape) (pad : Padding R bytes) (P : Programs R bytes Tape)

abbrev Schedule := ∀ c, Fin 63 → P.Code c

variable (r : Seed) (b : Bank R r bytes) (v : Folded)

def tool (c : Fin 3) (u : P.Code c) : K30.Joint.Stage.Tool (deploy R r v) (Body bytes) Tape c :=
  fun s z log => P.eval c u r v s z
    ((p r s z).observeFrom (some v) (oracle R r b) log)

theorem original_view (c : Fin 3) (u : P.Code c) (s : Supply) (z : Tape) :
    tool R p P r b v c u s z
        (K30.Joint.Stage.trace (deploy R r v) (arm R p pad r b (some v) s z) (b (some v))) =
      P.eval c u r v s z ((p r s z).observed (oracle R r b)) :=
  congrArg (P.eval c u r v s z) ((p r s z).original_log (read R r bytes) (pad r) (some v) b)

def slot (c : Fin 3) (k : Fin (v.val c).val) : Fin 63 :=
  ⟨k.val, Nat.lt_of_lt_of_le k.isLt (Nat.le_of_lt_succ (v.val c).isLt)⟩

def plan (x : Schedule R P) : K30.Joint.Stage.Plan (deploy R r v) (Body bytes) Tape :=
  fun c k => tool R p P r b v c (x c (slot v c k))

theorem deeper (x y : Schedule R P) (c : Fin 3) (k : Fin (v.val c).val)
    (h : ∀ j, slot v c k < j → x c j = y c j) :
    K30.Joint.Stage.Deep (plan R p P r b v x) (plan R p P r b v y) c k :=
  fun j hj => congrArg (tool R p P r b v c) (h (slot v c j) hj)

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.original_view
#audit_axioms ProtogaLattice.Akita.Automatic.deeper
