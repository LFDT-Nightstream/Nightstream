import W24ReplayDisplay
import W24AdaptivePass

/-! DR-034. Recover the first 75 field draws from the input bytes and
the challenge oracle, one prefix at a time. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page Address cellsOf)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Terminal Replayer
open W24Link
open W24Link.PrefixLaw (K)
open DirectBytes (Draws)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {cfg : Protocol Id}

theorem request_eq {a b : Submission Id} {k : ℕ} (eq : ∀ j ≤ k, a.pages j = b.pages j) :
    request a k = request b k := by
  refine Address.ext (eq 0 (Nat.zero_le k)) ?_
  simp only [request, Pages.request, Pages.last, Address.take]
  apply List.ext_getElem
  · simp only [List.length_take, List.length_ofFn]
  intro i hi hi'
  rw [List.getElem_take, List.getElem_take, List.getElem_ofFn, List.getElem_ofFn]
  exact eq (i + 1) (by simp only [List.length_take] at hi; omega)

private theorem read_early {d : Draw} {k : Fin 75} (h : d = .early k) (r : d.Values) :
    PrefixLaw.read k (d.initial r) = cast (congrArg Draw.Values h) r := by
  subst d
  exact PrefixLaw.read_representative _ _

private theorem start_lt {k : ℕ} (h : k < 75) : ¬ ∃ j : Fin 7, Work.start j = k := by
  rintro ⟨j, rfl⟩
  fin_cases j <;> contradiction

namespace Input

variable (x : Input cfg)

def initialPages (u : PrefixLaw.Y) : Submission Id where
  raw := x.raw
  pages k := ⟨((x.entry, x.body.payload), CanonicalData.initial (blank K)),
    cellsOf (x.early (PrefixLaw.decode u)) k, 0, fun _ => none⟩

theorem initial_eq (u : PrefixLaw.Y) (d : Draws) (y : Coupling.Y) (j : ℕ) (le : j < 75)
    (same : ∀ k : Fin 75, k.val < j → u k = PrefixLaw.expected d k) :
    (x.initialPages u).pages j = (x.restored d y).pages j := by
  have cells := PrefixLaw.cells_congr x.body (cfg.registry x.entry).rows (PrefixLaw.decode u) d j le.le
    (by rw [PrefixLaw.expected_decode]; exact same)
  let pub := (x.publicFor d y).sealed
  let ms := messages pub x.proof
  have parts := Canonical.slices (E := K) (x.early d) pub x.proof ms
  have clear : CanonicalData.nonce32 pub x.proof ms j = 0 :=
    ite_eq_right (start_lt le)
  change (⟨_, _, _, _⟩ : Starstream.Message Id) =
    (⟨((x.entry, x.body.payload), _), Canonical.cells K (x.early d) pub x.proof ms j,
      CanonicalData.nonce32 pub x.proof ms j,
        Transaction.Wire.Native.Responses.atPage pub x.proof ms j⟩ : Starstream.Message Id)
  rw [parts.prefixCells j le.le, clear]
  simp only [CanonicalData.fromLog, Transaction.Wire.Native.Responses.atPage, ite_eq_left le]
  rw [early, early, cells]

def firstKey (i : Fin 75) (u : PrefixLaw.Y) := request (x.initialPages u) i.val

def toField (i : Fin 75) (u : PrefixLaw.Y) (v : Values (x.firstKey i u)) : PrefixLaw.Words i :=
  cast (congrArg Draw.Values (Ideal.early (x.initialPages u) i)) v

def firstPass : Adaptive.Run (Key Id) Values PrefixLaw.Y :=
  Adaptive.Run.gather x.firstKey x.toField (fun _ _ => (0, 0))

theorem firstBound : x.firstPass.Bound 75 :=
  Adaptive.Run.gather_bound ..

def draws (fs : Source Id) : Draws := PrefixLaw.decode (x.firstPass.run fs)

theorem firstReads (fs : Source Id) (y : Coupling.Y) (i : Fin 75) :
    PrefixLaw.read i (initial fs (request (x.restored (x.draws fs) y) i.val)) =
      PrefixLaw.expected (x.draws fs) i := by
  obtain ⟨u, earlier, answer⟩ := Adaptive.Run.gather_reads x.firstKey x.toField
    (fun _ _ => (0, 0)) fs i
  have addr : request (x.initialPages u) i.val = request (x.restored (x.draws fs) y) i.val := by
    apply request_eq
    intro j le
    apply x.initial_eq _ _ _ _ (by omega)
    intro k hk
    rw [draws, PrefixLaw.expected_decode]
    exact earlier k (by omega)
  rw [← addr]
  refine (read_early (Ideal.early _ i) (fs _)).trans ?_
  rw [draws, PrefixLaw.expected_decode]
  exact answer.symm

theorem checked (fs : Source Id) (y : Coupling.Y)
    (parsed : compact (cfg.registry x.entry) x.raw = some x.body)
    (ok : x.body.Checked (cfg.registry x.entry).rows (x.draws fs)) :
    PrefixChecks cfg.registry (frame (x.restored (x.draws fs) y) (initial fs)) x.body (x.draws fs) :=
  x.checkedPrefix _ _ parsed ok _ (x.firstReads fs y)

end Input
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.request_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.initial_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.firstBound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.firstReads
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.checked

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw
