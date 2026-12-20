import W24ReadMovesRounds

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message}
  {k n : ℕ} {rs : List (List Ext × Ext)}
local notation "Reads" => ReadPath E pub proof messages
local notation "readAt" => readValue E pub proof messages

theorem ReadRounds.plain (h : ReadRounds E pub proof messages k n rs)
    (d : ℕ) (claim : Ext) {tail : List Move} (after : Reads (k+n) tail) :
    Reads k (plainPath (Ext.into (E := E)) d claim rs ++ tail) := by
  obtain ⟨rfl, values⟩ := h
  induction rs generalizing k claim with
  | nil => exact after
  | cons pair rs ih =>
    obtain ⟨msg, r⟩ := pair
    simp only [List.map_cons, Scalars] at values
    simp only [plainPath, List.cons_append, ReadPath]
    exact ⟨values.1, ih _ values.2 (by rwa [show k+1+rs.length = k+(rs.length+1) by omega])⟩

theorem ReadRounds.eqCode (h : ReadRounds E pub proof messages k n rs)
    (d : ℕ) {tail : List Move} (after : Reads (k+n) tail) :
    Reads k (eqCodePath (Ext.into (E := E)) d rs ++ tail) := by
  obtain ⟨rfl, values⟩ := h
  induction rs generalizing k with
  | nil => exact after
  | cons pair rs ih =>
    obtain ⟨msg, r⟩ := pair
    simp only [List.map_cons, Scalars] at values
    simp only [eqCodePath, List.cons_append, ReadPath]
    exact ⟨values.1, ih values.2 (by rwa [show k+1+rs.length = k+(rs.length+1) by omega])⟩

def ProductsRead (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message) (n : ℕ) :
    ℕ → List Product → Prop
  | _, [] => True
  | k, p :: ps => ReadRounds E pub proof messages k n p.rounds ∧
      readValue E pub proof messages (k+n) E = some p.gamma.into ∧
      ProductsRead E pub proof messages n (k+n+1) ps

theorem ProductsRead.tree {ps : List Product} {β : Type}
    (h : ProductsRead E pub proof messages n k ps)
    (last : ℕ → (ℕ → Ext) → List Ext → Ext → List Move)
    (run : ℕ → (ℕ → Ext) → List Ext → Ext → Option β)
    (nodes : ℕ) (weights : ℕ → Ext) (point : List Ext) (claim : Ext)
    (after : Option β → List Move) (stop : after none = [])
    (endRead : ∀ a w q v, Reads (k + ps.length * (n+1))
      (last a w q v ++ after (run a w q v))) :
    Reads k (treePath (Ext.into (E := E)) last ps nodes weights point claim ++
      after (treeRun run ps nodes weights point claim)) := by
  induction ps generalizing k nodes weights point claim with
  | nil =>
    simp only [List.length_nil, Nat.zero_mul, Nat.add_zero] at endRead
    exact endRead _ _ _ _
  | cons p ps ih =>
    rw [ProductsRead] at h
    rw [treePath, treeRun, List.append_assoc, List.cons_append]
    apply h.1.eqCode
    rw [ReadPath]
    cases eqRun claim Ext.one point p.rounds with
    | none => rw [stop]; trivial
    | some ended =>
      simp only
      split
      · rw [List.cons_append, ReadPath]
        refine ⟨h.2.1, ih h.2.2 _ _ _ _ ?_⟩
        rw [List.length_cons, Nat.succ_mul, show k + (ps.length * (n+1) + (n+1)) =
          k+n+1 + ps.length * (n+1) by omega] at endRead
        exact endRead
      · rw [stop]; trivial

theorem readBin {bin : Bool} {ζ : Ext} {tail : List Move}
    (binary : bin = true → readAt k E = some ζ.into)
    (after : Reads (k + bin.toNat) tail) :
    Reads k (binPath bin (ζ.into : E) ++ tail) := by
  cases bin
  · exact after
  · exact ⟨binary rfl, after⟩

theorem readTensor {r : Replayer} {l : ℕ}
    (eta : readAt k E = some (firstIn r ⟨l+1, "tensor.eta", none⟩).into)
    (rounds : ReadRounds E pub proof messages (k+1) n (roundsIn r ⟨l+1, "tensor.sumcheck", none⟩)) :
    Reads k (tensorMoves E r l n) := by
  simp only [tensorMoves, tensoredPath, Option.elim_some, tensorPath]
  split
  · trivial
  · split
    · rw [ReadPath]
      split
      · exact ⟨eta, rounds.plain _ _ (by trivial)⟩
      · trivial
    · trivial

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.ReadRounds.plain
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.ReadRounds.eqCode
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.ProductsRead.tree
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.readBin
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.readTensor

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
