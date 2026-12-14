import W22NativeReads
import W22NativeMoves

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.W22.Native

open NightstreamFPrime.Spec.Compression.Game (Move)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link.FieldReadout (arities leafAt binaryAt batchAt)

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
  simp only [tensorMoves, Fresh24.W24Link.tensorMoves, tensoredPath, Option.elim_some, tensorPath]
  split
  · trivial
  · split
    · rw [ReadPath]
      split
      · exact ⟨eta, rounds.plain _ _ (by trivial)⟩
      · trivial
    · trivial

structure ReadFold (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message)
    (k : ℕ) (r : Replayer) (l : ℕ) (F : Fold) : Prop where
  alpha : readValue E pub proof messages k E = some (wordsIn r l F).alpha.into
  tau₀ : readValue E pub proof messages (k+1) (Fin F.vars → E) =
    some (listFn F.vars ((wordsIn r l F).tau0.map Ext.into))
  tau₁ : readValue E pub proof messages (k+2) (Fin F.batch → E) =
    some (listFn F.batch ((wordsIn r l F).tau1.map Ext.into))
  products : ProductsRead E pub proof messages F.vars (k+3) (wordsIn r l F).stages
  leaf : F.euclidean = false → ReadRounds E pub proof messages (leafAt k F) F.vars
    (roundsIn r ⟨l, "range.leaf", none⟩)
  norm : F.euclidean = true →
    readValue E pub proof messages (leafAt k F) E = some (normsIn r l).merge.into ∧
    ReadRounds E pub proof messages (leafAt k F + 1) F.vars (normsIn r l).rounds ∧
    readValue E pub proof messages (leafAt k F + 1 + F.vars) E = some (normsIn r l).eta.into
  binary : F.compressed = true → readValue E pub proof messages (binaryAt k F) E = some (wordsIn r l F).binary.into
  batch : readValue E pub proof messages (batchAt k F) E = some (wordsIn r l F).batch.into
  fused : ReadRounds E pub proof messages (batchAt k F + 1) F.vars (wordsIn r l F).rounds

section

variable {r : Replayer} {l : ℕ} {F : Fold} (h : ReadFold E pub proof messages k r l F)
  (setup : Array Fq)

private theorem lastAt : k + 3 + (wordsIn r l F).stages.length * (F.vars+1) = leafAt k F := by
  simp [leafAt, arities, wordsIn, productsIn]

include h

private theorem plainTree (route : F.euclidean = false) (tail : List Move)
    (after : Reads (binaryAt k F) tail) :
    Reads (k+3) (treePath (Ext.into (E := E))
      (fun _ _ _ _ => leafPath (Ext.into (E := E)) (rangeLeaf (2 ^ F.logBasis))
        (roundsIn r ⟨l, "range.leaf", none⟩) (wordsIn r l F).image)
      (wordsIn r l F).stages 1 (fun _ => Ext.one) ((wordsIn r l F).point F.low) Ext.zero ++
      match rangeRun (2 ^ F.logBasis) (wordsIn r l F).stages (roundsIn r ⟨l, "range.leaf", none⟩)
          (wordsIn r l F).image ((wordsIn r l F).point F.low) with
      | none => []
      | some _ => tail) := by
  refine h.products.tree _ (leafRun (rangeLeaf (2 ^ F.logBasis))
    (roundsIn r ⟨l, "range.leaf", none⟩) (wordsIn r l F).image) _ _ _ _
    (fun o => match o with | none => [] | some _ => tail) rfl ?_
  intro a w q v
  rw [lastAt, leafPath, List.append_assoc]
  apply (h.leaf route).eqCode
  rw [binaryAt, ite_eq_right (by simp [route])] at after
  split
  · trivial
  · exact after

theorem ReadFold.fold : Reads k (foldPathIn E pub r l F setup F.vars F.batch) := by
  unfold foldPathIn
  split
  · rename_i route
    obtain ⟨merge, rounds, eta⟩ := h.norm route
    let W := wordsIn r l F
    let N := normsIn r l
    let tail := Move.draw (N.eta.into : E) :: binPath F.compressed (W.binary.into : E) ++
      Move.draw (W.batch.into : E) :: fusedPath E (stage2In pub r l F).fused W.rounds (finishIn setup r l F)
    have after : Reads (leafAt k F + 1 + F.vars) tail := by
      refine ⟨eta, ?_⟩
      rw [← show binaryAt k F = leafAt k F + 1 + F.vars + 1 by rw [binaryAt, ite_eq_left route]]
      exact readBin h.binary ⟨h.batch, h.fused.plain _ _ (by trivial)⟩
    refine ⟨h.alpha, h.tau₀, h.tau₁, ?_⟩
    refine h.products.tree _ (normRun (leafDegree F.logBasis) F.limit N.energy N.merge N.rounds
      N.virtual W.image) _ _ _ _ (fun o => match o with | none => [] | some _ => tail) rfl ?_
    intro a w q v
    rw [lastAt, normPath, List.cons_append, ReadPath]
    by_cases fits : N.energy ≤ F.limit
    · rw [ite_eq_left fits, List.cons_append, ReadPath, List.append_assoc]
      refine ⟨merge, rounds.plain _ _ ?_⟩
      split
      · trivial
      · exact after
    · have bad : ¬ energyFits N.energy F.limit = true := by simp [energyFits, fits]
      rw [ite_eq_right fits, normRun, ite_eq_right bad]
      trivial
  · rename_i route
    refine ⟨h.alpha, h.tau₀, h.tau₁, ?_⟩
    apply plainTree h (Bool.eq_false_iff.mpr route)
    exact readBin h.binary ⟨h.batch, h.fused.plain _ _ (by trivial)⟩

end

theorem ReadPath.append_count {a b : List Move} (ha : Reads k a)
    (hb : Reads (k + Fresh24.Factored.count a) b) : Reads k (a ++ b) := by
  induction a generalizing k with
  | nil => exact hb
  | cons m a ih =>
    cases m with
    | recv => exact ih ha hb
    | draw =>
      rw [ReadPath] at ha
      rw [Fresh24.Factored.count, show k+(Fresh24.Factored.count a+1) = k+1+Fresh24.Factored.count a by omega] at hb
      exact ⟨ha.1, ih ha.2 hb⟩

#audit_axioms ProtogaLattice.Akita.W22.Native.ReadPath.append_count
#audit_axioms ProtogaLattice.Akita.W22.Native.ReadRounds.plain
#audit_axioms ProtogaLattice.Akita.W22.Native.ReadRounds.eqCode
#audit_axioms ProtogaLattice.Akita.W22.Native.ProductsRead.tree
#audit_axioms ProtogaLattice.Akita.W22.Native.readBin
#audit_axioms ProtogaLattice.Akita.W22.Native.readTensor
#audit_axioms ProtogaLattice.Akita.W22.Native.ReadFold.fold

end
end ProtogaLattice.Akita.W22.Native
