import NightstreamFPrime.Export.BoundedDepth.FinalKey30InterleavedReads

/-! The count of the joint recording prover of the interleaved adversary of the join of the byte
verifier with the final verifier over `crates/ns-compress/artifacts/key30.aks` (`SPEC.md`
Algorithm 10; Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraph "The
prover P", and Theorem 10.17 in the form (161)).

- `Interleaved.Bound.toRun`, `liftRun_bound`, `ofComp_bound`, `walk_bound`, `jointGame_bound`: the
  joint game has at most `Q_T + Q + s₀ + 587` queries to its first oracle (the table of the final
  verifier and the sponge) and `Q_P + Q_dig + 3` queries to its second oracle.
- `jointResolve_coherent`: the addresses of the keys of one chain of the joint recording prover have
  the same key of each stage. The named keys of a sponge key have its session value, so they have
  its entry of the session oracle and its public input, and the joined keys of one public input
  keep the keys of each stage (`Replay.Model.resolveAt_chain`).
- `jointProver_spread`: the joint recording prover has at most `Q_T + Q + s₀ + 587` different
  queried keys of each stage. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

attribute [local instance low] Classical.propDecidable

section Bounds

variable {Point Point' Reply In Sess Fs Y Msg Dig Out X : Type}

theorem Interleaved.Bound.toRun (g : Point → Point')
    {A : Interleaved Point Reply In Sess Fs Y Msg Dig Out} {tables sessions queries digests : ℕ}
    (bounded : A.Bound tables sessions queries digests) :
    (A.toRun g).Bound (tables + queries) (sessions + digests) := by
  induction bounded with
  | done out tables sessions queries digests => exact .done _ _ _
  | table point next tables sessions queries digests each induction =>
      rw [show tables + 1 + queries = tables + queries + 1 by omega]
      exact .challenge _ _ _ _ fun answer => induction answer.2
  | session input next tables sessions queries digests each induction =>
      rw [show sessions + 1 + digests = sessions + digests + 1 by omega]
      exact .digest _ _ _ _ fun answer => induction answer.2
  | challenge point next tables sessions queries digests each induction =>
      rw [show tables + (queries + 1) = tables + queries + 1 by omega]
      exact .challenge _ _ _ _ fun answer => induction answer.1
  | digest message next tables sessions queries digests each induction =>
      rw [show sessions + (digests + 1) = sessions + digests + 1 by omega]
      exact .digest _ _ _ _ fun answer => induction answer.1

theorem liftRun_bound {run : Digest.Run Fs Y Msg Dig X} {queries digests : ℕ}
    (bounded : run.Bound queries digests) :
    (liftRun (Point' := Point') (Reply := Reply) (In := In) (Sess := Sess) run).Bound queries
      digests := by
  induction bounded with
  | done x queries digests => exact .done _ _ _
  | challenge point next queries digests each induction =>
      exact .challenge _ _ _ _ fun answer => induction answer.1
  | digest message next queries digests each induction =>
      exact .digest _ _ _ _ fun answer => induction answer.1

theorem ofComp_bound {computation : OracleComp Point' Reply X} {queries : ℕ}
    (bounded : computation.QueryBound queries) :
    (ofComp (Fs := Fs) (Y := Y) (Msg := Msg) (Dig := Dig) (In := In) (Sess := Sess)
      computation).Bound queries 0 := by
  induction bounded with
  | done x queries => exact .done _ _ _
  | query point next queries each induction =>
      exact .challenge _ _ _ _ fun answer => induction answer.2

end Bounds

/-- The walk of a protocol over `count` stages has `count` queries. -/
theorem walk_bound {Addr Reply Point Proof : Type}
    (protocol : Spec.Checkpoint.Protocol Addr Point Reply Proof) (proof : Proof) :
    ∀ (count : ℕ) (point : Point), (protocol.walk proof count point).QueryBound count
  | 0, _ => .done _ _
  | count + 1, _ => .query _ _ _ fun _ => walk_bound protocol proof count _

/-- Two elements of a list with one element or none are equal. -/
theorem eq_of_mem_short {α : Type} {l : List α} (short : l.length ≤ 1) {x y : α} (hx : x ∈ l)
    (hy : y ∈ l) : x = y := by
  match l, short, hx, hy with
  | [_], _, hx, hy => exact (List.mem_singleton.mp hx).trans (List.mem_singleton.mp hy).symm

section Joint

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public pubOf30 model30 Blocks30
  layout30)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.FieldExtensionRing NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open FinalCommon (laidSetup)

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

attribute [local instance] jointTables

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t L B C S D : ℕ}

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "one₀" => finalRoot_pos (laidSetup setup shape) shape

variable (A : Interleaved
    {a : Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t) //
      a.rest.length < finalRoot (laidSetup setup shape) shape}
    (Option Coord → CodeSlot K)
    (Address (Key30.Wire r K) (finalRoot (laidSetup setup shape) shape + t)) (Fin 4 → F)
    (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
    ((ℕ → Key30.Wire r K) × ByteArray))

include member in
/-- The joint game has at most `Q_T + Q + s₀ + 587` queries to the table of the final verifier and
the sponge, and at most `Q_P + Q_dig + 3` queries to the digest function and `H`: the queries of
`A`, the `s₀` stages of the walk to the batching root, the 587 sponge queries and the 2 digest
queries of the verifier, and the query of the verifier to `H`. -/
theorem jointGame_bound {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    {tables sessions queries digests : ℕ} (bounded : A.Bound tables sessions queries digests) :
    (jointGame setup shape base A).Bound (tables + queries + s₀ + 587)
      (sessions + digests + 3) := by
  unfold jointGame
  refine ((Interleaved.Bound.toRun Subtype.val bounded).bind fun out => ?_).mono
    (show tables + queries + (s₀ + 587) ≤ tables + queries + s₀ + 587 by omega)
    (show sessions + digests + (0 + 3) ≤ sessions + digests + 3 by omega)
  refine (ofComp_bound (walk_bound _ _ s₀ _)).bind fun p => ?_
  refine .digest _ _ 587 2 fun answer => ?_
  exact Digest.Run.Bound.map _ (liftRun_bound
    ((model30 (E := K) (Coord := Coord) member).verifierRun_bound _ out.2 ⟨zMax, rice, layout⟩))

/-- The addresses of the keys of one chain of the joint recording prover have the same key of each
stage (`Replay.Simulate.Coherent` for `Address.trim`). -/
theorem jointResolve_coherent {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (level : ℕ) :
    Replay.Simulate.Coherent
      (jointResolve setup shape member base (Coord := Coord) (t := t) (L := L) (B := B) (C := C)
        (S := S) (D := D))
      (jointDeps setup shape (r := r) (t := t) (L := L) (B := B) (C := C) (S := S))
      (Address.trim level) := by
  intro fs record point first second x y u v inFirst inSecond resolved resolved' trimmed trimmed'
  cases point with
  | inr a =>
      have chain : ∀ q ∈ jointDeps setup shape (L := L) (B := B) (C := C) (S := S) (Sum.inr a) ++
          [Sum.inr a], q = Sum.inr a := by
        intro q member
        unfold jointDeps at member
        rw [Sum.elim_inr, List.nil_append, List.mem_singleton] at member
        exact member
      rw [chain first inFirst] at resolved
      rw [chain second inSecond, resolved] at resolved'
      obtain rfl := Option.some.inj resolved'
      rw [trimmed] at trimmed'
      exact Option.some.inj trimmed'
  | inl b =>
      have chain : ∀ q ∈ jointDeps setup shape (r := r) (t := t) (S := S) (Sum.inl b) ++ [Sum.inl b],
          ∃ c, q = Sum.inl c ∧ c ∈ Replay.deps S b ++ [b] := by
        intro q member
        unfold jointDeps at member
        rw [Sum.elim_inl] at member
        rcases List.mem_append.mp member with dep | last
        · obtain ⟨c, inside, rfl⟩ := List.mem_map.mp dep
          exact ⟨c, rfl, List.mem_append_left _ inside⟩
        · exact ⟨b, List.mem_singleton.mp last, List.mem_append_right _ (List.mem_singleton_self _)⟩
      obtain ⟨b1, rfl, in1⟩ := chain first inFirst
      obtain ⟨b2, rfl, in2⟩ := chain second inSecond
      obtain ⟨⟨m1, h1⟩, e1, map1⟩ := Option.bind_eq_some_iff.mp resolved
      obtain ⟨a1, r1, rfl⟩ := Option.map_eq_some_iff.mp map1
      obtain ⟨⟨m2, h2⟩, e2, map2⟩ := Option.bind_eq_some_iff.mp resolved'
      obtain ⟨a2, r2, rfl⟩ := Option.map_eq_some_iff.mp map2
      obtain ⟨-, view1, sv1⟩ := sessionEntry_mem setup shape e1
      obtain ⟨-, -, sv2⟩ := sessionEntry_mem setup shape e2
      have toPoint : ∀ c ∈ Replay.deps S b ++ [b], ∀ h, h ∈ sessionValues c.events →
          h ∈ sessionValues b.events := by
        intro c inside h has
        rcases List.mem_append.mp inside with dep | last
        · exact sessionValues_dep dep has
        · rw [List.mem_singleton.mp last] at has
          exact has
      have h12 : h1 = h2 := eq_of_mem_short (length_sessionValues b.events)
        (toPoint b1 in1 h1 (by rw [sv1]; exact List.mem_singleton_self _))
        (toPoint b2 in2 h2 (by rw [sv2]; exact List.mem_singleton_self _))
      have same : sessionEntry setup shape b1.events record =
          sessionEntry setup shape b2.events record := by
        unfold sessionEntry
        rw [sv1, sv2, h12]
      rw [same, e2] at e1
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj e1)
      obtain ⟨erased, bits⟩ := (model30 (E := K) (Coord := Coord) member).assembly
        (pubV := pubAt setup shape base m2 h2) ⟨zMax, rice, layout⟩ scripted
      have lengths := congrArg (fun z : Address (Key30.Wire r K) (s₀ + t) => z.rest.length) view1
      simp only [viewAt, List.length_append, List.length_take, List.length_singleton] at lengths
      have long : s₀ - 1 ≤ (prefixOf (Reply := Unit) m2).rest.length := by
        rw [← Prefix.length_address, address_prefixOf]
        omega
      by_cases below : level < s₀
      · unfold jointKey at trimmed trimmed'
        rw [joinAddress_trim_below one₀ _ long a1 below] at trimmed
        rw [joinAddress_trim_below one₀ _ long a2 below] at trimmed'
        exact (Option.some.inj trimmed).symm.trans (Option.some.inj trimmed')
      · obtain ⟨j, rfl⟩ : ∃ j, level = s₀ + j := ⟨level - s₀, by omega⟩
        unfold jointKey at trimmed trimmed'
        rw [joinAddress_trim_above one₀ _ long a1 j] at trimmed
        rw [joinAddress_trim_above one₀ _ long a2 j] at trimmed'
        obtain ⟨u', tu, rfl⟩ := Option.map_eq_some_iff.mp trimmed
        obtain ⟨v', tv, rfl⟩ := Option.map_eq_some_iff.mp trimmed'
        exact congrArg _ ((model30 (E := K) (Coord := Coord) member).resolveAt_chain erased bits
          (Replay.fresh _) t _ _ b in1 in2 r1 r2 tu tv)

/-- The count `Protocol.Spread` of the joint recording prover: for an interleaved adversary with at
most `Q_T` queries to the table of the final verifier and `Q` sponge queries, at most
`Q_T + Q + s₀ + 587` different queried keys of each stage, for each verifier `accept` of the
transcript. Each query of the joint game to its first oracle adds the keys of one chain, and the
new addresses of one chain have one key of each stage (`jointResolve_coherent`,
`Replay.Simulate.compDeps_closed_classes`). -/
theorem jointProver_spread {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops)
    (aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hashJ : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (accept : Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) → Prop)
    {tables sessions queries digests : ℕ} (bounded : A.Bound tables sessions queries digests) :
    (transcript (s₀ + t) accept).Spread (jointProver setup shape member base blocks A aux hashJ)
      (tables + queries + s₀ + 587) := by
  refine Protocol.Spread.of_card _ _ fun table level => ?_
  unfold jointProver
  rw [OracleComp.queries_map]
  exact Replay.Simulate.compDeps_closed_classes (jointResolve setup shape member base)
    (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux hashJ
    (jointResolve_local setup shape member base layout scripted) (jointDeps_closed setup shape)
    (Address.trim level) (jointResolve_coherent setup shape member base layout scripted level)
    (jointGame_bound setup shape member base A layout bounded)

end Joint

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
