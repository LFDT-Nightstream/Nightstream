import NightstreamFPrime.Export.BoundedDepth.FinalKey30Interleaved

/-! The law of the recording prover of the interleaved adversary of the join of the byte verifier
with the final verifier over `crates/ns-compress/artifacts/key30.aks` (`SPEC.md` Algorithm 10;
Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraphs "The prover P" and
"Simulation", and Section 10.3; `SECURITY_MODEL.md`, `[SPONGE]` under `[P2-PERM]`, and
`[KECCAK]`).

- `expect_sum_prod`: a uniform function on `α ⊕ β` to `γ × δ` gives a pair of independent uniform
  functions `α → γ` and `β → δ`.
- `Interleaved.toRun` is the interleaved adversary as an algorithm `Digest.Run` with two oracles:
  the table of the final verifier and the sponge as one oracle on `Fs ⊕ Point` with answers
  `Y × Reply`, and the digest function and the session oracle as one oracle on `Msg ⊕ In` with
  answers `Dig × Sess` (`eval_toRun`). `liftRun` and `ofComp` give the verifier and the walk of the
  final verifier in this form.
- The joint recording prover on the table of the final verifier. `jointResolve`: a key of the
  table below the batching root is its own address; a sponge key whose session value is the
  answer of a view `m` in the record of the queries to `H` (`sessionEntry`) gets the joined key
  (`jointKey`) of its address in the byte verifier for `pubAt m h`. `jointDeps` and `jointPhi` are
  the named keys and the stage maps. `jointResolve_local`, `jointDeps_closed`, `jointPhi_fibres`
  and `jointResolve_back` (`jointBack` is the inverse) are the hypotheses of
  `Replay.Simulate.simulateDeps_law`: the address of a sponge key fixes the view, so the answer of
  `H`, the public input and the key.
- `jointGame` is the game for the two oracles (the adversary, the walk of the final verifier to
  the batching root, the query to `H`, the verifier), and `jointGame_eval` its output.
  `interleaved_law`: the output of the joint game in the joint recording prover has the law of the
  real experiment with four independent uniform tables, with no condition on the bad events. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

attribute [local instance low] Classical.propDecidable

section Marginal

/-- A uniform function on `α ⊕ β` to `γ × δ` gives two independent uniform functions: the first
part of its answers on `α` and the second part of its answers on `β`. -/
theorem expect_sum_prod {α β γ δ : Type} [Fintype α] [DecidableEq α] [Fintype β] [DecidableEq β]
    [Fintype γ] [Nonempty γ] [Fintype δ] [Nonempty δ] (F : (α → γ) → (β → δ) → ℝ) :
    𝔼 f : α ⊕ β → γ × δ, F (fun a => (f (.inl a)).1) (fun b => (f (.inr b)).2) =
      𝔼 g : α → γ, 𝔼 h : β → δ, F g h := by
  have split : 𝔼 f : α ⊕ β → γ × δ, F (fun a => (f (.inl a)).1) (fun b => (f (.inr b)).2) =
      𝔼 u : α → γ × δ, 𝔼 v : β → γ × δ, F (fun a => (u a).1) (fun b => (v b).2) := by
    rw [Fintype.expect_equiv (Equiv.sumArrowEquivProdArrow α β (γ × δ))
      (fun f => F (fun a => (f (.inl a)).1) (fun b => (f (.inr b)).2))
      (fun uv => F (fun a => (uv.1 a).1) (fun b => (uv.2 b).2)) fun _ => rfl]
    rw [← Finset.univ_product_univ, Finset.expect_product]
  have first : ∀ G : (α → γ) → ℝ, 𝔼 u : α → γ × δ, G (fun a => (u a).1) = 𝔼 g : α → γ, G g :=
    fun G => by
      rw [Fintype.expect_equiv (Equiv.arrowProdEquivProdArrow α (fun _ => γ) (fun _ => δ))
        (fun u => G fun a => (u a).1) (fun gk => G gk.1) fun _ => rfl]
      rw [← Finset.univ_product_univ, Finset.expect_product]
      exact Finset.expect_congr rfl fun g _ => by
        dsimp only
        exact Finset.expect_const Finset.univ_nonempty _
  have second : ∀ G : (β → δ) → ℝ, 𝔼 v : β → γ × δ, G (fun b => (v b).2) = 𝔼 h : β → δ, G h :=
    fun G => by
      rw [Fintype.expect_equiv (Equiv.arrowProdEquivProdArrow β (fun _ => γ) (fun _ => δ))
        (fun v => G fun b => (v b).2) (fun kh => G kh.2) fun _ => rfl]
      rw [← Finset.univ_product_univ, Finset.expect_product, Finset.expect_comm]
      exact Finset.expect_congr rfl fun h _ => by
        dsimp only
        exact Finset.expect_const Finset.univ_nonempty _
  rw [split, first fun g => 𝔼 v : β → γ × δ, F g fun b => (v b).2]
  exact Finset.expect_congr rfl fun g _ => second (F g)

end Marginal

section Encode

variable {Point Point' Reply In Sess Fs Y Msg Dig Out X : Type}

/-- The interleaved adversary as an algorithm with two oracles: a query to the table at `point` is
a query of the first oracle at `.inr (g point)` that reads the second part of the answer, a query to
`H` is a query of the second oracle at `.inr input` that reads the second part, and the sponge and
the digest function are the first parts of the two oracles. -/
def Interleaved.toRun (g : Point → Point') :
    Interleaved Point Reply In Sess Fs Y Msg Dig Out →
      Digest.Run (Fs ⊕ Point') (Y × Reply) (Msg ⊕ In) (Dig × Sess) Out
  | .done out => .done out
  | .table point next => .challenge (.inr (g point)) fun answer => (next answer.2).toRun g
  | .session input next => .digest (.inr input) fun answer => (next answer.2).toRun g
  | .challenge point next => .challenge (.inl point) fun answer => (next answer.1).toRun g
  | .digest message next => .digest (.inl message) fun answer => (next answer.1).toRun g

theorem Interleaved.eval_toRun (g : Point → Point') (fs : Fs ⊕ Point' → Y × Reply)
    (hash : Msg ⊕ In → Dig × Sess) (A : Interleaved Point Reply In Sess Fs Y Msg Dig Out) :
    (A.toRun g).eval fs hash =
      A.eval (fun point => (fs (.inr (g point))).2) (fun input => (hash (.inr input)).2)
        (fun point => (fs (.inl point)).1) (fun message => (hash (.inl message)).1) := by
  induction A with
  | done out => rfl
  | table point next induction => exact induction _
  | session input next induction => exact induction _
  | challenge point next induction => exact induction _
  | digest message next induction => exact induction _

/-- A run with the sponge and the digest function as the first parts of the two oracles. -/
def liftRun : Digest.Run Fs Y Msg Dig X →
    Digest.Run (Fs ⊕ Point') (Y × Reply) (Msg ⊕ In) (Dig × Sess) X
  | .done x => .done x
  | .challenge point next => .challenge (.inl point) fun answer => liftRun (next answer.1)
  | .digest message next => .digest (.inl message) fun answer => liftRun (next answer.1)

theorem eval_liftRun (fs : Fs ⊕ Point' → Y × Reply) (hash : Msg ⊕ In → Dig × Sess)
    (run : Digest.Run Fs Y Msg Dig X) :
    (liftRun (Point' := Point') (Reply := Reply) (In := In) (Sess := Sess) run).eval fs hash =
      run.eval (fun point => (fs (.inl point)).1) (fun message => (hash (.inl message)).1) := by
  induction run with
  | done x => rfl
  | challenge point next induction => exact induction _
  | digest message next induction => exact induction _

/-- An algorithm with the oracle of the table as a run whose table queries are queries of the first
oracle at `.inr point` that read the second part of the answer. -/
def ofComp : OracleComp Point' Reply X →
    Digest.Run (Fs ⊕ Point') (Y × Reply) (Msg ⊕ In) (Dig × Sess) X
  | .done x => .done x
  | .query point next => .challenge (.inr point) fun answer => ofComp (next answer.2)

theorem eval_ofComp (fs : Fs ⊕ Point' → Y × Reply) (hash : Msg ⊕ In → Dig × Sess)
    (computation : OracleComp Point' Reply X) :
    (ofComp (Fs := Fs) (Y := Y) (Msg := Msg) (Dig := Dig) (In := In) (Sess := Sess)
      computation).eval fs hash = computation.run fun point => (fs (.inr point)).2 := by
  induction computation with
  | done x => rfl
  | query point next induction => exact induction _

end Encode

section Joint

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot Public pubOf30 model30 Blocks30
  layout30)
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.FieldExtensionRing NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims)
open FinalCommon (laidSetup)

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

/-- A stage input with the messages of a key and one fixed answer at each stage. -/
noncomputable def prefixOf {Wire Reply : Type} [Nonempty Reply] {total : ℕ}
    (m : Address Wire total) : Prefix Wire Reply total :=
  m.rebuild fun _ => Classical.arbitrary Reply

theorem address_prefixOf {Wire Reply : Type} [Nonempty Reply] {total : ℕ} (m : Address Wire total) :
    (prefixOf (Reply := Reply) m).address = m :=
  Address.address_rebuild _ m

/-- The digest queries of a record of the two digest oracles, with their digests. -/
def digestsOf {Msg In Dig Sess : Type} (record : List ((Msg ⊕ In) × (Dig × Sess))) :
    List (Msg × Dig) :=
  record.filterMap fun entry => Sum.elim (fun message => some (message, entry.2.1))
    (fun _ => none) entry.1

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits)
  (shape : Claims logicalWidth publicFits) {r : Key30.Row} (member : r ∈ Key30.rows)
  (base : Public) {Coord : Type} [Fintype Coord] [DecidableEq Coord] (blocks : Blocks30 r Coord)
  {t L B C S D : ℕ}

local notation "s₀" => finalRoot (laidSetup setup shape) shape

local notation "Wire₀" => Key30.Wire r K

local notation "Reply₀" => Option Coord → CodeSlot K

local notation "one₀" => finalRoot_pos (laidSetup setup shape) shape

/-- The public input of the byte verifier for an input `m` of the session oracle and its answer
`h`: `pubOf30` with the session `sessionArray h` at the stage input of the messages of `m`. -/
noncomputable def pubAt (m : Address (Key30.Wire r K) (s₀ + t)) (h : Fin 4 → F) : Public :=
  pubOf30 r base (fun _ => sessionArray h) s₀ (prefixOf (Reply := Unit) m)

/-- The joined key of a key `a` of the byte verifier after the messages of `m`. -/
noncomputable def jointKey (m : Address (Key30.Wire r K) (s₀ + t))
    (a : Address (Key30.Wire r K) t) :
    Address (Key30.Wire r K) (s₀ + t) :=
  joinAddress one₀ (rootMessage s₀ (prefixOf (Reply := Unit) m)) (prefixOf (Reply := Unit) m) a

/-- The entry of the session oracle for the events of a sponge key, in a record of the two digest
oracles, the newest first: the newest query `m` to `H` such that `m` is a view
(`viewAt one m = m`) and its answer is the session value of the events. -/
noncomputable def sessionEntry (events : List Replay.Duplex.Event)
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F)))) :
    Option (Address (Key30.Wire r K) (s₀ + t) × (Fin 4 → F)) :=
  record.findSome? fun entry => Sum.elim (fun _ => none)
    (fun m => if viewAt one₀ m = m ∧ sessionValues events = [entry.2.2] then some (m, entry.2.2)
      else none) entry.1

theorem sessionEntry_mem {events : List Replay.Duplex.Event}
    {record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F)))} {m : Address (Key30.Wire r K) (s₀ + t)} {h : Fin 4 → F}
    (found : sessionEntry setup shape events record = some (m, h)) :
    (∃ d, (.inr m, (d, h)) ∈ record) ∧ viewAt one₀ m = m ∧ sessionValues events = [h] := by
  obtain ⟨entry, inside, read⟩ := List.exists_of_findSome?_eq_some found
  rcases entry with ⟨message | input, d, h'⟩
  · simp at read
  · simp only [Sum.elim_inr] at read
    split at read
    · rename_i holds
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj read)
      exact ⟨⟨d, inside⟩, holds⟩
    · cases read

/-- The address of a query of the joint recording prover: a key of the table below the batching
root is its own address; a sponge key whose session value is the answer of a view `m` of the
record gets the joined key of its address in the byte verifier for `pubAt m h`; each other query
has no address. -/
noncomputable def jointResolve
    (fs : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F)))) :
    Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Option (Address (Key30.Wire r K) (s₀ + t))
  | .inl point => (sessionEntry setup shape point.events record).bind fun entry =>
      ((model30 (E := K) (Coord := Coord) member).resolveAt t
        ((pubAt setup shape base entry.1 entry.2).withSponge Replay.Duplex.empty)
        (fun key => (fs (.inl key)).1) (digestsOf record) point).map
        (jointKey setup shape entry.1)
  | .inr a => if a.rest.length < s₀ then some a else none

/-- The keys at which `jointResolve` reads the table: the keys of `Replay.deps` of a sponge key,
and none for a key of the table. -/
noncomputable def jointDeps :
    Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      List (Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t)) :=
  Sum.elim (fun point => (Replay.deps S point).map .inl) fun _ => []

/-- The map `φ` of the joint recording prover: the stage map `phiAt` on the sponge part of the
answer of a sponge key, and the reply of the table for a key of the table. -/
noncomputable def jointPhi :
    Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      (Option Coord → CodeSlot K) × (Replay.Sponge.Y S C × (Option Coord → CodeSlot K)) →
        Replay.Sponge.Y S C × (Option Coord → CodeSlot K) :=
  Sum.elim (fun point x =>
      ((model30 (E := K) (Coord := Coord) member).phiAt blocks point (x.1, x.2.1), x.2.2))
    fun _ x => (x.2.1, x.1)

/-- `jointResolve` reads the table only at the keys of `jointDeps`. -/
theorem jointResolve_local {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) :
    Replay.Simulate.DepsLocal
      (jointResolve setup shape member base (Coord := Coord) (t := t) (L := L) (B := B) (C := C)
        (S := S) (D := D))
      (jointDeps setup shape (r := r) (t := t) (L := L) (B := B) (C := C) (S := S)) := by
  intro fs other record query same
  cases query with
  | inr a => rfl
  | inl point =>
      show (sessionEntry setup shape point.events record).bind _ =
        (sessionEntry setup shape point.events record).bind _
      congr 1
      funext entry
      congr 1
      obtain ⟨-, bits⟩ := (model30 (E := K) (Coord := Coord) member).assembly
        (pubV := pubAt setup shape base entry.1 entry.2) ⟨zMax, rice, layout⟩ scripted
      refine (model30 (E := K) (Coord := Coord) member).resolveAt_local bits t
        (fun key => (fs (.inl key)).1) (fun key => (other (.inl key)).1) (digestsOf record) point
        fun key inside => congrArg Prod.fst (same (.inl key) ?_)
      unfold jointDeps
      rw [Sum.elim_inl]
      exact List.mem_map.mpr ⟨key, inside, rfl⟩

/-- The keys that a key of `jointDeps` names are before it. -/
theorem jointDeps_closed :
    Replay.Simulate.DepsClosed
      (jointDeps setup shape (r := r) (t := t) (L := L) (B := B) (C := C) (S := S)) := by
  intro query before key after split named inside
  cases query with
  | inr a =>
      unfold jointDeps at split
      rw [Sum.elim_inr] at split
      exact absurd split.symm (by simp)
  | inl point =>
      unfold jointDeps at split
      rw [Sum.elim_inl] at split
      obtain ⟨before', rest', depsSplit, rfl, restMap⟩ := List.map_eq_append_iff.mp split
      obtain ⟨key', after', rfl, rfl, rfl⟩ := List.map_eq_cons_iff.mp restMap
      unfold jointDeps at inside
      rw [Sum.elim_inl] at inside
      obtain ⟨n, nIn, rfl⟩ := List.mem_map.mp inside
      exact List.mem_map.mpr
        ⟨n, Replay.deps_closed S point before' key' after' depsSplit n nIn, rfl⟩

/-- Each fibre of `jointPhi` has `|Reply|` elements. -/
theorem jointPhi_fibres
    (query : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t))
    (value : Replay.Sponge.Y S C × (Option Coord → CodeSlot K)) :
    Nat.card {x // jointPhi setup shape member blocks query x = value} =
      Fintype.card (Option Coord → CodeSlot K) := by
  cases query with
  | inl point =>
      rw [← (model30 (E := K) (Coord := Coord) member).card_phiAt blocks point value.1]
      refine Nat.card_congr
        { toFun := fun x => ⟨(x.1.1, x.1.2.1), congrArg Prod.fst x.2⟩
          invFun := fun y => ⟨(y.1.1, (y.1.2, value.2)), Prod.ext y.2 rfl⟩
          left_inv := fun x =>
            Subtype.ext (Prod.ext rfl (Prod.ext rfl (congrArg Prod.snd x.2).symm))
          right_inv := fun y => rfl }
  | inr a =>
      rw [← Nat.card_eq_fintype_card]
      refine Nat.card_congr
        { toFun := fun x => x.1.2.2
          invFun := fun reply => ⟨(value.2, (value.1, reply)), rfl⟩
          left_inv := fun x => Subtype.ext (Prod.ext (congrArg Prod.snd x.2).symm
            (Prod.ext (congrArg Prod.fst x.2).symm rfl))
          right_inv := fun reply => rfl }

/-- Each page of the byte verifier for a public input with the groups of `ofNote30 … note` has the
statement of `note`. -/
theorem normalNote_stagePage30_of {pub : Public} {session : ByteArray} {note : Key30.Note r K}
    (groups : pub.groups = (Replay.ofNote30 r base session note).groups) (proof : ByteArray)
    (messages : Array Replay.Message) (tLast : ℕ → Rq Key30.terminal.innerDegree)
    (eLast : Rq Key30.terminal.innerDegree) (k : ℕ) :
    normalNote (Replay.stagePage30 (E := K) r pub proof messages tLast eLast k).data =
      normalNote note := by
  obtain ⟨commit, value, place⟩ := Replay.stagePage30_statement (E := K) r pub proof messages
    tLast eLast k
  have commits :
      Replay.rootCommit30 r pub = Replay.rootCommit30 r (Replay.ofNote30 r base session note) := by
    unfold Replay.rootCommit30
    rw [groups]
  have values : Replay.rootValue30 (E := K) pub =
      Replay.rootValue30 (E := K) (Replay.ofNote30 r base session note) := by
    unfold Replay.rootValue30
    rw [groups]
  have points : Replay.rootPoint pub = Replay.rootPoint (Replay.ofNote30 r base session note) := by
    funext g
    unfold Replay.rootPoint
    rw [groups]
  refine normalNote_eq ((commit.trans commits).trans Replay.rootCommit30_ofNote30)
    ((value.trans values).trans Replay.rootValue30_ofNote30) ?_
  funext g i
  have row := List.ofFn_injective (congrFun place g)
  refine (congrFun row i).trans ?_
  show (((Replay.rootPoint pub g).getD i Replay.Ext.zero).into : K) = note.point g i
  rw [points]
  exact Replay.rootPoint_ofNote30 g i

/-- The key of the byte verifier of a joined key `J` after the messages of `m`, for the public
input `pubAt m h`: a key of a stage of this public input whose joined key is `J`, and a fixed key
when no key is. -/
noncomputable def byteKey (m : Address (Key30.Wire r K) (s₀ + t)) (h : Fin 4 → F)
    (J : Address (Key30.Wire r K) (s₀ + t)) : Address (Key30.Wire r K) t :=
  if found : ∃ a ∈ stageKeys (Replay.pages30 K member)
      ((pubAt setup shape base m h).withSponge Replay.Duplex.empty) t,
      jointKey setup shape m a = J then
    Classical.choose found
  else ⟨J.first, [], Nat.zero_le _⟩

/-- The inverse of `jointResolve` for the answers `H` of the session oracle: a key of rank below
the batching root is a key of the table; each other key is the sponge key `backAt` of its key of
the byte verifier for the public input of its view and the answer of `H` at the view. -/
noncomputable def jointBack (H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F)
    (fs : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (J : Address (Key30.Wire r K) (s₀ + t)) :
    Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) :=
  if J.rest.length < s₀ then .inr J else
    .inl ((model30 (E := K) (Coord := Coord) member).backAt
      ((pubAt setup shape base (viewAt one₀ J) (H (viewAt one₀ J))).withSponge
        Replay.Duplex.empty)
      (fun key => (fs (.inl key)).1)
      (byteKey setup shape member base (viewAt one₀ J) (H (viewAt one₀ J)) J))

/-- For a record of the answers of the two digest oracles, an address that `jointResolve` gives for
a query is the address of this query only: `jointBack` with the answers of `H` gives the query
back. -/
theorem jointResolve_back {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    (hash : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F))
    (fs : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (record : List ((Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) ×
      (Replay.Bytes 32 × (Fin 4 → F))))
    (honest : ∀ entry ∈ record, entry.2 = hash entry.1)
    (query : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t))
    (address : Address (Key30.Wire r K) (s₀ + t))
    (resolved : jointResolve setup shape member base fs record query = some address) :
    jointBack setup shape member base (fun m => (hash (.inr m)).2) fs address = query := by
  cases query with
  | inr a =>
      change (if a.rest.length < s₀ then some a else none) = some address at resolved
      split at resolved
      · rename_i below
        obtain rfl := Option.some.inj resolved
        unfold jointBack
        rw [ite_eq_left below]
      · cases resolved
  | inl point =>
      change (sessionEntry setup shape point.events record).bind _ = some address at resolved
      obtain ⟨⟨m, h⟩, entry, mapped⟩ := Option.bind_eq_some_iff.mp resolved
      obtain ⟨a, byteResolved, rfl⟩ := Option.map_eq_some_iff.mp mapped
      obtain ⟨⟨d, mem⟩, view, -⟩ := sessionEntry_mem setup shape entry
      have answer : h = (hash (.inr m)).2 := congrArg Prod.snd (honest _ mem)
      obtain ⟨erased, -⟩ := (model30 (E := K) (Coord := Coord) member).assembly
        (pubV := pubAt setup shape base m h) ⟨zMax, rice, layout⟩ scripted
      have erased30 : ((pubAt setup shape base m h).withSponge Replay.Duplex.empty).ops.toList.map
          Replay.Op.erase = Replay.skeleton (layout30 r 0 0) :=
        (Replay.table30 r member).erased (L := base.layout) ⟨zMax, rice, layout⟩ scripted
      have keyed : a ∈ stageKeys (Replay.pages30 K member)
          ((pubAt setup shape base m h).withSponge Replay.Duplex.empty) t :=
        resolveAt_stageKeys _ byteResolved
      have lengths := congrArg (fun x : Address (Key30.Wire r K) (s₀ + t) => x.rest.length) view
      simp only [viewAt, List.length_append, List.length_take, List.length_singleton] at lengths
      have long : s₀ - 1 ≤ (prefixOf (Reply := Unit) m).rest.length := by
        rw [← Prefix.length_address, address_prefixOf]
        omega
      have outside : ¬ (jointKey setup shape m a).rest.length < s₀ :=
        joinAddress_outside one₀ (rootMessage s₀ (prefixOf (Reply := Unit) m)) long a
      obtain ⟨proof, messages, tLast, eLast, first⟩ :=
        (model30 (E := K) (Coord := Coord) member).resolveAt_first byteResolved
      have statement : normalNote a.first.data =
          normalNote ((prefixOf (Reply := Unit) m).wire s₀).data := by
        rw [first]
        exact normalNote_stagePage30_of (pub := (((pubAt setup shape base m h).withSponge
            Replay.Duplex.empty).reideal
              (some (Replay.Sponge.answerOf fun key => (fs (.inl key)).1))))
          (session := sessionArray h) (note := ((prefixOf (Reply := Unit) m).wire s₀).data) base rfl
          proof messages (fun _ => 0) 0 0
      have viewed : viewAt one₀ (jointKey setup shape m a) = m := by
        unfold jointKey
        rw [viewAt_joinAddress one₀ _ long a statement, address_prefixOf, view]
      have chosen : byteKey setup shape member base m h (jointKey setup shape m a) = a := by
        have found : ∃ a' ∈ stageKeys (Replay.pages30 K member)
            ((pubAt setup shape base m h).withSponge Replay.Duplex.empty) t,
            jointKey setup shape m a' = jointKey setup shape m a := ⟨a, keyed, rfl⟩
        unfold byteKey
        rw [dite_eq_left found]
        obtain ⟨inside', same⟩ := Classical.choose_spec found
        exact joinAddress_injOn30 member erased30 (Replay.fresh _) one₀
          (prefixOf (Reply := Unit) m) inside' keyed same
      unfold jointBack
      dsimp only
      rw [ite_eq_right outside, viewed, ← answer, chosen]
      exact congrArg Sum.inl ((model30 (E := K) (Coord := Coord) member).resolveAt_back erased
        (show 587 - 1 ≤ t by omega) _ _ point a byteResolved)

/-- The tables of the joint recording prover are finite. The instance search of Lean 4.36 does not
find `Pi.instFintype` for this type. -/
noncomputable abbrev jointTables (W R : Type) [Fintype W] [DecidableEq W] [Fintype R] :
    Fintype (Replay.Sponge.Base L B C ⊕ W → Replay.Sponge.Y S C × R) :=
  Pi.instFintype

attribute [local instance] jointTables

/-- The run of the joint game for an interleaved adversary `A`, with the table of the final verifier
and the sponge as one oracle, and the digest function and the session oracle `H` as one oracle:
`A`; then the walk of the final verifier to the stage input `p` of the batching root of the wires
of `A`; then the query of the verifier to `H` at the view of `p`; then `Replay.verifierRun` of
`pubOf30` with this session at `p` on the bytes of `A`. The output is the output of `A`, `p` and the
verdict. -/
noncomputable def jointGame
    (A : Interleaved {a : Address (Key30.Wire r K) (s₀ + t) // a.rest.length < s₀}
      (Option Coord → CodeSlot K) (Address (Key30.Wire r K) (s₀ + t)) (Fin 4 → F)
      (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
      ((ℕ → Key30.Wire r K) × ByteArray)) :
    Digest.Run (Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t))
      (Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
      (Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t)) (Replay.Bytes 32 × (Fin 4 → F))
      (((ℕ → Key30.Wire r K) × ByteArray) ×
        Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) × Replay.Outcome) :=
  (A.toRun Subtype.val).bind fun out =>
    (ofComp ((transcript (s₀ + t) fun _ => True).walk out.1 s₀
      ((transcript (s₀ + t) fun _ => True).root out.1))).bind fun p =>
        .digest (.inr (viewAt one₀ p.address)) fun answer =>
          (liftRun (Replay.verifierRun (pubOf30 r base (fun _ => sessionArray answer.2) s₀ p)
            out.2)).map fun outcome => (out, p, outcome)

omit [Fintype Coord] [DecidableEq Coord] in
/-- The output of the joint game for the two oracles is the real experiment for the four tables
that they hold: `T` and `H` are the second parts of the answers on `.inr`, and the sponge and the
digest function are the first parts of the answers on `.inl`. -/
theorem jointGame_eval
    (A : Interleaved {a : Address (Key30.Wire r K) (s₀ + t) // a.rest.length < s₀}
      (Option Coord → CodeSlot K) (Address (Key30.Wire r K) (s₀ + t)) (Fin 4 → F)
      (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
      ((ℕ → Key30.Wire r K) × ByteArray))
    (fs : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Sponge.Y S C × (Option Coord → CodeSlot K))
    (hash : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
      Replay.Bytes 32 × (Fin 4 → F)) :
    (jointGame setup shape base A).eval fs hash =
      (A.eval (fun point => (fs (.inr point.val)).2) (fun m => (hash (.inr m)).2)
          (fun key => (fs (.inl key)).1) (fun x => (hash (.inl x)).1),
        pointOf s₀ (A.eval (fun point => (fs (.inr point.val)).2) (fun m => (hash (.inr m)).2)
          (fun key => (fs (.inl key)).1) (fun x => (hash (.inl x)).1)).1 fun a => (fs (.inr a)).2,
        Replay.verifyOpen
          ((pubOf30 r base (sessionOf one₀ fun m => (hash (.inr m)).2) s₀
            (pointOf s₀ (A.eval (fun point => (fs (.inr point.val)).2)
              (fun m => (hash (.inr m)).2) (fun key => (fs (.inl key)).1)
              (fun x => (hash (.inl x)).1)).1 fun a => (fs (.inr a)).2)).withOracles
            (fun key => (fs (.inl key)).1) (fun x => (hash (.inl x)).1))
          (A.eval (fun point => (fs (.inr point.val)).2) (fun m => (hash (.inr m)).2)
            (fun key => (fs (.inl key)).1) (fun x => (hash (.inl x)).1)).2) := by
  unfold jointGame
  rw [Digest.Run.eval_bind, Interleaved.eval_toRun, Digest.Run.eval_bind, eval_ofComp]
  generalize A.eval (fun point => (fs (.inr point.val)).2) (fun m => (hash (.inr m)).2)
    (fun key => (fs (.inl key)).1) (fun x => (hash (.inl x)).1) = out
  have walked : ((transcript (s₀ + t) fun _ => True).walk out.1 s₀
      ((transcript (s₀ + t) fun _ => True).root out.1)).run (fun a => (fs (.inr a)).2) =
      pointOf s₀ out.1 (fun a => (fs (.inr a)).2) := by
    have run := (transcript (s₀ + t) fun _ => True).run_walk out.1 (fun a => (fs (.inr a)).2) s₀ 0
    rw [Nat.zero_add] at run
    exact run
  rw [walked]
  change ((liftRun _).map _).eval fs hash = _
  rw [Digest.Run.eval_map, eval_liftRun, Replay.verifierRun_eval]
  rfl

/-- The law of the joint recording prover (Akita Lemma 10.47, the paragraph "Simulation", for the
interleaved adversary): for a uniform table of the final verifier, a uniform `aux` and a uniform
pair of digest oracles, the output of the joint game in the simulation
`Replay.Simulate.simulateDeps` with `jointResolve`, `jointDeps` and `jointPhi` has the law of the
real experiment with a uniform table `T` of the final verifier, a uniform session oracle `H`, a
uniform sponge `fs` and a uniform digest function `hash`, with no condition on the bad events. The
output is the output of `A`, the stage input of the batching root of its wires and the verdict of
`Replay.verifyOpen` for `pubOf30` with the session `sessionOf one H`. -/
theorem interleaved_law {zMax rice : ℕ} (layout : base.layout = layout30 r zMax rice)
    (scripted : Replay.script base.layout base.plan = .ok base.ops) (inside : 586 < t)
    (A : Interleaved {a : Address (Key30.Wire r K) (s₀ + t) // a.rest.length < s₀}
      (Option Coord → CodeSlot K) (Address (Key30.Wire r K) (s₀ + t)) (Fin 4 → F)
      (Replay.Sponge.Base L B C) (Replay.Sponge.Y S C) (Replay.Sponge.Str D) (Replay.Bytes 32)
      ((ℕ → Key30.Wire r K) × ByteArray))
    (G : ((ℕ → Key30.Wire r K) × ByteArray) ×
      Prefix (Key30.Wire r K) (Option Coord → CodeSlot K) (s₀ + t) × Replay.Outcome → ℝ) :
    𝔼 table : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
      𝔼 aux : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
        𝔼 hash : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
            Replay.Bytes 32 × (Fin 4 → F),
          G (Replay.Simulate.simulateDeps (jointResolve setup shape member base)
            (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks) table aux hash
            ((jointGame setup shape base A).closed (jointDeps setup shape (S := S))) (fun _ => none)
            []).1 =
      𝔼 T : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
        𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F,
          𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
            𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
              G (A.eval (fun point => T point.val) H fs hash,
                pointOf s₀ (A.eval (fun point => T point.val) H fs hash).1 T,
                Replay.verifyOpen ((pubOf30 r base (sessionOf one₀ H) s₀
                  (pointOf s₀ (A.eval (fun point => T point.val) H fs hash).1 T)).withOracles fs
                    hash)
                  (A.eval (fun point => T point.val) H fs hash).2) := by
  have law := Replay.Simulate.simulateDeps_law_hash (jointResolve setup shape member base)
    (jointDeps setup shape (S := S)) (jointPhi setup shape member blocks)
    (back := fun hash => jointBack setup shape member base fun m => (hash (.inr m)).2)
    (jointResolve_local setup shape member base layout scripted) (jointDeps_closed setup shape)
    (fun hash fs record honest point address resolved =>
      jointResolve_back setup shape member base layout scripted inside hash fs record honest point
        address resolved)
    (jointPhi_fibres setup shape member blocks)
    ((jointGame setup shape base A).closed (jointDeps setup shape (S := S))) (fun _ out => G out)
  rw [law]
  let Φ : (Replay.Sponge.Base L B C → Replay.Sponge.Y S C) →
      (Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K) →
        (Replay.Sponge.Str D → Replay.Bytes 32) →
          (Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F) → ℝ := fun fs T hash H =>
    G (A.eval (fun point => T point.val) H fs hash,
      pointOf s₀ (A.eval (fun point => T point.val) H fs hash).1 T,
      Replay.verifyOpen ((pubOf30 r base (sessionOf one₀ H) s₀
        (pointOf s₀ (A.eval (fun point => T point.val) H fs hash).1 T)).withOracles fs hash)
        (A.eval (fun point => T point.val) H fs hash).2)
  calc _ = 𝔼 fs : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
        𝔼 hash : Replay.Sponge.Str D ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Bytes 32 × (Fin 4 → F),
          Φ (fun key => (fs (.inl key)).1) (fun a => (fs (.inr a)).2)
            (fun x => (hash (.inl x)).1) (fun m => (hash (.inr m)).2) :=
        Finset.expect_congr rfl fun fs _ => Finset.expect_congr rfl fun hash _ => by
          rw [Digest.Run.eval_closed, jointGame_eval]
    _ = 𝔼 fs : Replay.Sponge.Base L B C ⊕ Address (Key30.Wire r K) (s₀ + t) →
          Replay.Sponge.Y S C × (Option Coord → CodeSlot K),
        𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
          𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F,
            Φ (fun key => (fs (.inl key)).1) (fun a => (fs (.inr a)).2) hash H :=
        Finset.expect_congr rfl fun fs _ =>
          expect_sum_prod (Φ (fun key => (fs (.inl key)).1) (fun a => (fs (.inr a)).2))
    _ = 𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
        𝔼 T : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
          𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
            𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F, Φ fs T hash H :=
        expect_sum_prod fun fs T => 𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
          𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F, Φ fs T hash H
    _ = 𝔼 T : Address (Key30.Wire r K) (s₀ + t) → Option Coord → CodeSlot K,
        𝔼 fs : Replay.Sponge.Base L B C → Replay.Sponge.Y S C,
          𝔼 hash : Replay.Sponge.Str D → Replay.Bytes 32,
            𝔼 H : Address (Key30.Wire r K) (s₀ + t) → Fin 4 → F, Φ fs T hash H :=
        Finset.expect_comm _ _ _
    _ = _ := Finset.expect_congr rfl fun T _ => by
        rw [Finset.expect_congr rfl fun fs _ => Finset.expect_comm _ _ _]
        exact Finset.expect_comm _ _ _

end Joint

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
