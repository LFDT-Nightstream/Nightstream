import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundPositions

/-! The keys of one chain of a schedule: the keys that one sponge query settles on a closed run
(Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47 and Appendix E.1, (F1);
`docs/akita-work/w22/design.md`, the section "Item 2"; `Replay/SoundDeps.lean`,
`Replay/SoundFree.lean`, `Replay/SoundPositions.lean`).

- `depsOf_mem`, `depsOf_nested`, `chain_nested`: two keys of the chain `deps S point ++ [point]`
  are equal, or one is the base of a squeeze inside the events of the other.
- `Script.stage_base`, `Script.stage_dep`, `Script.stage_nested`: the base of a squeeze inside the
  events of a stage `k` of a proof has the events of a stage `j < k` of the same proof.
- `Paged.recordAddress_trim`, `Paged.resolveAt_chain`: the addresses of two keys of one chain have
  the same key of each stage that the two have.
- `Script.stageDigests_subset`, `Script.positions_chain`: the keys of one chain have at most 2
  different strings in their digest positions. `fresh`: the hypothesis `fresh` for the public
  input of the assembly.
- `chain_card_le`, `chain_trim`: the two chain facts for each positions and each addresses of
  keys. `Paged.positionsOf_chain`, `Paged.resolveOf_chain`: the chain facts for the members
  `Paged.Members`, from the binding fact `key_stage`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open Sponge (split answerOf)
open Replayer

section Lists

/-- A list with one element or more, of lists of which each two are in the relation `⊆` in one
direction, has an element that contains each other. -/
theorem exists_widest {α β : Type} (f : α → List β) : ∀ (l : List α), l ≠ [] →
    (∀ x ∈ l, ∀ y ∈ l, f x ⊆ f y ∨ f y ⊆ f x) → ∃ m ∈ l, ∀ x ∈ l, f x ⊆ f m
  | [], nonempty, _ => absurd rfl nonempty
  | [x], _, _ => ⟨x, List.mem_singleton.mpr rfl, fun y member => by
      rw [List.mem_singleton.mp member]⟩
  | x :: y :: rest, _, total => by
      obtain ⟨m, member, top⟩ := exists_widest f (y :: rest) (List.cons_ne_nil _ _)
        fun u first v second =>
          total u (List.mem_cons_of_mem _ first) v (List.mem_cons_of_mem _ second)
      rcases total x List.mem_cons_self m (List.mem_cons_of_mem _ member) with le | ge
      · refine ⟨m, List.mem_cons_of_mem _ member, fun u listed => ?_⟩
        rcases List.mem_cons.mp listed with same | later
        · rw [same]
          exact le
        · exact top u later
      · refine ⟨x, List.mem_cons_self, fun u listed => ?_⟩
        rcases List.mem_cons.mp listed with same | later
        · rw [same]
        · exact List.Subset.trans (top u later) ge

/-- The key of the stage `level` that a key extends, when `trim` gives it. -/
theorem trim_eq {Wire : Type} {stages level : ℕ} {key anchor : Address Wire stages}
    (found : key.trim level = some anchor) : anchor = key.take level := by
  unfold Address.trim at found
  split at found
  · exact (Option.some.inj found).symm
  · exact absurd found (by simp)

end Lists

section Deps

variable {L B C : ℕ} (S : ℕ)

/-- Each base of `depsOf` is the base of a squeeze inside the events. -/
theorem depsOf_mem : ∀ {events : List Duplex.Event} {base : Sponge.Base L B C},
    base ∈ depsOf S events →
      ∃ (before : List Duplex.Event) (count : ℕ) (sub : Sponge.Sub S C),
        (Duplex.Event.squeeze count :: before) <:+ events ∧ split before count = some (base, sub)
  | [], _, member => absurd member List.not_mem_nil
  | .absorb _ :: rest, _, member => by
      obtain ⟨before, count, sub, inside, found⟩ := depsOf_mem (events := rest) member
      exact ⟨before, count, sub, inside.trans (List.suffix_cons _ _), found⟩
  | .squeeze c :: rest, base, member => by
      have parts : base ∈ depsOf S rest ++
          ((split rest c : Option (Sponge.Base L B C × Sponge.Sub S C)).map Prod.fst).toList :=
        member
      rcases List.mem_append.mp parts with early | last
      · obtain ⟨before, count, sub, inside, found⟩ := depsOf_mem (events := rest) early
        exact ⟨before, count, sub, inside.trans (List.suffix_cons _ _), found⟩
      · cases found : (split rest c : Option (Sponge.Base L B C × Sponge.Sub S C)) with
        | none =>
            rw [found] at last
            simp at last
        | some pair =>
            obtain ⟨other, sub⟩ := pair
            rw [found] at last
            have equal : base = other := by simpa using last
            rw [equal]
            exact ⟨rest, c, sub, List.suffix_refl _, found⟩

variable {S}

/-- Two squeezes with a base, the first inside the events up to and with the second: the two
bases are equal, or the first is the base of a squeeze inside the events of the second base. -/
theorem depsOf_step {before before' : List Duplex.Event} {count count' : ℕ}
    {a b : Sponge.Base L B C} {sub sub' : Sponge.Sub S C}
    (found : split before count = some (a, sub)) (found' : split before' count' = some (b, sub'))
    (inner : (Duplex.Event.squeeze count :: before) <:+
      (Duplex.Event.squeeze count' :: before')) :
    a = b ∨ a ∈ depsOf S b.events := by
  obtain ⟨parts, -⟩ := Sponge.split_eq_some.mp found
  obtain ⟨parts', -⟩ := Sponge.split_eq_some.mp found'
  have same_of : ∀ later : List ℕ,
      before = later.map Duplex.Event.squeeze ++ b.events → a = b := fun later shape =>
    Sponge.Base.events_injective (Sponge.squeezes_append_inj a.events_ne b.events_ne
      (show sub.counts.map Duplex.Event.squeeze ++ a.events =
        later.map Duplex.Event.squeeze ++ b.events from parts.symm.trans shape)).2
  rcases List.suffix_cons_iff.mp inner with equal | deeper
  · exact Or.inl (same_of sub'.counts ((List.cons.inj equal).2.trans parts'))
  · rw [parts'] at deeper
    rcases squeeze_squeezes sub'.counts deeper with ⟨later, shape⟩ | within
    · exact Or.inl (same_of later shape)
    · exact Or.inr (mem_depsOf S within found)

variable (S)

/-- Two bases of `depsOf events` are equal, or one is a base of `depsOf` of the events of the
other. -/
theorem depsOf_nested {events : List Duplex.Event} {a b : Sponge.Base L B C}
    (first : a ∈ depsOf S events) (second : b ∈ depsOf S events) :
    a = b ∨ a ∈ depsOf S b.events ∨ b ∈ depsOf S a.events := by
  obtain ⟨before, count, sub, inside, found⟩ := depsOf_mem S first
  obtain ⟨before', count', sub', inside', found'⟩ := depsOf_mem S second
  rcases List.suffix_or_suffix_of_suffix inside inside' with le | ge
  · rcases depsOf_step found found' le with same | deeper
    · exact Or.inl same
    · exact Or.inr (Or.inl deeper)
  · rcases depsOf_step found' found ge with same | deeper
    · exact Or.inl same.symm
    · exact Or.inr (Or.inr deeper)

/-- Two keys of one chain are equal, or one is a key that the other names. -/
theorem chain_nested {point a b : Sponge.Base L B C} (first : a ∈ deps S point ++ [point])
    (second : b ∈ deps S point ++ [point]) : a = b ∨ a ∈ deps S b ∨ b ∈ deps S a := by
  rcases List.mem_append.mp first with early | last
  · rcases List.mem_append.mp second with early' | last'
    · exact depsOf_nested S early early'
    · rw [List.mem_singleton.mp last']
      exact Or.inr (Or.inl early)
  · rw [List.mem_singleton.mp last]
    rcases List.mem_append.mp second with early' | last'
    · exact Or.inr (Or.inr early')
    · exact Or.inl (List.mem_singleton.mp last').symm

end Deps

section Fresh

/-- The public input of `resolveAt` in the assembly has a sponge with no event. -/
theorem fresh (pubV : Public) : (pubV.withSponge Duplex.empty).sponge.events = [] :=
  rfl

end Fresh

namespace Script

variable (M : Script)

section Stages

variable {L B C S : ℕ} {pub : Public} {proof proof' : ByteArray}
  {messages messages' : Array Message} {a : List Duplex.Event → ℕ → ByteArray}

/-- On a script of the schedule with the work bits of the model and an ideal sponge with no event
before the channel: the base of a squeeze inside the events of the stage `k` of a proof has the
events of a stage `j < k` of the same proof. -/
theorem stage_base (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {events : List Duplex.Event} {k : ℕ} (stage : M.Stage pub events k proof messages)
    {before : List Duplex.Event} {count : ℕ}
    (inner : (Duplex.Event.squeeze count :: before) <:+ events) {base : Sponge.Base L B C}
    {sub : Sponge.Sub S C} (found : split before count = some (base, sub)) :
    ∃ j, j < k ∧ M.Stage pub base.events j proof messages := by
  obtain ⟨inside, decoded, ran, same⟩ := stage
  subst same
  obtain ⟨j, lt, counts, shape⟩ := M.squeeze_stage erased bits ideal fresh k inside ran inner
  obtain ⟨parts, -⟩ := Sponge.split_eq_some.mp found
  obtain ⟨site, level, at_⟩ := bits j (by omega)
  obtain ⟨m, -, head, -, -⟩ := M.work_squeeze at_ (M.bits_ne_zero (by omega : j < M.n))
    (stateBefore_le pub proof messages pub.ops (M.stageIndex_succ_le pub lt inside) ran).1 ideal
  have first : ∀ c rest, M.eventsAt pub proof messages j ≠ Duplex.Event.squeeze c :: rest := by
    intro c rest equal
    rw [head] at equal
    exact Duplex.Event.noConfusion (List.cons.inj equal).1
  have equal := (Sponge.squeezes_append_inj base.events_ne first
    (show sub.counts.map Duplex.Event.squeeze ++ base.events =
      counts.map Duplex.Event.squeeze ++ M.eventsAt pub proof messages j from
      parts.symm.trans shape)).2
  exact ⟨j, lt, by omega, decoded,
    (stateBefore_le pub proof messages pub.ops
      (M.stageIndex_mono pub (Nat.le_of_lt lt) inside) ran).1, equal.symm⟩

/-- A key that the key of the stage `k` of a proof names has the events of a stage `j < k` of the
same proof. -/
theorem stage_dep (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {big small : Sponge.Base L B C} {k : ℕ} (stage : M.Stage pub big.events k proof messages)
    (named : small ∈ deps S big) :
    ∃ j, j < k ∧ M.Stage pub small.events j proof messages := by
  obtain ⟨before, count, sub, inner, found⟩ := depsOf_mem S named
  exact M.stage_base erased bits ideal fresh stage inner found

/-- A key with a stage `j` of a proof, that the key of the stage `k` of a second proof names:
`j < k`, and the key has the events of the stage `j` of the second proof. -/
theorem stage_nested (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {big small : Sponge.Base L B C} {k j : ℕ} (stage : M.Stage pub big.events k proof messages)
    (named : small ∈ deps S big) (own : M.Stage pub small.events j proof' messages') :
    j < k ∧ small.events = M.eventsAt pub proof messages j ∧
      M.Stage pub small.events j proof messages := by
  obtain ⟨i, lt, moved⟩ := M.stage_dep erased bits ideal fresh stage named
  obtain rfl : j = i := M.stage_unique bits own moved
  exact ⟨lt, moved.2.2.2.symm, moved⟩

end Stages

section Positions

variable {L B C S D : ℕ} {pub : Public}

/-- On a script of the schedule, the strings in the digest positions of the key of a stage `j` of
a proof are strings of the key of each later stage `k` of this proof. -/
theorem stageDigests_subset (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    {j k : ℕ} (le : j ≤ k) (proof : ByteArray) (messages : Array Message) :
    M.stageDigests pub proof messages j ⊆ M.stageDigests pub proof messages k := by
  intro string member
  unfold Script.stageDigests at member⊢
  rcases List.mem_append.mp member with t | e
  · by_cases late : M.tFirst ≤ j
    · rw [ite_eq_left late, (M.digest_late proof messages erased le).1 late] at t
      refine List.mem_append_left _ ?_
      rw [ite_eq_left (late.trans le)]
      exact t
    · rw [ite_eq_right late] at t
      exact absurd t List.not_mem_nil
  · by_cases late : (M.n - 1) ≤ j
    · rw [ite_eq_left late, (M.digest_late proof messages erased le).2 late] at e
      refine List.mem_append_right _ ?_
      rw [ite_eq_left (late.trans le)]
      exact e
    · rw [ite_eq_right late] at e
      exact absurd e List.not_mem_nil

/-- The digest positions of a key that a second key names have only strings of the second key,
or the second key has no string. -/
theorem positions_dep (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (fresh : pub.sponge.events = [])
    (fs : Sponge.Base L B C → Sponge.Y S C) {small big : Sponge.Base L B C}
    (named : small ∈ deps S big) :
    M.positions (D := D) pub fs (.inl small) ⊆ M.positions (D := D) pub fs (.inl big) ∨
      M.positions (D := D) pub fs (.inl big) = [] := by
  have bits' : M.Bits (pub.reideal (some (answerOf fs))) := bits
  by_cases found : ∃ stage : ℕ × ByteArray × Array Message,
      M.Stage (pub.reideal (some (answerOf fs))) big.events stage.1 stage.2.1 stage.2.2
  · obtain ⟨⟨k, proof, messages⟩, staged⟩ := found
    have stage : M.Stage (pub.reideal (some (answerOf fs))) big.events k proof messages := staged
    obtain ⟨j, lt, stage'⟩ := M.stage_dep (pub := pub.reideal (some (answerOf fs))) erased bits'
      rfl fresh stage named
    left
    rw [M.positions_stage bits stage', M.positions_stage bits stage]
    exact M.stageDigests_subset (pub := pub.reideal (some (answerOf fs))) erased
      (Nat.le_of_lt lt) proof messages
  · right
    show M.keyDigests pub fs big = []
    unfold Script.keyDigests
    rw [dite_eq_right found]

end Positions

end Script

section Chain

variable {L B C S : ℕ}

/-- For digest positions `pos` of keys with at most 2 strings each, where the positions of a key
that a second key names are in the positions of the second key or the second key has none: the
keys of one chain have at most 2 different strings in their digest positions. -/
theorem chain_card_le [DecidableEq (Bytes 32)] (pos : Sponge.Base L B C → List (Bytes 32))
    (dep : ∀ {small big : Sponge.Base L B C}, small ∈ deps S big →
      pos small ⊆ pos big ∨ pos big = [])
    (short : ∀ key, (pos key).length ≤ 2) (point : Sponge.Base L B C) :
    ((deps S point ++ [point]).flatMap pos).toFinset.card ≤ 2 := by
  have total : ∀ a ∈ deps S point ++ [point], ∀ b ∈ deps S point ++ [point],
      pos a ⊆ pos b ∨ pos b ⊆ pos a := by
    intro a first b second
    rcases chain_nested S first second with same | named | named
    · rw [same]
      exact Or.inl (List.Subset.refl _)
    · rcases dep named with sub | empty
      · exact Or.inl sub
      · exact Or.inr (by rw [empty]; exact List.nil_subset _)
    · rcases dep named with sub | empty
      · exact Or.inr sub
      · exact Or.inl (by rw [empty]; exact List.nil_subset _)
  obtain ⟨top, -, widest⟩ := exists_widest pos (deps S point ++ [point]) (by simp) total
  have inside : ((deps S point ++ [point]).flatMap pos).toFinset ⊆ (pos top).toFinset := by
    intro string member
    obtain ⟨key, listed, hit⟩ := List.mem_flatMap.mp (List.mem_toFinset.mp member)
    exact List.mem_toFinset.mpr (widest key listed hit)
  exact (Finset.card_le_card inside).trans ((List.toFinset_card_le _).trans (short top))

/-- For addresses `res` of keys where the addresses of a key and of a key that it names have the
same key of each stage that the two have: the addresses of two keys of one chain have the same
key of each stage that the two have. -/
theorem chain_trim {Wire : Type} {total : ℕ} (res : Sponge.Base L B C → Option (Address Wire total))
    (dep : ∀ {small big : Sponge.Base L B C}, small ∈ deps S big →
      ∀ {x y : Address Wire total}, res small = some x → res big = some y →
      ∀ {level : ℕ} {u v : Address Wire total}, x.trim level = some u → y.trim level = some v →
        u = v)
    (point : Sponge.Base L B C) {a b : Sponge.Base L B C}
    (first : a ∈ deps S point ++ [point]) (second : b ∈ deps S point ++ [point])
    {x y : Address Wire total} (resolved : res a = some x) (resolved' : res b = some y)
    {level : ℕ} {u v : Address Wire total} (trimmed : x.trim level = some u)
    (trimmed' : y.trim level = some v) : u = v := by
  rcases chain_nested S first second with same | named | named
  · rw [same] at resolved
    rw [Option.some.inj (resolved.symm.trans resolved')] at trimmed
    exact Option.some.inj (trimmed.symm.trans trimmed')
  · exact dep named resolved resolved' trimmed trimmed'
  · exact (dep named resolved' resolved trimmed' trimmed).symm

end Chain

namespace Script

variable (M : Script)

section Positions

variable {L B C S D : ℕ} {pub : Public}

/-- The keys of one chain have at most 2 different strings in their digest positions, for each
table of the sponge (Akita Lemma 10.47, `V_o = 2` in (213), for the keys that one sponge query
settles). -/
theorem positions_chain [DecidableEq (Bytes 32)]
    (erased : pub.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits pub)
    (fresh : pub.sponge.events = []) (fs : Sponge.Base L B C → Sponge.Y S C)
    (point : Sponge.Base L B C) :
    ((deps S point ++ [point]).flatMap fun key =>
      M.positions (D := D) pub fs (.inl key)).toFinset.card ≤ 2 :=
  chain_card_le (fun key => M.positions (D := D) pub fs (.inl key))
    (fun named => M.positions_dep (D := D) erased bits fresh fs named)
    (M.length_positions pub fs) point

end Positions

end Script

namespace Paged

variable (M : Paged)

section Members

variable {L B C S D : ℕ} {base : Public} (fam : M.Members base)

/-- `positions_dep` for the digest positions `positionsOf` of the members. -/
theorem positionsOf_dep (erased : base.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits base) (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    (fs : Sponge.Base L B C → Sponge.Y S C) {small big : Sponge.Base L B C}
    (named : small ∈ deps S big) :
    M.positionsOf (D := D) fam.key fs (.inl small) ⊆
        M.positionsOf (D := D) fam.key fs (.inl big) ∨
      M.positionsOf (D := D) fam.key fs (.inl big) = [] := by
  have member := fam.key_member big.events
  have erasedP := M.erased_member fam erased member
  have bitsP := M.bits_member fam bits member
  have freshP := fresh member
  rw [M.positionsOf_inl fam.key fs small, M.positionsOf_inl fam.key fs big]
  by_cases found : ∃ stage : ℕ × ByteArray × Array Message,
      M.Stage ((fam.key big.events).reideal (some (answerOf fs))) big.events stage.1 stage.2.1
        stage.2.2
  · obtain ⟨⟨k, proof, messages⟩, stage⟩ := found
    obtain ⟨j, -, stage'⟩ := M.stage_dep (pub := (fam.key big.events).reideal (some (answerOf fs)))
      erasedP bitsP rfl freshP stage named
    rw [fam.key_stage member stage']
    exact M.positions_dep erasedP bitsP freshP fs named
  · right
    show M.keyDigests (fam.key big.events) fs big = []
    unfold Script.keyDigests
    rw [dite_eq_right found]

/-- The keys of one chain have at most 2 different strings in their digest positions
`positionsOf` of the members, for each table of the sponge. -/
theorem positionsOf_chain [DecidableEq (Bytes 32)]
    (erased : base.ops.toList.map Op.erase = skeleton M.base) (bits : M.Bits base)
    (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    (fs : Sponge.Base L B C → Sponge.Y S C) (point : Sponge.Base L B C) :
    ((deps S point ++ [point]).flatMap fun key =>
      M.positionsOf (D := D) fam.key fs (.inl key)).toFinset.card ≤ 2 :=
  chain_card_le (fun key => M.positionsOf (D := D) fam.key fs (.inl key))
    (fun named => M.positionsOf_dep fam erased bits fresh fs named)
    (fun key => (congrArg List.length (M.positionsOf_inl fam.key fs key)).trans_le
      (M.length_positions _ fs key)) point

end Members

end Paged

namespace Paged

variable (M : Paged)

section Addresses

variable {L B C S D : ℕ} {pub : Public}

/-- `resolve` gives a key only for the events of a stage of a proof. -/
theorem stage_of_resolved {total : ℕ} {record : List (ByteArray × ByteArray)}
    {events : List Duplex.Event} {address : Address M.Wire total}
    (resolved : M.resolve total pub record events = some address) :
    ∃ (k : ℕ) (proof : ByteArray) (messages : Array Message),
      M.Stage pub events k proof messages := by
  by_contra missing
  have none_ : ¬∃ stage : ℕ × ByteArray × Array Message,
      M.Stage pub events stage.1 stage.2.1 stage.2.2 :=
    fun ⟨⟨k, proof, messages⟩, stage⟩ => missing ⟨k, proof, messages, stage⟩
  unfold Paged.resolve at resolved
  rw [dite_eq_right none_] at resolved
  cases resolved

/-- On a script of the schedule, the keys of two stages `j ≤ k` of one proof with the last blocks
of one record have the same key of each stage `level` that the two have: the page `level` reads
the last block of `t` only for `tFirst ≤ level`, and the digest of this block is the same before
the work of each stage from tFirst; the same for the last block of `e` and (n - 1). -/
theorem recordAddress_trim (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    {j k : ℕ} (le : j ≤ k) (record : List (ByteArray × ByteArray)) (total : ℕ)
    (proof : ByteArray) (messages : Array Message) {level : ℕ}
    {u v : Address M.Wire total}
    (trimmed : (M.recordAddress pub record total j proof messages).trim level = some u)
    (trimmed' : (M.recordAddress pub record total k proof messages).trim level = some v) :
    u = v := by
  have length : (M.recordAddress pub record total j proof messages).rest.length =
      min j total := by
    unfold Paged.recordAddress
    show ((List.range (min j total)).map _).length = _
    rw [List.length_map, List.length_range]
  have short : level ≤ j := by
    have below := (Address.trim_rank trimmed).2
    omega
  rw [trim_eq trimmed, trim_eq trimmed']
  unfold Paged.recordAddress
  rw [M.addressAt_take short total, M.addressAt_take (short.trans le) total]
  refine M.addressAt_congr (fun late => ?_) (fun late => ?_) total
  · rw [(M.digest_late proof messages erased le).1 (late.trans short)]
  · rw [(M.digest_late proof messages erased le).2 (late.trans short)]

/-- The addresses of a key and of a key that it names have the same key of each stage that the
two have. -/
theorem resolveAt_dep (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (fresh : pub.sponge.events = []) (total : ℕ)
    (fs : Sponge.Base L B C → Sponge.Y S C) (record : List (Sponge.Str D × Bytes 32))
    {small big : Sponge.Base L B C} (named : small ∈ deps S big)
    {x y : Address M.Wire total}
    (resolved : M.resolveAt total pub fs record small = some x)
    (resolved' : M.resolveAt total pub fs record big = some y) {level : ℕ}
    {u v : Address M.Wire total} (trimmed : x.trim level = some u)
    (trimmed' : y.trim level = some v) : u = v := by
  have bits' : M.Bits (pub.reideal (some (answerOf fs))) := bits
  have atSmall : M.resolve total (pub.reideal (some (answerOf fs))) (recordOf record)
      small.events = some x := resolved
  have atBig : M.resolve total (pub.reideal (some (answerOf fs))) (recordOf record)
      big.events = some y := resolved'
  obtain ⟨k, proof, messages, stage⟩ := M.stage_of_resolved atBig
  obtain ⟨j, lt, stage'⟩ := M.stage_dep (pub := pub.reideal (some (answerOf fs))) erased bits'
    rfl fresh stage named
  rw [M.resolve_stage bits' stage' (recordOf record) total] at atSmall
  rw [M.resolve_stage bits' stage (recordOf record) total] at atBig
  rw [← Option.some.inj atSmall] at trimmed
  rw [← Option.some.inj atBig] at trimmed'
  exact M.recordAddress_trim (pub := pub.reideal (some (answerOf fs))) erased (Nat.le_of_lt lt)
    (recordOf record) total proof messages trimmed trimmed'

/-- The addresses of the keys of one chain are coherent: for one table and one record, the
addresses of two keys of the chain `deps S point ++ [point]` have the same key of each stage
`level` that the two have (Akita Appendix E.1, (F1): one sponge query settles a chain of nested
stage inputs of one proof). -/
theorem resolveAt_chain (erased : pub.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits pub) (fresh : pub.sponge.events = []) (total : ℕ)
    (fs : Sponge.Base L B C → Sponge.Y S C) (record : List (Sponge.Str D × Bytes 32))
    (point : Sponge.Base L B C) {a b : Sponge.Base L B C}
    (first : a ∈ deps S point ++ [point]) (second : b ∈ deps S point ++ [point])
    {x y : Address M.Wire total} (resolved : M.resolveAt total pub fs record a = some x)
    (resolved' : M.resolveAt total pub fs record b = some y) {level : ℕ}
    {u v : Address M.Wire total} (trimmed : x.trim level = some u)
    (trimmed' : y.trim level = some v) : u = v :=
  chain_trim (M.resolveAt total pub fs record)
    (fun named => M.resolveAt_dep erased bits fresh total fs record named) point first second
    resolved resolved' trimmed trimmed'

variable {base : Public} (fam : M.Members base)

/-- `resolveAt_dep` for the members: the addresses of a key and of a key that it names have the
same key of each stage that the two have. -/
theorem resolveOf_dep (erased : base.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits base) (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    (total : ℕ) (fs : Sponge.Base L B C → Sponge.Y S C) (record : List (Sponge.Str D × Bytes 32))
    {small big : Sponge.Base L B C} (named : small ∈ deps S big)
    {x y : Address M.Wire total}
    (resolved : M.resolveOf fam total fs record small = some x)
    (resolved' : M.resolveOf fam total fs record big = some y) {level : ℕ}
    {u v : Address M.Wire total} (trimmed : x.trim level = some u)
    (trimmed' : y.trim level = some v) : u = v := by
  have member := fam.key_member big.events
  have erasedP := M.erased_member fam erased member
  have bitsP := M.bits_member fam bits member
  have freshP := fresh member
  have atBig : M.resolve total ((fam.key big.events).reideal (some (answerOf fs)))
      (recordOf record) big.events = some y := resolved'
  obtain ⟨k, proof, messages, stage⟩ := M.stage_of_resolved atBig
  obtain ⟨j, -, stage'⟩ := M.stage_dep (pub := (fam.key big.events).reideal (some (answerOf fs)))
    erasedP bitsP rfl freshP stage named
  have keyed := fam.key_stage member stage'
  have atSmall : M.resolveAt total (fam.key big.events) fs record small = some x := by
    rw [← keyed]
    exact resolved
  exact M.resolveAt_dep erasedP bitsP freshP total fs record named atSmall resolved' trimmed
    trimmed'

/-- `resolveAt_chain` for the members: for one table and one record, the addresses of two keys of
the chain `deps S point ++ [point]` have the same key of each stage `level` that the two have. -/
theorem resolveOf_chain (erased : base.ops.toList.map Op.erase = skeleton M.base)
    (bits : M.Bits base) (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    (total : ℕ) (fs : Sponge.Base L B C → Sponge.Y S C) (record : List (Sponge.Str D × Bytes 32))
    (point : Sponge.Base L B C) {a b : Sponge.Base L B C}
    (first : a ∈ deps S point ++ [point]) (second : b ∈ deps S point ++ [point])
    {x y : Address M.Wire total} (resolved : M.resolveOf fam total fs record a = some x)
    (resolved' : M.resolveOf fam total fs record b = some y) {level : ℕ}
    {u v : Address M.Wire total} (trimmed : x.trim level = some u)
    (trimmed' : y.trim level = some v) : u = v :=
  chain_trim (M.resolveOf fam total fs record)
    (fun named => M.resolveOf_dep fam erased bits fresh total fs record named) point first second
    resolved resolved' trimmed trimmed'

end Addresses

end Paged

end NightstreamFPrime.Spec.Compression.Akita.Replay
