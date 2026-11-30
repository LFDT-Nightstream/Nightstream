import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound30

/-! The output of the extractor of the byte verifier `verifyOpen` for a row of `key30.aks`, the
shipped key, for the statement of the public input (Akita revision `d50f700`; ePrint 2026/1983,
revision of 2026-11-23, Definition 10.15, Proposition 10.44 (i) and Lemma 9.1;
`SECURITY_MODEL.md`, `[MSIS]`; `Replay/Sound30.lean` has the bound for the event that the
extractor returns no output, and `Key30Opening.lean` has `Key30.Tower.extract_sound`).

- `rootCommit30 r pub`, `rootValue30 pub`, `rootPlace30 r pub`: the three commitments, the three
  values and the three points of the groups `pub.groups` of the public input, as the root of
  the tower reads them. `rootPlace30_of_length`: a point with the length of the row is the point
  of the public group.
- `stagePage30_statement`: each page `stagePage30` has this statement, for each proof bytes,
  each messages, each last blocks and each stage.
- `opensAt_const`: `Extract.OpensAt` reads its three functions only on the message before the
  stage `start`.
- `verifyOpen_output30`, and `verifyProof_output30` for the verifier that reads its setup from
  the seed only: each output of the extractor of `Key30.Tower.body` on the recording
  prover `Model.closedProver` of `model30` is a certified decommitment of the three commitments
  `rootCommit30 r pubV` to tables that have the values `rootValue30 pubV` at the points
  `rootPlace30 r pubV`, or a solution of Module-SIS.
- `verifyOpen_output30Of`: the same for an adversary that gives its statement with its bytes and
  the recording prover `Model.closedProverOf` of members of `model30`: the decommitments are for
  the three commitments of the public input of the output of the adversary in the run, with no
  premise on the members. `verifyOpen_output30` is the form of `Paged.Members.const`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address OpensAt)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Replayer

attribute [local instance low] Classical.propDecidable

section Statement

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] (r : Key30.Row) (pub : Public)

/-- The commitment of the group `g` of the public input: the payload of the last rows of the
commitment bytes of `pub.groups[g]` (`rootClaimIn30`). -/
noncomputable def rootCommit30 (g : Fin 3) : ((Key30.root r).shape g).Payload :=
  let run := fun g => groupRun (fun k => (Key30.root r).shape (groupOrder 3 k))
    (Key30.root r).openRank (Key30.root r).chain (fun k => .root (groupOrder 3 k).val)
    ((groupOrder 3).symm g)
  payloadOf ((Key30.root r).shape g).chain _ _
    (commitmentRows ((pub.groups[g.val]?.map (·.commitment)).getD .empty)
      ((run g).degree * (run g).count))

/-- The claimed value of the group `g` of the public input (`noteOf30`). -/
noncomputable def rootValue30 (g : Fin 3) : E :=
  (((pub.groups.flatMap (·.value)).getD g Ext.zero).into : E)

/-- The point of the group `g` of the public input with the length `30`, `r.vars` or `26` of the
group, with zeros after a shorter point (`noteOf30`, `Key30.Note.place`). -/
noncomputable def rootPlace30 (g : Fin 3) : List E :=
  List.ofFn fun i : Fin (![30, r.vars, 26] g) => (((rootPoint pub g).getD i Ext.zero).into : E)

variable {r pub}

/-- A point of the public input with the length of its group is the point of `rootPlace30`. -/
theorem rootPlace30_of_length {g : Fin 3}
    (length : (rootPoint pub g).length = ![30, r.vars, 26] g) :
    rootPlace30 (E := E) r pub g = (rootPoint pub g).map (Ext.into (E := E)) := by
  refine List.ext_getElem
    (by rw [rootPlace30, List.length_ofFn, List.length_map, length]) fun i left right => ?_
  rw [List.length_map] at right
  simp only [rootPlace30, List.getElem_ofFn, List.getElem_map, List.getD_eq_getElem?_getD,
    List.getElem?_eq_getElem right, Option.getD_some]

variable (r pub) (proof : ByteArray) (messages : Array Message)
  (tLast : ℕ → Rq Key30.terminal.innerDegree) (eLast : Rq Key30.terminal.innerDegree)

/-- The statement of the root in each page `stagePage30` is the statement of the public input:
it does not read the proof bytes, the messages, the sponge, the last blocks or the stage. -/
theorem stagePage30_statement (k : ℕ) :
    (stagePage30 (E := E) r pub proof messages tLast eLast k).data.commit = rootCommit30 r pub ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.value = rootValue30 pub ∧
      (stagePage30 (E := E) r pub proof messages tLast eLast k).data.place = rootPlace30 r pub :=
  ⟨rfl, rfl, rfl⟩

end Statement

section Const

variable {E : Type} [Field E] [Algebra Zq E] {count : ℕ} {B : Batch (Fin count)}
  {Wire Coord Slot : Type} {total : ℕ}

/-- `Extract.OpensAt` reads the commitments, the values and the points only on the message before
the stage `start`. -/
theorem opensAt_const {start : ℕ} {commit : Wire → (g : Fin count) → (B.shape g).Payload}
    {value : Wire → Fin count → E} {place : Wire → Fin count → List E}
    {key : (g : Fin count) → Akita.Key (B.shape g)} {mass : Fin count → ℕ}
    {point : Prefix Wire (Option Coord → Slot) total} {opening : Option B.Weak}
    {fixed : (g : Fin count) → (B.shape g).Payload} {worth : Fin count → E}
    {spot : Fin count → List E} (commits : commit (point.wire start) = fixed)
    (values : value (point.wire start) = worth) (places : place (point.wire start) = spot)
    (opens : OpensAt start commit value place key mass point opening) :
    OpensAt start (fun _ => fixed) (fun _ => worth) (fun _ => spot) key mass point opening := by
  unfold OpensAt at opens ⊢
  rw [Prefix.wire_take (Nat.le_refl start), commits, values, places] at opens
  exact opens

end Const

section Output

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- An output of the extractor of the byte verifier for a row of `key30.aks` and an adversary
that gives its statement with its bytes is correct for the statement that the adversary gives
(Akita Definition 10.15, Proposition 10.44 (i) and Lemma 9.1). For each members `fam` of `model30`,
each table, each `aux`, each digest function, each tape and each budget: when the extractor of
`Key30.Tower.body` of `pubV` returns `out` from the recording prover `Model.closedProverOf` of the
members, the verifier of the tower accepts the transcript of this prover, and `out` is a first
certificate with a certified decommitment of each commitment `rootCommit30 r (pubOf o) g`, with
`κ̄_1 = 2ω` and `β̄_∞ = Δ^cert_f`, to a table that has the value `rootValue30 (pubOf o) g` at the
point `rootPlace30 r (pubOf o) g`, where `o` is the output of the adversary with the table
`seenOf` of the run, or `out` is a solution of Module-SIS for a matrix of a group, of a level, or
for `A_term`. The matrices of the root are `rootKey30 r pubV`. -/
theorem verifyOpen_output30Of (apart : blocks.Apart) (inside : 586 < total)
    (fam : (model30 (E := E) (Coord := Coord) member).Members (pubV.withSponge Duplex.empty))
    {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
    (adversaryOf : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) (budget : ℕ)
    (table : Addr → Reply) (tape : Tape Addr (Option Coord) (CodeSlot E) budget total)
    {out : outputOf (blocks.body (E := E) member pubV total)}
    (result : Checkpoint.extract (blocks.body (E := E) member pubV total)
      ((model30 (E := E) member).closedProverOf blocks fam
        (fun o => (pubOf o).withSponge Duplex.empty) proofOf aux hash
        (openGameOf pubOf proofOf adversaryOf))
      budget table tape = some out) :
    blocks.accepts (E := E) member pubV total
        ((Structure.protocol (blocks.body (E := E) member pubV total)).final
          ((model30 (E := E) member).closedProverOf blocks fam
            (fun o => (pubOf o).withSponge Duplex.empty) proofOf aux hash
            (openGameOf pubOf proofOf adversaryOf)) table) ∧
      Sum.elim
        (fun certificate =>
          OpensAt 0
            (fun _ => rootCommit30 r (pubOf (adversaryOf.eval
              ((model30 (E := E) member).seenOf blocks fam pubOf proofOf adversaryOf table aux
                hash) hash)))
            (fun _ => rootValue30 (E := E) (pubOf (adversaryOf.eval
              ((model30 (E := E) member).seenOf blocks fam pubOf proofOf adversaryOf table aux
                hash) hash)))
            (fun _ => rootPlace30 (E := E) r (pubOf (adversaryOf.eval
              ((model30 (E := E) member).seenOf blocks fam pubOf proofOf adversaryOf table aux
                hash) hash)))
            (rootKey30 r pubV) Key30.mass
            ((Structure.protocol (blocks.body (E := E) member pubV total)).input
              ((model30 (E := E) member).closedProverOf blocks fam
                (fun o => (pubOf o).withSponge Duplex.empty) proofOf aux hash
                (openGameOf pubOf proofOf adversaryOf))
              table 0)
            (Structure.witness (blocks.body (E := E) member pubV total) certificate))
        (Structure.breaks (blocks.body (E := E) member pubV total)) out := by
  have inhabited : Nonempty Coord := blocks.inhabited
  have sound := Key30.Tower.extract_sound
    (tower30_drawn member pubV apart.root apart.level₁ apart.level₂ apart.level₃
      apart.level₄ apart.level₅ apart.level₆ apart.terminal inside) apart.slots
    ((model30 (E := E) member).closedProverOf blocks fam
      (fun o => (pubOf o).withSponge Duplex.empty) proofOf aux hash
      (openGameOf pubOf proofOf adversaryOf)) budget table tape out result
  refine ⟨sound.1, ?_⟩
  rcases out with certificate | broken
  · have run := (model30 (E := E) member).seenOf_run (total := total) blocks fam pubOf proofOf
      adversaryOf table aux hash
    have first := congrArg (fun proof : ℕ → Key30.Wire r E => (proof 0).data) run
    refine opensAt_const ?_ ?_ ?_ sound.2
    · exact (congrArg Key30.Note.commit first).trans
        (stagePage30_statement (E := E) r _ _ _ _ _ 0).1
    · exact (congrArg Key30.Note.value first).trans
        (stagePage30_statement (E := E) r _ _ _ _ _ 0).2.1
    · exact (congrArg Key30.Note.place first).trans
        (stagePage30_statement (E := E) r _ _ _ _ _ 0).2.2
  · exact sound.2

/-- An output of the extractor of the byte verifier for a row of `key30.aks` is correct for the
statement of the public input (Akita Definition 10.15, Proposition 10.44 (i) and Lemma 9.1). For
each table, each `aux`, each digest function, each tape and each budget: when the extractor of
`Key30.Tower.body` returns `out` from the recording prover `Model.closedProver` of `model30`, the
verifier of the tower accepts the transcript of this prover, and `out` is a first certificate
with a certified decommitment of each commitment `rootCommit30 r pubV g`, with `κ̄_1 = 2ω` and
`β̄_∞ = Δ^cert_f`, to a table that has the value `rootValue30 pubV g` at the point
`rootPlace30 r pubV g`, or `out` is a solution of Module-SIS for a matrix of a group, of a
level, or for `A_term`. The matrices of the root are `rootKey30 r pubV`. The theorem has
no hypothesis on the adversary, on the layout or on the setup. -/
theorem verifyOpen_output30 (apart : blocks.Apart) (inside : 586 < total)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) (budget : ℕ)
    (table : Addr → Reply) (tape : Tape Addr (Option Coord) (CodeSlot E) budget total)
    {out : outputOf (blocks.body (E := E) member pubV total)}
    (result : Checkpoint.extract (blocks.body (E := E) member pubV total)
      ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty) aux
        hash (openGame pubV adversary))
      budget table tape = some out) :
    blocks.accepts (E := E) member pubV total
        ((Structure.protocol (blocks.body (E := E) member pubV total)).final
          ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty)
            aux hash (openGame pubV adversary)) table) ∧
      Sum.elim
        (fun certificate =>
          OpensAt 0 (fun _ => rootCommit30 r pubV) (fun _ => rootValue30 (E := E) pubV)
            (fun _ => rootPlace30 (E := E) r pubV) (rootKey30 r pubV) Key30.mass
            ((Structure.protocol (blocks.body (E := E) member pubV total)).input
              ((model30 (E := E) member).closedProver blocks
                (pubV.withSponge Duplex.empty) aux hash (openGame pubV adversary))
              table 0)
            (Structure.witness (blocks.body (E := E) member pubV total) certificate))
        (Structure.breaks (blocks.body (E := E) member pubV total)) out :=
  verifyOpen_output30Of (E := E) member blocks pubV apart inside
    (Paged.Members.const _ (pubV.withSponge Duplex.empty)) (fun _ => pubV) id adversary aux hash
    budget table tape result

/-- `verifyOpen_output30` for the verifier `verifyProof`, which reads its setup from the seed
only: the matrices of the root are `rootKey30 r pubV.sealed`. -/
theorem verifyProof_output30 (apart : blocks.Apart) (inside : 586 < total)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) (budget : ℕ)
    (table : Addr → Reply) (tape : Tape Addr (Option Coord) (CodeSlot E) budget total)
    {out : outputOf (blocks.body (E := E) member pubV.sealed total)}
    (result : Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
      ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed aux
        hash (game pubV adversary))
      budget table tape = some out) :
    blocks.accepts (E := E) member pubV.sealed total
        ((Structure.protocol (blocks.body (E := E) member pubV.sealed total)).final
          ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
            aux hash (game pubV adversary)) table) ∧
      Sum.elim
        (fun certificate =>
          OpensAt 0 (fun _ => rootCommit30 r pubV) (fun _ => rootValue30 (E := E) pubV)
            (fun _ => rootPlace30 (E := E) r pubV) (rootKey30 r pubV.sealed) Key30.mass
            ((Structure.protocol (blocks.body (E := E) member pubV.sealed total)).input
              ((model30 (E := E) member).closedProver blocks
                (pubV.withSponge Duplex.empty).sealed aux hash (game pubV adversary))
              table 0)
            (Structure.witness (blocks.body (E := E) member pubV.sealed total) certificate))
        (Structure.breaks (blocks.body (E := E) member pubV.sealed total)) out :=
  verifyOpen_output30 (E := E) member blocks pubV.sealed adversary apart inside aux hash
    budget table tape result

end Output

end NightstreamFPrime.Spec.Compression.Akita.Replay
