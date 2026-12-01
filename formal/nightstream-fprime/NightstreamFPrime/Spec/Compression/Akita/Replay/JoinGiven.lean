import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStage
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentGiven

/-! The answers of the stages of a level as the readings of the code (Akita revision `d50f700`;
`Extract/PresentGiven.lean`).

- `Tier.Agrees T c path source point`: the answer of the fold stage of the level decodes to `c`,
  and the answers of its later stages have `Extract.Samples` for its checks on `path`.
  `Tier.Agrees.shows` gives `Tier.Shows` on pages with the cells `Extract.cellsOf`
  (`Extract.Tier.presents_of_samples`). `Tier.Shows.agrees` is the converse for a run, and
  `Tier.Agrees.mapWire` keeps `Tier.Agrees` after a change of the wire messages that keeps the
  checks of the level (`Tier.Shows.agrees_mapWire` has the two steps). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix Packs Samples
  countDraws)

open Replayer

section Agrees

variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
  [Fintype Slot] {total : ℕ}

/-- The answers of a transcript have the readings `c` and `path` of a level: the answer of its
fold stage decodes at each fold coordinate to `c`, and the answers of its later stages have
`Extract.Samples` for its checks for the source `source` on `path`. -/
def Tier.Agrees (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    (c : (b : Block) → Ring b) (path : List Move) (source : Source)
    (point : Prefix Wire (Option Coord → Slot) total) : Prop :=
  (∃ reply, point.reply T.start = some reply ∧ ∀ b, T.decode b (reply (T.block b)) = some (c b)) ∧
    Samples (Coord → Slot) (T.check (point.wire T.start) c source) path
      (((point.rest.take T.finish).drop (T.start + 1)).map fun move => view move.1)

/-- A level that shows the challenges `c` and a path on which its checks run has `Tier.Agrees`. -/
theorem Tier.Shows.agrees {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
    {c : (b : Block) → Ring b} {path : List Move} {source : Source}
    {point : Prefix Wire (Option Coord → Slot) total} {result : Result}
    (runs : (T.check (point.wire T.start) c source).Runs path result)
    (shows : Tier.Shows T c path source point) : Tier.Agrees T c path source point := by
  obtain ⟨⟨reply, answered, decoded⟩, presented⟩ := shows
  have challenged : T.challenge point = c :=
    Extract.challengeAt_of_reply T.decode T.block T.start answered decoded
  rw [challenged] at presented
  have samples := Extract.Presents.samples presented runs
  rw [List.map_map] at samples
  exact ⟨⟨reply, answered, decoded⟩, samples⟩

/-- The answers of a transcript after a change of its wire messages. -/
theorem Prefix.mapWire_views {Reply β : Type} (f : ℕ → Wire → Wire)
    (point : Prefix Wire Reply total) (h : Reply → β) :
    (Prefix.mapWire f point).rest.map (fun move => h move.1) =
      point.rest.map fun move => h move.1 := by
  refine List.ext_getElem? fun k => ?_
  show ((point.rest.zipIdx.map fun x => (x.1.1, f (x.2 + 1) x.1.2)).map fun move => h move.1)[k]? =
    _
  rw [List.getElem?_map, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_map]
  cases point.rest[k]? <;> rfl

omit [∀ b, Zero (Ring b)] in
/-- `Tier.Agrees` holds on the transcript with the wire messages `f k`, when `f` keeps the checks
of the level at its fold stage. -/
theorem Tier.Agrees.mapWire {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
    {c : (b : Block) → Ring b} {path : List Move} {source : Source}
    {point : Prefix Wire (Option Coord → Slot) total} (f : ℕ → Wire → Wire)
    (long : T.start ≤ point.rest.length)
    (check : T.check (f T.start (point.wire T.start)) = T.check (point.wire T.start))
    (agrees : Tier.Agrees T c path source point) :
    Tier.Agrees T c path source (Prefix.mapWire f point) := by
  obtain ⟨⟨reply, answered, decoded⟩, samples⟩ := agrees
  refine ⟨⟨reply, (Prefix.mapWire_reply f point _).trans answered, decoded⟩, ?_⟩
  rw [Prefix.mapWire_wire f point long, check, List.map_drop, List.map_take,
    Prefix.mapWire_views f point view, ← List.map_take, ← List.map_drop]
  exact samples

/-- A level on `Extract.Page.read` with `Tier.Agrees` shows the challenges and the path, when
the level has the stages from `start` to `finish`, the path fits the cells, and the wire message
`start + 1 + j` up to `finish` has the cells `Extract.cellsOf path j`. -/
theorem Tier.Agrees.shows {Data F : Type} [Zero F] {slots width cap : ℕ}
    {T : Tier Block Ring Stmt Brk Wit Weak (Extract.Page Data F slots width cap) Coord Slot Result
      Source}
    (reads : T.read = Extract.Page.read) {c : (b : Block) → Ring b} {path : List Move}
    {source : Source}
    {point : Prefix (Extract.Page Data F slots width cap) (Option Coord → Slot) total}
    {start finish next : ℕ} (started : T.start = start) (finished : T.finish = finish)
    (fits : Fits F width cap slots path 0 next)
    (cells : ∀ j, start + 1 + j ≤ finish →
      (point.wire (start + 1 + j)).cells = Extract.cellsOf path j)
    (agrees : Tier.Agrees T c path source point) : Tier.Shows T c path source point := by
  subst started finished
  obtain ⟨⟨reply, answered, decoded⟩, samples⟩ := agrees
  exact ⟨⟨reply, answered, decoded⟩,
    (Extract.Tier.presents_of_samples T reads answered decoded source fits.1 samples
      fun j _ le => cells j le).2⟩

/-- `Tier.Shows.agrees` and `Tier.Agrees.mapWire` for a level whose checks run on the path from
a wire message `w` with the checks of the wire message of the fold stage. -/
theorem Tier.Shows.agrees_mapWire
    {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
    {c : (b : Block) → Ring b} {path : List Move} {source : Source}
    {point : Prefix Wire (Option Coord → Slot) total} (f : ℕ → Wire → Wire)
    (long : T.start ≤ point.rest.length)
    (check : T.check (f T.start (point.wire T.start)) = T.check (point.wire T.start)) {w : Wire}
    (same : T.check w = T.check (point.wire T.start))
    (runs : ∃ result, (T.check w c source).Runs path result)
    (shows : Tier.Shows T c path source point) :
    Tier.Agrees T c path source (Prefix.mapWire f point) := by
  obtain ⟨result, runs⟩ := runs
  rw [same] at runs
  exact Tier.Agrees.mapWire f long check (Tier.Shows.agrees runs shows)

end Agrees

end NightstreamFPrime.Spec.Compression.Akita.Replay
