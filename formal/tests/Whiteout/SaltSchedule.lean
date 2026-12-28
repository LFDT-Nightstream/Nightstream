import tests.Whiteout.SaltUnit
import tests.Whiteout.StepSalt

/-! # Preserving the pad message while the public history advances -/

namespace Whiteout.SaltSchedule
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`SaltDigits,`SaltKey,`LinearMatrix,`StepSupport,`LawCreate,`LawGeometry,`LawSalt,`LawPad,
      `LawSchedule,`LawOrdered,`CoinSystem] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LawCreate `Whiteout.LawCreate
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `StageDraw (ns ++ `Draw) ::
      .explicit `makeDraw (ns ++ `Draw.mk) :: s.openDecls }

attribute [local instance] finiteRing finiteExt
variable {K Y A T S : Type}

private abbrev State (Y : Type) := Message × Y

private structure Move (K Y A T : Type) where
  key : K → A
  shift : K → State Y → T
  update : K → State Y → T → Game Y

private def keep (d : Move K Y A T) : StageDraw K (State Y) A T :=
  makeDraw d.key d.shift (fun k x t => (d.update k x t).map (Prod.mk x.1))

private structure Recipe (K Y : Type) where
  stream : K → Stream
  before : Fin 4 → StageDraw K (State Y) (Key 1 23 128) (Out 128)
  after : Fin 6 → Move K Y (Key 1 23 128) (Out 128)
  residual : Move K Y (Key 5 81 256) (Out 1280)
  send : K → State Y → Out 1280 → Game Y

private def layout (p : Recipe K Y) : SaltLayout K (State Y) :=
  SaltLayout.mk (fun i => if h : i.val < 4 then p.before ⟨i.val,h⟩
    else keep (p.after ⟨i.val-4,by omega⟩)) (keep p.residual)
    (makeDraw (fun k => saltKey (p.stream k))
      (fun k x => splitPad.symm (offset (p.stream k) x.1,0))
      (fun k x z => (p.send k x (splitPad z).1).map (Prod.mk x.1)))

private def Preserves (g : Step K (State Y)) :=
  ∀ k x, Supported (Step.real g k x) fun y => y.1 = x.1

private theorem tagged [Fintype S] [Nonempty S] [Fintype T] [AddCommGroup T]
    (hash : A → S → T) (d : Move K Y A T) :
    Preserves (drawStep hash (keep d)) := fun _ _ _ => rfl

private theorem keeps (p : Recipe K Y) : ∀ g ∈ (rounds (layout p)).drop 4, Preserves g := by
  have path : (rounds (layout p)).drop 4 =
      ((List.finRange 6).map fun i => drawStep outerHash (keep (p.after i))) ++
        [drawStep residualHash (keep p.residual)] := rfl
  rw [path]
  intro g h
  rcases List.mem_append.mp h with h|h
  · obtain ⟨i,_,rfl⟩ := List.mem_map.mp h
    exact tagged _ (p.after i)
  · obtain rfl := List.mem_singleton.mp h
    exact tagged _ p.residual

private theorem drive_keeps (l : List (Step K (State Y))) (k : K) (m : Message)
    (g : Game (State Y)) (ok : ∀ a ∈ l, Preserves a) (initial : Supported g fun x => x.1 = m) :
    Supported (drive l Step.real k g) fun y => y.1 = m := by
  induction l generalizing g with
  | nil => exact initial
  | cons a l ih =>
    have h := ok a List.mem_cons_self
    apply ih (g.bind (Step.real a k)) (fun b hb => ok b (List.mem_cons_of_mem _ hb))
    exact supported_bind initial fun x hx t => (h k x t).trans hx

variable (p : Recipe K Y) (k : K) (x : State Y)

private theorem retained (u : Out 1280) :
    Supported (history (layout p) Step.real k x u) fun y => y.1 = x.1 :=
  drive_keeps _ _ _ _ (keeps p) (fun _ => rfl)

private theorem in_support [Fintype S] [Nonempty S] [AddCommGroup T] (d : T) (f : S → T) :
    Supported ((Game.uniform fun s => Game.pure (f s)).map (d + ·)) fun z =>
      ∃ s, d + f s = z :=
  fun t => ⟨t.1.1,rfl⟩

private theorem from_source : Supported (source (layout p) k x) fun z =>
    ∃ s : Coins, image (p.stream k) x.1 s = z :=
  in_support (splitPad.symm (offset (p.stream k) x.1,0)) (padHash (saltKey (p.stream k)))

end
end Whiteout.SaltSchedule
