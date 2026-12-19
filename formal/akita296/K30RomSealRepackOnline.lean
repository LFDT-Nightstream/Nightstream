import K30RomSealRepackFiltered

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Lib
open Extract
open Wire.Opening (Replies Slot single)
open K30V29W29 (level₃ level₄ level₅ level₆ quarter₃ quarter₄ quarter₅ quarter₆)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (s : Supply) (A : Fresh.Key) (c : Certificate) (v : Table)

def packet (r : Replies) :=
  (Layers.certificate s A (Tensor.branch r c v)).opening

private theorem emit_payload {l : Key20.Level} {m : ℕ} (q : 4*m = l.shape.innerDegree)
    (key : NightstreamFPrime.Spec.Compression.Akita.Key l.shape) (op : OpeningKey l.opening)
    (w w' : Table) (r r' : Readers.Tensor E l.shape × E) (eq : w = w') :
    (Layers.emit (l := l) q key op (packed (E := E) w) r).payload =
      (Layers.emit (l := l) q key op (packed (E := E) w') r').payload := by
  subst w'
  simp only [Layers.emit,honestTraceClaim,TraceClaim.ofPoint]

variable {r t : Replies} {k : ℕ} (prior : ∀ j, j < k → r j = t j)

include prior in
theorem commit (i : Fin 5) (ready : Wire.commitAt i ≤ k) :
    ((packet s A c v r).fold i).payload = ((packet s A c v t).fold i).payload := by
  let o := Registered.tower s A
  match i with
  | 0 => simp only [packet,Layers.certificate,Layers.write,Layers.claim₂,sourceClaim,Tensor.branch]; rfl
  | 1 =>
    exact emit_payload (l := level₃) quarter₃ o.key₃ o.openKey₃
      _ _ (Tensor.pointRow r 0) (Tensor.pointRow t 0)
      (Tensor.output_fixed 0 s A c v prior ready)
  | 2 =>
    exact emit_payload (l := level₄) quarter₄ o.key₄ o.openKey₄
      _ _ (Tensor.pointRow r 1) (Tensor.pointRow t 1)
      (Tensor.output_fixed 1 s A c v prior ready)
  | 3 =>
    exact emit_payload (l := level₅) quarter₅ o.key₅ o.openKey₅
      _ _ (Tensor.pointRow r 2) (Tensor.pointRow t 2)
      (Tensor.output_fixed 2 s A c v prior ready)
  | 4 =>
    exact emit_payload (l := level₆) quarter₆ o.key₆ o.openKey₆
      _ _ (Tensor.pointRow r 3) (Tensor.pointRow t 3)
      (Tensor.output_fixed 3 s A c v prior ready)

include prior in
theorem reveal (i : Fin 5) (ready : Wire.openAt i ≤ k) :
    (packet s A c v r).fold i = (packet s A c v t).fold i := by
  let o := Registered.tower s A
  match i with
  | 0 =>
    have eq := Wire.Opening.coords_eq prior (a := 283) (n := 25) ready
    simp only [packet,Layers.certificate,Layers.write,Layers.claim₂,Tensor.branch,Tensor.points,eq]
  | 1 =>
    have past := lt_of_lt_of_le (show 108 + Draws.stage 0 < Wire.openAt 1 by decide) ready
    exact congrArg₂ (fun w p => Layers.emit (l := level₃) quarter₃ o.key₃ o.openKey₃ (packed (E := E) w) p)
      (Tensor.output_fixed 0 s A c v prior past) (Tensor.row_fixed 0 prior ready)
  | 2 =>
    have past := lt_of_lt_of_le (show 108 + Draws.stage 1 < Wire.openAt 2 by decide) ready
    exact congrArg₂ (fun w p => Layers.emit (l := level₄) quarter₄ o.key₄ o.openKey₄ (packed (E := E) w) p)
      (Tensor.output_fixed 1 s A c v prior past) (Tensor.row_fixed 1 prior ready)
  | 3 =>
    have past := lt_of_lt_of_le (show 108 + Draws.stage 2 < Wire.openAt 3 by decide) ready
    exact congrArg₂ (fun w p => Layers.emit (l := level₅) quarter₅ o.key₅ o.openKey₅ (packed (E := E) w) p)
      (Tensor.output_fixed 2 s A c v prior past) (Tensor.row_fixed 2 prior ready)
  | 4 =>
    have past := lt_of_lt_of_le (show 108 + Draws.stage 3 < Wire.openAt 4 by decide) ready
    exact congrArg₂ (fun w p => Layers.emit (l := level₆) quarter₆ o.key₆ o.openKey₆ (packed (E := E) w) p)
      (Tensor.output_fixed 3 s A c v prior past) (Tensor.row_fixed 3 prior ready)

def finalTable (r : Replies) := packed (E := E) (Tensor.output r s A c v 4)

def expose (r : Replies) :=
  Last.prepare s (finalTable s A c v r) (packet s A c v r)

private theorem release {α : Type} {P : Prop} [Decidable P] {a b d : α}
    (eq : P → a = b) : (if P then a else d) = (if P then b else d) := by
  split
  · exact eq ‹P›
  · rfl

include prior in
theorem visible (limit : k ≤ 734) :
    Wire.visible (expose s A c v r) k = Wire.visible (expose s A c v t) k := by
  have fixed (ready : 641 ≤ k) : finalTable s A c v r = finalTable s A c v t :=
    congrArg (fun w => packed (E := E) w) (Tensor.output_fixed 4 s A c v prior ready)
  have tail (ready : 734 ≤ k) :
      (packet s A c v r).last = (packet s A c v t).last ∧
      (packet s A c v r).scale = (packet s A c v t).scale := by
    have eq := Tensor.row_fixed 4 prior ready
    exact ⟨congrArg Prod.fst eq,congrArg Prod.snd eq⟩
  unfold Wire.visible
  simp only [expose,Last.prepare,Last.issue]
  rw [Readers.Message.mk.injEq]
  refine ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,?_,release ?_,release ?_,release ?_,release ?_,release ?_⟩
  · funext i
    rw [Readers.Fold.mk.injEq]
    exact ⟨release (commit s A c v prior i),
      release fun h => congrArg Readers.Fold.opening (reveal s A c v prior i h),
      release fun h => congrArg Readers.Fold.row (reveal s A c v prior i h)⟩
  · intro h
    simp only [fixed h]
  · intro h
    simp only [fixed (by omega),(tail h).1,(tail h).2]
  · intro h
    exact (tail h).2
  · intro h
    funext j
    simp only [Last.partials,fixed (by omega),(tail h).1]
  · omega

open Tensor (start stop width)
open Wire.Opening (coords drawE)

def letter (r : Replies) (i : Fin 5) (a : ℕ) : Slot :=
  let w := Tensor.output r s A c v i
  let tail := Tensor.tail r i
  if a = Tensor.start i then Tensor.first w (Tensor.head r i) tail
  else if a = Tensor.stop i then Tensor.finalSlot r i w
  else
    let p := coords r (Tensor.start i+1) (a-(Tensor.start i+1))
    let round := combRound tail.length (tensorTables w tail (drawE r (Tensor.start i))) productComb
    single (.vector (Tensor.polynomial round p) (by decide))

include prior in
theorem letter_fixed (i : Fin 5) (a : ℕ) (begun : Tensor.start i ≤ a) (ready : a ≤ k) :
    letter s A c v r i a = letter s A c v t i a := by
  have past := (show ∀ j, 108 + Draws.stage j < Tensor.start j by decide) i
  have eq := Tensor.output_fixed i s A c v prior (past.trans_le (begun.trans ready))
  have enough : width i < Tensor.start i := (show ∀ j, width j < Tensor.start j by decide) i
  have tail : Tensor.tail r i = Tensor.tail t i :=
    Wire.Opening.coords_eq prior (by omega)
  unfold letter
  dsimp only
  split
  · unfold Tensor.head drawE
    rw [eq,tail,prior _ (by omega)]
  · rename_i later
    split
    · rename_i last
      exact Tensor.final_fixed i s A c v prior (by omega)
    · unfold drawE
      rw [eq,tail,prior _ (by omega),Wire.Opening.coords_eq prior (by omega)]

def index (a : ℕ) : Option (Fin 5) :=
  (List.finRange 5).find? fun i => decide (Tensor.start i ≤ a ∧ a ≤ Tensor.stop i)

def page (r : Replies) (u : Fin 569) :=
  match index (166+u.val) with
  | some i => Wire.Opening.pack (letter s A c v r i (166+u.val)) (c.pages u).2
  | none => c.pages u

include prior in
theorem page_fixed (u : Fin 569) (ready : 166+u.val ≤ k) :
    page s A c v r u = page s A c v t u := by
  unfold page
  split
  · rename_i i found
    unfold index at found
    have flag := List.find?_some found
    have inside := of_decide_eq_true flag
    rw [letter_fixed s A c v prior i _ inside.1 ready]
  · rfl

def render (r : Replies) : Certificate :=
  {c with opening := expose s A c v r, pages := page s A c v r}

variable (V : Targets)

include prior in
theorem stable (j : ℕ) (ready : 108+j ≤ k) (limit : k ≤ 734) :
    stream (present V (render s A c v r)) j = stream (present V (render s A c v t)) j := by
  have body : (render s A c v r).body j = (render s A c v t).body j := by
    unfold Certificate.body
    split
    · rfl
    split
    · rfl
    split
    · rfl
    split
    · rfl
    split
    · rename_i bound
      exact congrArg Body.tower (page_fixed s A c v prior ⟨j-58,by omega⟩ (by simp; omega))
    · rfl
  rw [staged _ _ _ (by omega),staged _ _ _ (by omega),body]
  have eq := visible s A c v (k := 108+j) (r := r) (t := t)
    (fun l hl => prior l (hl.trans_le ready)) (by omega)
  exact congrArg (fun m => (⟨(V,c.values),m,(render s A c v t).body j⟩ : Word Body)) eq

def address (r : Replies) (n : ℕ) (room : n < 627) : Key Body :=
  let w := stream (present V (render s A c v r))
  ⟨w 0,(List.range n).map (fun j => w (j+1)),by
    rw [List.length_map,List.length_range]
    exact room.le.trans (by decide)⟩

include prior in
theorem address_fixed (n : ℕ) (room : n < 627) (ready : 108+n ≤ k) (limit : k ≤ 734) :
    address s A c v V r n room = address s A c v V t n room := by
  apply Address.ext
  · exact stable s A c v prior V 0 (by omega) limit
  · apply List.map_congr_left
    intro j hj
    have := List.mem_range.mp hj
    exact stable s A c v prior V (j+1) (by omega) limit

variable (h : Oracle Body)

def generate : ℕ → Replies
  | 0 => fun _ => Classical.ofNonempty
  | n+1 =>
    let r := generate n
    if room : n < 627 then
      Function.update r (108+n) (h (address s A c v V r n room))
    else r

theorem extends_prefix (n : ℕ) (j : ℕ) (lt : j < 108+n) :
    generate s A c v V h (n+1) j = generate s A c v V h n j := by
  rw [generate]
  split
  · exact Function.update_of_ne lt.ne _ _
  · rfl

theorem consistent (n i : ℕ) (room : i < 627) (hi : i < n) :
    let r := generate s A c v V h n
    r (108+i) = h (address s A c v V r i room) := by
  induction n with
  | zero => omega
  | succ n ih =>
    dsimp only
    have same : address s A c v V (generate s A c v V h (n+1)) i room =
        address s A c v V (generate s A c v V h n) i room :=
      address_fixed s A c v (k := 108+i)
        (fun j hj => extends_prefix s A c v V h n j (by omega)) V i room le_rfl (by omega)
    rw [same]
    by_cases eq : i = n
    · subst n
      rw [generate]
      simp only [dite_eq_left room,Function.update_self]
    · exact (extends_prefix s A c v V h n _ (by omega)).trans (ih (by omega))

def finish (r : Replies) : Certificate :=
  let z := render s A c v r
  {z with opening := {z.opening with response := Last.response (finalTable s A c v r) (r 734)}}

theorem before_finish (r : Replies) (j : ℕ) (room : j < 627) :
    stream (present V (finish s A c v r)) j = stream (present V (render s A c v r)) j := by
  rw [staged _ _ _ (by omega),staged _ _ _ (by omega)]
  have body : (finish s A c v r).body j = (render s A c v r).body j := rfl
  rw [body]
  simp only [finish,Wire.visible,show ¬735 ≤ 108+j by omega,ite_false]

def certificate := finish s A c v (generate s A c v V h 627)

def path := (transcript maxStages (Packet.accept s A)).final
  (.done (stream (present V (certificate s A c v V h)))) h

theorem recorded (i : ℕ) (room : i < 627) :
    (path s A c v V h).reply i = some (generate s A c v V h 627 (108+i)) := by
  unfold path certificate
  have ok : i < maxStages := room.trans_le (by decide)
  rw [Registered.recorded _ _ _ _ ok,path_key _ _ _ _ ok.le,
    consistent s A c v V h 627 i room room]
  apply congrArg some
  apply congrArg h
  apply Address.ext
  · exact before_finish s A c v V _ 0 (by decide)
  · apply List.map_congr_left
    intro j hj
    exact before_finish s A c v V _ _ (lt_of_le_of_lt (List.mem_range.mp hj) room)

theorem terminal :
    let z := certificate s A c v V h
    ∃ a, (path s A c v V h).reply 626 = some a ∧
      z.opening.response = Last.response (finalTable s A c v (generate s A c v V h 627)) a :=
  ⟨_,recorded s A c v V h 626 (by decide),rfl⟩

theorem generated_prior (g : Oracle Body) (n : ℕ)
    (agree : ∀ a : Key Body, a.rest.length < n → h a = g a) :
    generate s A c v V h n = generate s A c v V g n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [generate,generate,ih (fun a ha => agree a (by omega))]
    split
    · rw [agree _ (by simp [address])]
    · rfl

theorem rewind (i n : ℕ) (le : i ≤ n) (a : ℕ) (lt : a < 108+i) :
    generate s A c v V h n a = generate s A c v V h i a := by
  induction n, le using Nat.le_induction with
  | base => rfl
  | succ n le ih =>
    exact (extends_prefix s A c v V h n a (by omega)).trans ih

def site (i : Fin 5) : Fin 569 := ![214,299,380,474,568] i

theorem sites (i : Fin 5) :
    166 + (site i).val = Tensor.stop i ∧ index (166 + (site i).val) = some i := by
  revert i
  decide

theorem at_site (r : Replies) (i : Fin 5) :
    (render s A c v r).pages (site i) =
      Wire.Opening.pack (Tensor.finalSlot r i (Tensor.output r s A c v i)) (c.pages (site i)).2 := by
  have later : Tensor.stop i ≠ Tensor.start i := by unfold Tensor.stop; omega
  simp only [render,page,(sites i).2]
  simp only [(sites i).1,letter,ite_eq_right later,ite_true]

variable (u : Fin 569) (slot : Slot) (n : Fin 4096)

private theorem change_packet (r : Replies) :
    packet s A (Pages.put c u slot n) v r = packet s A c v r := by
  have eq : Layers.write s A (Tensor.branch r (Pages.put c u slot n) v) =
      Layers.write s A (Tensor.branch r c v) := by
    funext i
    fin_cases i <;> rfl
  unfold packet Layers.certificate
  rw [eq]
  rfl

private theorem change_output (r : Replies) (i : Fin 5) :
    Tensor.output r s A (Pages.put c u slot n) v i = Tensor.output r s A c v i := by
  fin_cases i <;> rfl

theorem updated (r : Replies) (i : Fin 5) :
    let m := Tensor.finalSlot r i (Tensor.output r s A c v i)
    render s A (Pages.put c (site i) slot n) v r = Pages.put (render s A c v r) (site i) m n := by
  let m := Tensor.finalSlot r i (Tensor.output r s A c v i)
  have eq : page s A (Pages.put c (site i) slot n) v r =
      Function.update (page s A c v r) (site i) (Wire.Opening.pack m n) := by
    funext j
    by_cases same : j = site i
    · subst j
      rw [Function.update_self]
      change (render s A (Pages.put c (site i) slot n) v r).pages (site i) = _
      rw [at_site,change_output]
      simp only [Pages.put,Function.update_self,Wire.Opening.pack]
      rfl
    rw [Function.update_of_ne same]
    unfold page
    split
    · rename_i k _
      unfold letter
      rw [change_output]
      simp only [Pages.put,Function.update_of_ne same]
    · exact Function.update_of_ne same _ _
  dsimp only
  unfold render expose finalTable
  rw [change_packet,change_output,eq]
  rfl

def localStage (i : Fin 5) := 58 + (site i).val

theorem stage_lt (i : Fin 5) : localStage i < 627 := by unfold localStage; omega

theorem earlier (i : Fin 5) (m : ℕ) (le : m ≤ localStage i) :
    generate s A (Pages.put c (site i) slot n) v V h m = generate s A c v V h m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    have room := lt_of_lt_of_le le (stage_lt i).le
    have old := ih (by omega)
    let y := generate s A c v V h m
    have eq : address s A (Pages.put c (site i) slot n) v V y m (by omega) =
        address s A c v V y m (by omega) := by
      apply Address.ext
      · simp only [address,updated]
        exact Pages.prior _ _ _ _ _ _ (by omega)
      · simp only [address,updated]
        apply List.map_congr_left
        intro j hj
        have := List.mem_range.mp hj
        exact Pages.prior _ _ _ _ _ _ (by unfold localStage at le; omega)
    rw [generate,generate,old]
    simp only [dite_eq_left (show m < 627 by omega),eq,y]

def history (i : Fin 5) := generate s A c v V h (localStage i)

def message (i : Fin 5) :=
  Tensor.finalSlot (history s A c v V h i) i (Tensor.output (history s A c v V h i) s A c v i)

def applyNonce (i : Fin 5) := Pages.put c (site i) (message s A c v V h i) n

theorem selected (i : Fin 5) :
    let r := history s A c v V h i
    let x := applyNonce s A c v V h n i
    (path s A x v V h).reply (localStage i) =
      some (h (Pages.key V (render s A c v r) (site i) (message s A c v V h i) n)) := by
  let x := applyNonce s A c v V h n i
  have room := stage_lt i
  have prev : history s A x v V h i = history s A c v V h i := earlier s A c v V h _ n i _ le_rfl
  dsimp only
  rw [recorded _ _ _ _ _ _ _ room, consistent _ _ _ _ _ _ _ _ room room]
  have same : address s A x v V (generate s A x v V h 627) (localStage i) room =
      address s A x v V (history s A x v V h i) (localStage i) room :=
    address_fixed s A x v (k := 108+localStage i)
      (fun j hj => rewind s A x v V h _ _ room.le j hj) V _ room le_rfl (by omega)
  rw [same,prev]
  apply congrArg some
  apply congrArg h
  apply Address.ext <;> simp only [address,x,applyNonce,updated,Pages.key,message]
  rfl

def eligible (i : Fin 5) (r : Replies) (a : Reply) : Prop :=
  if small : i.val < 4 then
    Retry.keep s A (Tensor.branch r c v) (Fin.succ (⟨i.val,small⟩ : Fin 4)) a
  else Last.keep (finalTable s A c v r) a

def plan (i : Fin 5) : Pages.Plan :=
  let r := history s A c v V h i
  ⟨V,render s A c v r,message s A c v V h i,fun a => decide (eligible s A c v i r a)⟩

def search (i : Fin 5) :=
  let p := plan s A c v V h i
  Pages.find p.targets p.cert (site i) p.slot (fun a => p.keep a = true) h

def step (i : Fin 5) :=
  applyNonce s A c v V h ((search s A c v V h i).getD 0) i

theorem step_ok (i : Fin 5) (ok : search s A c v V h i ≠ none) :
    ∃ a, (path s A (step s A c v V h i) v V h).reply (localStage i) = some a ∧
      eligible s A c v i (history s A c v V h i) a := by
  unfold step
  obtain ⟨n,hit⟩ := Option.ne_none_iff_exists'.mp ok
  rw [hit,Option.getD_some]
  refine ⟨_,selected s A c v V h n i,?_⟩
  unfold search Pages.find at hit
  have found := List.find?_some hit
  exact of_decide_eq_true (of_decide_eq_true found)

def walk : ℕ → Certificate
  | 0 => c
  | m+1 =>
    let old := walk m
    if room : m < 5 then step s A old v V h ⟨m,room⟩ else old

theorem earlier_reply (i : Fin 5) (j : ℕ) (lt : j < localStage i) :
    (path s A (step s A c v V h i) v V h).reply j = (path s A c v V h).reply j := by
  have room := lt.trans (stage_lt i)
  rw [recorded _ _ _ _ _ _ _ room,recorded _ _ _ _ _ _ _ room]
  have le := (stage_lt i).le
  have short : 108+j < 108+localStage i := by omega
  rw [rewind _ _ _ _ _ _ _ _ le _ short,rewind s A c v V h _ _ le _ short]
  unfold step applyNonce
  rw [earlier s A c v V h _ _ i _ le_rfl]

theorem retained (i : Fin 5) (m : ℕ) (ready : i.val < m) :
    (path s A (walk s A c v V h m) v V h).reply (localStage i) =
      (path s A (step s A (walk s A c v V h i.val) v V h i) v V h).reply (localStage i) := by
  induction m with
  | zero => omega
  | succ m ih =>
    rw [walk]
    split
    · rename_i room
      by_cases eq : i.val = m
      · subst m
        rfl
      · have lt : i < (⟨m,room⟩ : Fin 5) := by change i.val < m; omega
        have inc := (show ∀ a b : Fin 5, a < b → localStage a < localStage b by decide) i _ lt
        rw [earlier_reply s A _ v V h _ _ inc]
        exact ih (by omega)
    · exact ih (by omega)

def reached (i : Fin 5) := walk s A c v V h i.val

def success (i : Fin 5) := search s A (reached s A c v V h i) v V h i ≠ none

theorem on_path (i : Fin 5) (ok : success s A c v V h i) :
    let x := reached s A c v V h i
    ∃ a, (path s A (walk s A c v V h 5) v V h).reply (localStage i) = some a ∧
      eligible s A x v i (history s A x v V h i) a := by
  dsimp only
  rw [retained s A c v V h i 5 i.isLt]
  exact step_ok s A _ v V h i ok

theorem plan_fixed (i : Fin 5) (g : Oracle Body)
    (agree : ∀ a : Key Body, a.rest.length < localStage i → h a = g a) :
    plan s A c v V h i = plan s A c v V g i := by
  unfold plan message history
  rw [generated_prior s A c v V h g _ agree]

theorem step_fixed (i : Fin 5) (g : Oracle Body)
    (agree : ∀ a : Key Body, a.rest.length ≤ localStage i → h a = g a) :
    step s A c v V h i = step s A c v V g i := by
  have before : ∀ a : Key Body, a.rest.length < localStage i → h a = g a :=
    fun a ha => agree a ha.le
  have eq : search s A c v V h i = search s A c v V g i := by
    unfold search
    rw [plan_fixed s A c v V h i g before]
    dsimp only
    unfold Pages.find
    apply congrArg (fun f => (List.finRange 4096).find? f)
    funext n
    rw [agree _ (by simp [Pages.key,localStage])]
  unfold step applyNonce message history
  rw [eq,generated_prior s A c v V h g _ before]

theorem walk_fixed (g : Oracle Body) (m bound : ℕ)
    (lt : ∀ j : Fin 5, j.val < m → localStage j < bound)
    (agree : ∀ a : Key Body, a.rest.length < bound → h a = g a) :
    walk s A c v V h m = walk s A c v V g m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [walk,walk,ih (fun j hj => lt j (by omega))]
    split
    · rename_i room
      exact step_fixed s A _ v V h _ g fun a ha =>
        agree _ (ha.trans_lt (lt ⟨m,room⟩ (by simp)))
    · rfl

def trial (i : Fin 5) := plan s A (reached s A c v V h i) v V h i

theorem causal (i : Fin 5) (g : Oracle Body)
    (agree : ∀ a : Key Body, a.rest.length < localStage i → h a = g a) :
    trial s A c v V h i = trial s A c v V g i := by
  have lt := (show ∀ a b : Fin 5, b.val < a.val → localStage b < localStage a by decide) i
  unfold trial reached
  rw [walk_fixed s A c v V h g _ _ lt agree,plan_fixed s A _ v V h i g agree]

open NightstreamFPrime.Spec.RandomOracle (mass)
open scoped BigOperators

def rejection (i : Fin 5) :=
  𝔼 a : Reply, if (trial s A c v V h i).keep a then (0:ℝ) else 1

variable (x : Oracle Body → Coefficient.Input)
  (early : ∀ u g : Oracle Body, (∀ a : Key Body, a.rest.length < 272 → u a = g a) → x u = x g)

include early in
theorem exhaustion (i : Fin 5) :
    mass {u | ¬success s A (x u).cert (x u).table V u i} =
      𝔼 u : Oracle Body, (rejection s A (x u).cert (x u).table V u i)^4096 := by
  have law := Pages.adaptive (site i) (fun u => trial s A (x u).cert (x u).table V u i)
    (by
      intro u g agree
      have low : 272 ≤ localStage i := (show ∀ j, 272 ≤ localStage j by decide) i
      rw [early u g (fun a ha => agree a (ha.trans_le low))]
      exact causal s A _ _ V u i g agree)
  unfold mass
  refine Eq.trans (Finset.expect_congr rfl ?_) law
  intro u _
  simp only [Set.mem_ofPred_eq,success,search,trial,ne_eq,not_not]
  exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)

def input (j : Fin 4) :=
  let x := reached s A c v V h j.castSucc
  Tensor.branch (history s A x v V h j.castSucc) x v

theorem rejected (j : Fin 4) :
    rejection s A c v V h j.castSucc =
      1 - 1/2^(Retry.bits j.succ) * Retry.fitRate s A (input s A c v V h j) j.succ := by
  refine Eq.trans ?_ (Retry.misses s A V _ j.succ Wire.Opening.blank)
  unfold rejection
  apply Finset.expect_congr rfl
  intro a _
  simp only [trial,plan,eligible,Fin.val_castSucc,dite_eq_left j.isLt,Retry.plan,input]
  rfl

section
attribute [local irreducible] Filtered.miss Filtered.allowance Retry.rate Retry.bounded
include early in
theorem filtered_failure (j : Fin 4) (kept : Key20.Kept) :
    mass {u | ¬success s A (x u).cert (x u).table V u j.castSucc} ≤
      mass {u | ¬Retry.bounded s A (input s A (x u).cert (x u).table V u j) j.succ} + Filtered.allowance j := by
  rw [exhaustion s A V x early]
  unfold mass
  rw [← Finset.expect_const (Finset.univ_nonempty (α := Oracle Body)) (Filtered.allowance j),
    ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro u _
  by_cases ok : Retry.bounded s A (input s A (x u).cert (x u).table V u j) j.succ
  · simp only [Set.mem_ofPred_eq,ok,not_true_eq_false,ite_false,zero_add]
    rw [rejected]
    have bound := Filtered.conditional s A (input s A (x u).cert (x u).table V u j) j kept ok
    unfold Filtered.miss Retry.rate at bound
    exact bound.le
  simp only [Set.mem_ofPred_eq,ite_eq_left ok]
  refine le_trans ?_ (le_add_of_nonneg_right (by unfold Filtered.allowance; positivity))
  unfold rejection
  apply pow_le_one₀
  · exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
  · exact le_trans (Finset.expect_le_expect fun _ _ => by split <;> norm_num)
      (Finset.expect_const Finset.univ_nonempty _).le

def lastInput : Last.Input :=
  let r := history s A c v V h 4
  ⟨V,{c with opening := packet s A c v r,pages := page s A c v r},finalTable s A c v r,
    message s A c v V h 4⟩

theorem last_search :
    Last.search s (lastInput s A c v V h) h = search s A c v V h 4 := by
  unfold Last.search search
  simp only [plan,Last.plan,eligible,show ¬(4 : Fin 5).val < 4 by decide,dite_false]
  rfl

theorem last_live : Last.Live (lastInput s A c v V h).table := by
  exact Layers.live₇ s A (Tensor.branch (history s A c v V h 4) c v)

private theorem tail_eq (eq : ∀ j, j < 734 → r j = t j) :
    render s A c v r = render s A c v t := by
  have table : finalTable s A c v r = finalTable s A c v t :=
    congrArg (fun w => packed (E := E) w) (Tensor.output_fixed 4 s A c v eq (by decide))
  have row := Tensor.row_fixed 4 eq (by decide)
  have fold : (packet s A c v r).fold = (packet s A c v t).fold := by
    funext i
    exact reveal s A c v eq i ((show ∀ j, Wire.openAt j ≤ 734 by decide) i)
  have same : packet s A c v r = packet s A c v t := by
    unfold packet Layers.certificate Tensor.branch Tensor.points
    rw [Readers.Message.mk.injEq]
    exact ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl,rfl,fold,rfl,congrArg Prod.fst row,
      congrArg Prod.snd row,rfl,rfl⟩
  have pages : page s A c v r = page s A c v t := by
    funext j
    exact page_fixed s A c v eq j (by omega)
  unfold render expose
  rw [same,table,pages]

def answer (z : Certificate) (g : ℕ → E) (a : Reply) : Certificate :=
  {z with opening := {z.opening with response := Last.response g a}}

theorem last_result (found : search s A c v V h 4 = some n) :
    let x := lastInput s A c v V h
    certificate s A (step s A c v V h 4) v V h =
      Last.result s x.targets x.cert x.table x.slot n h := by
  let y := applyNonce s A c v V h n 4
  let r := generate s A y v V h 627
  let t := history s A c v V h 4
  have prior : ∀ j, j < 734 → r j = t j := by
    intro j hj
    have eq : generate s A y v V h 626 = t := earlier s A c v V h _ n 4 626 le_rfl
    exact (extends_prefix s A y v V h 626 j hj).trans (congrFun eq j)
  have table : finalTable s A y v r = finalTable s A c v t := by
    unfold finalTable
    unfold y applyNonce
    rw [change_output,Tensor.output_fixed 4 s A c v prior (by decide)]
  have read := selected s A c v V h n 4
  dsimp only at read
  rw [recorded _ _ _ _ _ _ _ (stage_lt 4)] at read
  have eq : r 734 = h (Pages.key V (render s A c v t) (site 4) (message s A c v V h 4) n) :=
    Option.some.inj read
  unfold step
  rw [found]
  change answer (render s A y v r) (finalTable s A y v r) (r 734) = _
  rw [tail_eq s A y v prior,table,eq]
  unfold y applyNonce
  rw [updated]
  rfl

theorem checked (kept : Key20.Kept) (ok : success s A c v V h 4)
    (rounds : Carry.Rounds s A (path s A (walk s A c v V h 5) v V h)
      (certificate s A (walk s A c v V h 5) v V h).opening) :
    Packet.checked s A h (present V (certificate s A (walk s A c v V h 5) v V h)) := by
  let y := reached s A c v V h 4
  let x := lastInput s A y v V h
  obtain ⟨n,found⟩ := Option.ne_none_iff_exists'.mp ok
  have eq : certificate s A (walk s A c v V h 5) v V h =
      Last.result s x.targets x.cert x.table x.slot n h :=
    last_result s A y v V h n found
  have hit : Last.search s x h = some n := (last_search s A y v V h).trans found
  unfold path at rounds
  rw [eq] at rounds ⊢
  exact Carry.checked s A x n h rounds kept (last_live s A y v V h) hit

def finalInput := lastInput s A (reached s A c v V h 4) v V h

theorem terminal_prior (g : Oracle Body)
    (agree : ∀ a : Key Body, a.rest.length < 626 → h a = g a) :
    finalInput s A c v V h = finalInput s A c v V g := by
  unfold finalInput reached
  rw [walk_fixed s A c v V h g (4 : Fin 5).val 626 (by decide) agree]
  unfold lastInput message history
  rw [generated_prior s A _ v V h g (localStage 4) agree]

include early in
theorem terminal_failure (kept : Key20.Kept) :
    mass {u | ¬success s A (x u).cert (x u).table V u 4} ≤
      mass {u | ¬Last.small (finalInput s A (x u).cert (x u).table V u)} + (7/8 : ℝ)^4096 := by
  refine le_trans (le_of_eq ?_) (Last.exhausted s (fun u => finalInput s A (x u).cert (x u).table V u)
    (by
      intro u g agree
      rw [early u g (fun a ha => agree a (by omega))]
      exact terminal_prior s A _ _ V u g agree) kept)
  congr 1
  ext u
  simp only [Set.mem_ofPred_eq,finalInput,last_search,success,ne_eq,not_not]

private theorem union {Ω : Type} [Fintype Ω] (p : Fin 5 → Ω → Prop) :
    mass {u | ¬∀ j, p j u} ≤ ∑ j, mass {u | ¬p j u} := by
  unfold mass
  rw [← Finset.expect_sum_comm]
  refine Finset.expect_le_expect fun u _ => ?_
  split
  · rename_i e
    obtain ⟨j,hj⟩ := not_forall.mp e
    refine le_trans ?_ (Finset.single_le_sum (fun k _ => ?_) (Finset.mem_univ j))
    · simp [hj]
    · split <;> norm_num
  · exact Finset.sum_nonneg fun j _ => by split <;> norm_num

include early in
theorem joint (kept : Key20.Kept) :
    mass {u | ¬∀ i, success s A (x u).cert (x u).table V u i} ≤
      (∑ j : Fin 4, (mass {u | ¬Retry.bounded s A (input s A (x u).cert (x u).table V u j) j.succ} +
        Filtered.allowance j)) +
      (mass {u | ¬Last.small (finalInput s A (x u).cert (x u).table V u)} + (7/8 : ℝ)^4096) := by
  refine le_trans (union (fun i u => success s A (x u).cert (x u).table V u i)) ?_
  rw [Fin.sum_univ_castSucc]
  exact add_le_add (Finset.sum_le_sum fun j _ => filtered_failure s A V x early j kept)
    (terminal_failure s A V x early kept)

end

open Layers (source₃ source₄ source₅ source₆)

def risk {S : Shape} (w : Fin S.blocks → S.Source) (C T k l : ℕ) : ℝ :=
  max (Adaptive.tail (Finset.univ.sup (Norm.column w)) C k)
    (Adaptive.tail (Norm.energy w) T l)

private theorem over {v b k : ℕ} (bad : b < v) : 1 ≤ Adaptive.tail v b k := by
  apply one_le_pow₀
  rw [le_div_iff₀ (by positivity),one_mul]
  exact_mod_cast Nat.succ_le_of_lt bad

private theorem cover {S : Shape} (w : Fin S.blocks → S.Source) (C T k l : ℕ)
    (bad : ¬((∀ j, Norm.column w j ≤ C) ∧ Norm.energy w ≤ T)) : 1 ≤
      risk w C T k l := by
  unfold risk
  · by_cases ok : ∀ j, Norm.column w j ≤ C
    · exact le_max_of_le_right (over (lt_of_not_ge fun low => bad ⟨ok,low⟩))
    exact le_max_of_le_left (over (lt_of_not_ge (fun bound => ok
      (fun j => (Finset.le_sup (f := Norm.column w) (Finset.mem_univ j)).trans bound))))

def sourceRisk (z : Layers.Branch) (k l : ℕ) : Fin 4 → ℝ
  | 0 => risk (source₃ s A z) 396 178666 k l
  | 1 => risk (source₄ s A z) 239440 663689 k l
  | 2 => risk (source₅ s A z) 7741 704649 k l
  | 3 => risk (source₆ s A z) 7741 1345050 k l

attribute [local irreducible] Norm.energy Norm.column risk
private theorem dominates (z : Layers.Branch) (k l : ℕ) (j : Fin 4)
    (bad : ¬Retry.bounded s A z j.succ) : 1 ≤ sourceRisk s A z k l j := by
  fin_cases j
  · exact cover (source₃ s A z) 396 178666 k l bad
  · exact cover (source₄ s A z) 239440 663689 k l bad
  · exact cover (source₅ s A z) 7741 704649 k l bad
  · exact cover (source₆ s A z) 7741 1345050 k l bad

private theorem risk_nn {S : Shape} (w : Fin S.blocks → S.Source) (C T k l : ℕ) :
    0 ≤ risk w C T k l := by
  unfold risk Adaptive.tail
  apply le_max_of_le_right
  positivity

private theorem source_nn (z : Layers.Branch) (k l : ℕ) (j : Fin 4) :
    0 ≤ sourceRisk s A z k l j := by
  fin_cases j <;> exact risk_nn _ _ _ _ _

theorem violation (j : Fin 4) (k l : ℕ) :
    mass {u | ¬Retry.bounded s A (input s A (x u).cert (x u).table V u j) j.succ} ≤
      𝔼 u : Oracle Body, sourceRisk s A (input s A (x u).cert (x u).table V u j) k l j := by
  unfold mass
  refine Finset.expect_le_expect fun u _ => ?_
  simp only [Set.mem_ofPred_eq]
  split
  · exact dominates s A _ k l j ‹_›
  · exact source_nn s A _ k l j

open NightstreamFPrime.Spec.RandomOracle (mass_mono)

include early in
theorem packet_failure (kept : Key20.Kept) :
    mass {u | ¬Packet.checked s A u (present V (certificate s A (walk s A (x u).cert (x u).table V u 5) (x u).table V u))} ≤
      mass {u | ¬Carry.Rounds s A (path s A (walk s A (x u).cert (x u).table V u 5) (x u).table V u)
        (certificate s A (walk s A (x u).cert (x u).table V u 5) (x u).table V u).opening} +
      (mass {u | ¬Last.small (finalInput s A (x u).cert (x u).table V u)} + (7/8 : ℝ)^4096) := by
  refine le_trans (mass_mono ?_) ((mass_or_le _ _).trans
    (add_le_add le_rfl (terminal_failure s A V x early kept)))
  intro u bad
  by_cases ok : success s A (x u).cert (x u).table V u 4
  · exact .inl fun rounds => bad (checked s A (x u).cert (x u).table V u kept ok rounds)
  exact .inr ok

private theorem coefficient_update (r : Replies) :
    render s A (Pages.put c 142 slot n) v r = Pages.put (render s A c v r) 142 slot n := by
  have eq : page s A (Pages.put c 142 slot n) v r =
      Function.update (page s A c v r) 142 (Wire.Opening.pack slot n) := by
    funext j
    by_cases same : j = 142
    · subst j
      simp only [page,show index (166+(142 : Fin 569).val) = none by decide,
        Pages.put,Function.update_self]
    rw [Function.update_of_ne same]
    unfold page
    split
    · unfold letter
      rw [change_output]
      simp only [Pages.put,Function.update_of_ne same]
    · exact Function.update_of_ne same _ _
  unfold render expose finalTable
  rw [change_packet,change_output,eq]
  rfl

private theorem before_coefficient (m : ℕ) (le : m ≤ 200) :
    generate s A (Pages.put c 142 slot n) v V h m = generate s A c v V h m := by
  induction m with
  | zero => rfl
  | succ m ih =>
    have room := show m < 627 by omega
    have old := ih (by omega)
    let y := generate s A c v V h m
    have eq : address s A (Pages.put c 142 slot n) v V y m (by omega) =
        address s A c v V y m (by omega) := by
      apply Address.ext
      · simp only [address,coefficient_update]
        exact Pages.prior _ _ _ _ _ _ (by omega)
      · simp only [address,coefficient_update]
        apply List.map_congr_left
        intro j hj
        have := List.mem_range.mp hj
        exact Pages.prior _ _ _ _ _ _ (by omega)
    rw [generate,generate,old]
    simp only [dite_eq_left (show m < 627 by omega),eq,y]

private theorem coefficient_selected :
    let r := generate s A c v V h 200
    let x := Pages.put c 142 slot n
    (path s A x v V h).reply 200 =
      some (h (Pages.key V (render s A c v r) 142 slot n)) := by
  let y := Pages.put c 142 slot n
  have room : 200 < 627 := by decide
  have prev : generate s A y v V h 200 = generate s A c v V h 200 :=
    before_coefficient s A c v V h slot n _ le_rfl
  dsimp only
  rw [recorded _ _ _ _ _ _ _ room, consistent _ _ _ _ _ _ _ _ room room]
  have same : address s A y v V (generate s A y v V h 627) 200 room =
      address s A y v V (generate s A y v V h 200) 200 room :=
    address_fixed s A y v (k := 108+200)
      (fun j hj => rewind s A y v V h _ _ room.le j hj) V _ room le_rfl (by omega)
  rw [same,prev]
  apply congrArg some
  apply congrArg h
  apply Address.ext <;> simp only [address,y,coefficient_update,Pages.key]
  rfl

def initial (y : Coefficient.Input) : Coefficient.Input :=
  ⟨V, render s A y.cert y.table (generate s A y.cert y.table V h 200), y.table, y.slots⟩

def beginFold (y : Coefficient.Input) : Coefficient.Input :=
  {y with targets := V, cert := Pages.put y.cert 142 y.slots ((Lift.search (initial s A V h y) h).getD 0)}

theorem preserved (m : ℕ) :
    (path s A (walk s A c v V h m) v V h).reply 200 = (path s A c v V h).reply 200 := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [walk]
    split
    · exact (earlier_reply s A _ v V h _ 200 (by
        exact (show ∀ i, 200 < localStage i by decide) _)).trans ih
    exact ih

theorem coefficient_hit (y : Coefficient.Input)
    (ok : Lift.search (initial s A V h y) h ≠ none) (small : Suitable y.table) :
    let z := beginFold s A V h y
    ∃ a, (path s A (walk s A z.cert z.table V h 5) z.table V h).reply 200 = some a ∧
      Lift.keep y.table a := by
  obtain ⟨n,found⟩ := Option.ne_none_iff_exists'.mp ok
  simp only [preserved,beginFold,found,Option.getD_some]
  refine ⟨_,coefficient_selected s A y.cert y.table V h y.slots n,?_⟩
  unfold Lift.search Pages.find at found
  have accept := List.find?_some found
  have keep := of_decide_eq_true accept
  exact of_decide_eq_true keep small

variable (fixed : ∀ u g : Oracle Body, (∀ a : Key Body, a.rest.length < 200 → u a = g a) → x u = x g)

include fixed in
theorem initial_prior (g : Oracle Body)
    (eq : ∀ a : Key Body, a.rest.length < 200 → h a = g a) :
    initial s A V h (x h) = initial s A V g (x g) := by
  unfold initial
  rw [fixed h g eq,generated_prior s A _ _ V h g 200 eq]

include fixed in
theorem fold_prior (g : Oracle Body)
    (eq : ∀ a : Key Body, a.rest.length < 272 → h a = g a) :
    beginFold s A V h (x h) = beginFold s A V g (x g) := by
  have low : ∀ a : Key Body, a.rest.length < 200 → h a = g a :=
    fun a ha => eq a (by omega)
  have same : Lift.search (initial s A V h (x h)) h = Lift.search (initial s A V g (x g)) g := by
    rw [initial_prior s A V h x fixed g low]
    unfold Lift.search Pages.find
    apply congrArg (fun f => (List.finRange 4096).find? f)
    funext n
    rw [eq _ (by simp [Pages.key])]
  unfold beginFold
  rw [same,fixed h g low]

def started := beginFold s A V h (x h)

include fixed in
theorem coefficient_failure :
    mass {u | Lift.search (initial s A V u (x u)) u = none} < 1/2^43 :=
  Lift.exhausted (fun u => initial s A V u (x u)) (fun u => initial_prior s A V u x fixed)

attribute [local irreducible] Filtered.allowance Retry.bounded mass sourceRisk Last.small
attribute [local irreducible] Lift.search initial success

def searches : Prop :=
  let z := started s A V h x
  (Suitable z.table → ∃ a, (path s A (walk s A z.cert z.table V h 5) z.table V h).reply 200 =
    some a ∧ Lift.keep z.table a) ∧ ∀ i, success s A z.cert z.table V h i

set_option maxRecDepth 65536
private theorem combine {a b c : Set (Oracle Body)} {v w : ℝ}
    (sub : a ⊆ b ∪ c) (left : mass b < v) (right : mass c ≤ w) :
    mass a < v + w :=
  lt_of_le_of_lt ((mass_mono sub).trans (mass_or_le b c)) (add_lt_add_of_lt_of_le left right)

include fixed in
theorem search_failure (kept : Key20.Kept) (k l : Fin 4 → ℕ) :
    let z := fun u => started s A V u x
    mass {u | ¬searches s A V u x} <
      1/2^43 + ((∑ j : Fin 4, ((𝔼 u : Oracle Body,
        sourceRisk s A (input s A (z u).cert (z u).table V u j) (k j) (l j) j) +
        Filtered.allowance j)) +
        (mass {u | ¬Last.small (finalInput s A (z u).cert (z u).table V u)} + (7/8 : ℝ)^4096)) := by
  intro z
  have bound := joint s A V z (fun u => fold_prior s A V u x fixed) kept
  have subset : {u | ¬searches s A V u x} ⊆
      {u | Lift.search (initial s A V u (x u)) u = none} ∪
      {u | ¬∀ i, success s A (z u).cert (z u).table V u i} := by
    intro u miss
    by_cases fail : Lift.search (initial s A V u (x u)) u = none
    · exact .inl fail
    exact .inr fun ok => miss ⟨coefficient_hit s A V u (x u) fail,ok⟩
  have costs := Finset.sum_le_sum (s := Finset.univ) (fun j (_ : j ∈ (Finset.univ : Finset (Fin 4))) =>
    add_le_add (violation s A V z j (k j) (l j)) (le_refl (Filtered.allowance j)))
  have total := bound.trans (add_le_add costs (le_refl
    (mass {u | ¬Last.small (finalInput s A (z u).cert (z u).table V u)} + (7/8 : ℝ)^4096)))
  refine combine subset ?_ ?_
  · exact coefficient_failure s A V x fixed
  · exact total

end
end ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.packet
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.commit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.reveal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.finalTable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.expose
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.visible
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.letter
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.letter_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.index
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.page
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.page_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.render
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.stable
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.address
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.address_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.generate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.extends_prefix
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.consistent
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.finish
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.before_finish
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.certificate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.path
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.recorded
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.terminal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.generated_prior
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.rewind
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.site
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.sites
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.at_site
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.updated
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.localStage
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.stage_lt
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.earlier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.history
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.message
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.applyNonce
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.selected
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.eligible
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.step
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.step_ok
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.walk
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.earlier_reply
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.retained
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.reached
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.success
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.on_path
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.plan_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.step_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.walk_fixed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.trial
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.causal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.rejection
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.exhaustion
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.input
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.rejected
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.filtered_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.lastInput
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.last_search
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.last_live
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.answer
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.last_result
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.checked
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.finalInput
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.terminal_prior
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.terminal_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.joint
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.risk
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.sourceRisk
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.violation
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.packet_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.initial
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.beginFold
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.preserved
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.coefficient_hit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.initial_prior
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.fold_prior
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.started
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.coefficient_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.searches
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Ajtai.Repack.Online.search_failure
