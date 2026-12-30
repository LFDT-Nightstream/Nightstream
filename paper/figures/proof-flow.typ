// Adapted from Figure 1 of Reference Architecture for Nightstream (November 2026).
// The original figure and the change to per-step routing are cited in DR-038.
#set page(width: 1000pt, height: 978pt, margin: 0pt, fill: white)
#set text(font: "New Computer Modern", size: 17pt, fill: rgb("141314"))
#set par(leading: 0.5em)
#let ink = rgb("303033")
#let stage = rgb("f4f4ff")
#let part = rgb("fff6ee")
#let check = rgb("effdef")
#let pen = 1.3pt + ink
#let dash = (paint: ink, thickness: 1.3pt, dash: (5pt, 4pt))
#let put(x, y, body) = place(top + left, dx: x * 1pt, dy: y * 1pt, body)
#let panel(x,y,w,h,fill: stage,stroke: pen) = put(x,y,rect(width:w*1pt,height:h*1pt,fill:fill,stroke:stroke,radius:5pt))
#let module(x,y,w,h) = panel(x,y,w,h,fill:part,stroke:dash)
#let label(x,y,w,body,sz:17) = put(x,y,block(width:w*1pt,align(center,text(size:sz*1pt,body))))
#let heading(x,y,w,body) = label(x,y,w,strong(body),sz:19)
#let line-to(x1,y1,x2,y2,stroke:pen) = put(x1,y1,line(end: ((x2 - x1)*1pt,(y2 - y1)*1pt),stroke:stroke))
#let tip(x,y,angle) = put(x,y,rotate(angle, origin:top+left,reflow:false,polygon(fill:ink, (0pt,0pt),(-13pt,-4.7pt),(-9pt,0pt),(-13pt,4.7pt))))
#let arrow(x1,y1,x2,y2,stroke:pen) = {
  let dx = if x2 == x1 {0} else if x2 > x1 {1} else {-1}
  let dy = if y2 == y1 {0} else if y2 > y1 {1} else {-1}
  line-to(x1,y1,x2 - 8*dx,y2 - 8*dy,stroke:stroke)
  tip(x2,y2,calc.atan2(x2 - x1,y2 - y1))
}

#panel(20,18,740,76)
#heading(20,32,740)[1\. Virtual machine execution]
#label(20,61,740)[Program $P$, initial state and memory $(s_0, M_0)$, state transitions and memory accesses]
#arrow(390,94,390,139)
#label(399,108,181)[Execution trace]

#panel(20,139,740,100)
#label(20,152,740,[*2. Joint step circuit* (memory model adapted from Nebula)],sz:19)
#label(20,181,740)[The circuit checks ROM reads and RAM accesses on the VM's own ports.]
#label(20,207,740)[Each step links the new state and RAM commitment to the execution history.]
#module(794,139,188,100)
#label(794,152,188,[*Waksman network*],sz:17.5)
#label(794,181,188)[Exact permutation]
#label(794,206,188)[of memory records]
#arrow(794,189,760,189,stroke:dash)
#arrow(390,239,390,285)
#label(400,253,195)[Step relation $F_"VM"$]

#panel(20,285,740,379)
#label(20,300,740,[*3. Incremental verification per lane* ($1 lt.eq n lt.eq 64$ steps)],sz:19)
#panel(39,331,702,44,fill:white,stroke:0.85pt + gray)
#label(39,345,702)[As in HyperNova, $F'$ checks the step relation $F_"VM"$ and any preceding fold.]
#arrow(134,375,134,418)
#label(143,387,30)[$F'$]
#module(38,418,192,100)
#heading(38,431,192)[Arithmetization]
#label(38,460,192)[Cyclo encodes CCS]
#label(38,485,192)[over $bb(F)_q$ in $R_q$]
#module(293,418,192,100)
#heading(293,431,192)[Sum-check]
#label(293,460,192)[Constraints, range]
#label(293,485,192)[and running claim]
#module(548,418,194,100)
#heading(548,431,194)[ProtogaLattice]
#label(548,460,194)[Fold the first $n-1$]
#label(548,485,194)[steps into $U_n$]
#arrow(230,473,293,473)
#label(231,447,61)[$R_q$]
#arrow(485,473,548,473)
#label(485,447,63)[claim]
#module(38,562,330,85)
#heading(38,571,330)[Poseidon2]
#label(38,596,330)[State and memory digests,]
#label(38,619,330)[Fiat-Shamir challenges]
#module(411,562,331,85)
#heading(411,571,331)[Ajtai commitments]
#label(411,596,331)[Witness $w mapsto A w$, rank 17]
#label(411,619,331)[$R_q = bb(F)_q [X] \/ (X^64 + 1)$]
#for x in (134,344,434,645) { arrow(x,562,x,518,stroke:dash) }
#arrow(390,664,390,714)
#label(404,680,265)[Running claim $U_n$ if $n > 1$]
#line-to(741,353,888,353)
#line-to(888,353,888,766)
#arrow(888,766,760,766)
#put(781,443,rect(width:210pt,height:118pt,fill:white,stroke:none))
#heading(778,451,218)[Last step per lane]
#label(778,483,218)[For $n = 1$, the prover]
#label(778,507,218)[skips folding and]
#label(778,531,218)[compresses directly.]

#panel(20,714,740,98)
#heading(20,727,740)[4\. Joint compression]
#label(20,756,740)[The prover combines the last steps and running claims across lanes.]
#label(20,782,740)[Akita polynomial commitments let the verifier check them in one proof.]
#arrow(390,812,390,862)
#label(400,830,244)[Proof $pi$ and public claims]
#panel(20,862,740,92,fill:check)
#heading(20,875,740)[5\. Verification]
#label(20,903,740)[The verifier reconstructs the history of each lane from its starting states,]
#label(20,927,740)[step counts, final states and RAM commitments, then checks $pi$.]
#module(794,862,188,92)
#heading(794,875,188)[Trusted inputs]
#label(794,904,188)[Keys, initial states]
#label(794,928,188)[and initial RAM]
#arrow(794,908,760,908,stroke:dash)
