"""
Figure 3.1 of the thesis (two-stage + DSAC flowchart, English labels). Drawn as hand-written SVG, no library needed.

    # from the SAC-ALNS folder
    python -m Visualize.thesis_flowchart                  # write to Report/thesis_draft/figures
    python -m Visualize.thesis_flowchart --out <folder>

Always writes fig31.svg. fig31.png (2,400 px wide) is only written when cairosvg or rsvg-convert is available; otherwise
open fig31.svg in a browser / Inkscape to export it, or insert the SVG directly into Word.
"""
import argparse
import os
import shutil
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Visualize.common import thesis_dir      # noqa: E402

W,H=1320,1540
o=[]
def A(s): o.append(s)
A(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Liberation Sans, Arial, sans-serif" font-size="15">')
A('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#333"/></marker>'
  '<marker id="b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="#A06A00"/></marker></defs>')
A(f'<rect width="{W}" height="{H}" fill="#fff"/>')
def tx(cx,cy,lines,size=15,fill="#111",anchor="middle",weight="normal"):
    n=len(lines); y0=cy-(n-1)*size*0.6
    for i,l in enumerate(lines):
        A(f'<text x="{cx}" y="{y0+i*size*1.2+size*0.35:.1f}" text-anchor="{anchor}" font-size="{size}" fill="{fill}" font-weight="{weight}">{l}</text>')
def box(x,y,w,h,lines,fill,stroke="#333",r=12):
    A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'); tx(x+w/2,y+h/2,lines)
def cyl(x,y,w,h,lines,fill,stroke="#333"):
    e=9
    A(f'<path d="M{x},{y+e} v{h-2*e} a{w/2},{e} 0 0 0 {w},0 v{-(h-2*e)} a{w/2},{e} 0 0 0 {-w},0 a{w/2},{e} 0 0 1 {w},0" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
    tx(x+w/2,y+h/2+4,lines)
def dia(cx,cy,w,h,lines,fill="#FBE3E0"):
    A(f'<path d="M{cx-w/2},{cy} L{cx},{cy-h/2} L{cx+w/2},{cy} L{cx},{cy+h/2} z" fill="{fill}" stroke="#333" stroke-width="1.4"/>'); tx(cx,cy,lines,14)
def oval(cx,cy,w,h,lines):
    A(f'<ellipse cx="{cx}" cy="{cy}" rx="{w/2}" ry="{h/2}" fill="#EEE" stroke="#333" stroke-width="1.4"/>'); tx(cx,cy,lines)
def cont(x,y,w,h,label,col="#777",fc="#333"):
    A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="none" stroke="{col}" stroke-width="1.5" stroke-dasharray="7 5"/>')
    A(f'<text x="{x+14}" y="{y+22}" font-size="15" font-weight="bold" fill="{fc}">{label}</text>')
def arrow(pts,dash=False,lab=None,lpos=None,train=False,la="start"):
    c="#A06A00" if train else "#333"; m="b" if train else "a"
    d="M"+" L".join(f"{x},{y}" for x,y in pts)
    ds=' stroke-dasharray="7 5"' if dash else ""
    A(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.5"{ds} marker-end="url(#{m})"/>')
    if lab:
        x,y=lpos; 
        for i,l in enumerate(lab if isinstance(lab,list) else [lab]):
            A(f'<text x="{x}" y="{y+i*16}" font-size="13" fill="{c}" text-anchor="{la}">{l}</text>')
BL,GR,OR,RD,BD="#E3F0FA","#DDEFD9","#FFF3D6","#FBE3E0","#C9DFF5"
# stage 1
oval(118,85,226,76,["Start: one day's instance","(nodes, windows,","16 m³ vehicles)"])
cont(250,20,1050,130,"STAGE 1 — fleet reduction (once per instance, identical for every method)")
box(270,60,210,64,["Clarke–Wright","initial solution"],BL)
box(520,60,330,64,["Roulette ALNS moves the least-loaded","route into a request bank; min. F₁"],BL)
cyl(900,56,230,74,["Stage-1 solution S₀","with N* routes (cached)"],GR)
arrow([(220,85),(270,92)]); arrow([(480,92),(520,92)]); arrow([(850,92),(900,92)])
# stage 2
cont(20,180,880,1250,"STAGE 2 — cost reduction with at most N* routes (one pass of the loop = one MDP step)")
arrow([(1015,130),(1015,165),(800,165),(800,180)]); tx(1030,160,["S₀ starts the loop"],13,anchor="start")
box(50,225,320,70,["Search statistics φₜ","(30 values: progress, temperature,","cost gap, history, operator use)"],BL)
box(520,225,320,56,["Sparse graph of the incumbent Sₜ","(20 node, 9 edge features)"],BL)
box(520,320,320,56,["GAT encoder → zₜ (128)","frozen  |  end-to-end"],BD)
cyl(180,430,540,64,["Observation sₜ","φₜ (standalone, 30)   or   [ẑₜ, φₜ] (158)"],GR)
box(130,545,630,70,["DSAC policy π(a | sₜ) with action mask","aₜ = (destroy d, repair r, degree k): 72 actions"],BD)
box(50,665,360,60,["Destroy: remove min(n, ⌈ρₖn⌉, 100) nodes","from a copy of Sₜ"],OR)
box(470,665,400,60,["Repair: reinsert the removed nodes","(insertion cost includes split penalty)"],OR)
dia(670,820,210,90,["Complete and","feasible within N*?"])
box(270,795,230,50,["Failed iteration:","Sₜ₊₁ = Sₜ, penalty in reward"],RD)
dia(670,945,250,100,["SA acceptance:","better, or with prob.","exp(−ΔF / T)?"])
cyl(440,1050,400,66,["Incumbent Sₜ₊₁","(candidate if accepted, else Sₜ)"],GR)
box(440,1165,400,60,["Reward Rₜ; update best solution;","cool temperature once"],OR)
dia(640,1320,220,90,["Budget","reached?"])
oval(640,1490,260,56,["Return the best solution found"])
arrow([(210,295),(210,430)]); arrow([(680,376),(680,430)]); arrow([(680,281),(680,320)])
arrow([(450,494),(450,545)]); arrow([(220,615),(220,665)])
arrow([(410,695),(470,695)]); arrow([(670,725),(670,775)])
arrow([(565,820),(500,820)],lab="no",lpos=(532,812),la="middle")
arrow([(670,865),(670,895)],lab="yes",lpos=(680,885))
arrow([(670,995),(670,1050)],lab="accept",lpos=(680,1030))
arrow([(545,945),(490,945),(490,1050)],lab="reject",lpos=(484,1012),la="end")
arrow([(385,845),(385,1090),(440,1090)])
arrow([(640,1116),(640,1165)]); arrow([(640,1225),(640,1275)])
arrow([(640,1365),(640,1462)],lab="yes",lpos=(650,1420))
arrow([(530,1320),(35,1320),(35,260),(50,260)],lab=["no: next iteration"],lpos=(45,1300))
# training
cont(950,500,340,770,"TRAINING ONLY",col="#A06A00",fc="#7A5500")
box(970,540,300,110,["DSAC update after every step","(once 2,000 random warm-up","steps are done): two critics,","policy, temperature α"],"#FFF9E5","#A06A00")
cyl(990,1170,260,66,["Replay buffer","(100,000 transitions)"],"#FFF9E5","#A06A00")
arrow([(840,1200),(990,1200)],dash=True,train=True,lab=["(sₜ, aₜ, Rₜ, sₜ₊₁)"],lpos=(892,1246),la="end")
arrow([(1120,1170),(1120,650)],dash=True,train=True,lab=["sampled","mini-batches"],lpos=(1132,900))
arrow([(970,590),(760,580)],dash=True,train=True,lab=["new policy weights"],lpos=(865,570),la="middle")
arrow([(1200,540),(1200,348),(840,348)],dash=True,train=True,lab=["end-to-end only: critic","gradient updates the encoder"],lpos=(1195,300),la="end")
A('</svg>')


def to_png(svg, png, width=2400):
    try:
        import cairosvg
        cairosvg.svg2png(url=svg, write_to=png, output_width=width)
        return True
    except (ImportError, OSError):
        pass
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-w", str(width), svg, "-o", png], check=True)
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="default Report/thesis_draft/figures")
    out = ap.parse_args().out or thesis_dir()
    os.makedirs(out, exist_ok=True)
    svg, png = os.path.join(out, "fig31.svg"), os.path.join(out, "fig31.png")
    with open(svg, "w", encoding="utf-8") as f:
        f.write("\n".join(o))
    print("saved", svg)
    print("saved " + png if to_png(svg, png) else "fig31.png not updated (cairosvg / rsvg-convert not available)")


if __name__ == "__main__":
    main()
