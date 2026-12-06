import random
random.seed(3)
def fig1():
    W,H=960,250; o=[]
    def box(x,label,sub):
        o.append(f'<text x="{x+90}" y="214" text-anchor="middle" class="lab">{label}</text>')
        o.append(f'<text x="{x+90}" y="232" text-anchor="middle" class="sub">{sub}</text>')
    # A waveform
    x0=10; pts=[]
    import math
    for k in range(181):
        t=k/180; a=(0.35+0.65*abs(math.sin(t*7.3)))*math.sin(k*1.9)*(0.6+0.4*random.random())
        pts.append(f"{x0+k},{100+a*60:.1f}")
    o.append(f'<polyline points="{" ".join(pts)}" class="wave"/>')
    box(x0,"1. A recording","sound, all instruments mixed")
    # B chroma grid
    x0=260; rows=12; cols=24; cw=180/cols; ch=150/rows
    o.append(f'<rect x="{x0}" y="25" width="180" height="150" class="bg"/>')
    melody=[7,7,9,11,12-1,9,7,4,4,5,7,7,9,7,5,4,2,2,4,5,4,2,0,0]
    for c in range(cols):
        for r in range(rows):
            v=0
            if r==melody[c]: v=0.9
            elif abs(r-melody[c])==7 or r==(melody[c]+4)%12: v=0.3
            if v: o.append(f'<rect x="{x0+c*cw:.1f}" y="{25+(rows-1-r)*ch:.1f}" width="{cw-1:.1f}" height="{ch-1:.1f}" class="c" style="opacity:{v:.2f}"/>')
    o.append(f'<text x="{x0-6}" y="{25+ch*0.8:.1f}" text-anchor="end" class="tick">B</text><text x="{x0-6}" y="{25+150-ch*0.2:.1f}" text-anchor="end" class="tick">C</text>')
    box(x0,"2. Notes over time","12 pitch classes, 5 times a second")
    # C matrix with stripe
    x0=520; n=30; cw=150/n
    o.append(f'<rect x="{x0+15}" y="25" width="150" height="150" class="bg"/>')
    for r in range(n):
        for c in range(n):
            v=0
            d=c-r-6
            if abs(d)<=0 and 4<=r<=22: v=0.95
            elif abs(d)==1 and 4<=r<=22: v=0.35
            if abs(c-r+12)<=0 and 14<=r<=24: v=0.8
            if v: o.append(f'<rect x="{x0+15+c*cw:.1f}" y="{25+r*cw:.1f}" width="{cw:.2f}" height="{cw:.2f}" class="m" style="opacity:{v:.2f}"/>')
    box(x0,"3. Every moment vs every other","bright = similar phrase")
    # D map with lines
    x0=770
    o.append(f'<rect x="{x0+15}" y="25" width="150" height="150" class="frame"/>')
    for (a,b,c_,d,cl) in [(30,40,80,90,'same'),(95,30,135,70,'other'),(40,110,70,140,'same'),(110,100,150,140,'cue'),(60,55,85,80,'other'),(20,120,45,145,'other')]:
        o.append(f'<line x1="{x0+15+a}" y1="{25+b}" x2="{x0+15+c_}" y2="{25+d}" class="ln {cl}"/>')
    for k in (50,100):
        o.append(f'<line x1="{x0+15+k}" y1="25" x2="{x0+15+k}" y2="175" class="film"/><line x1="{x0+15}" y1="{25+k}" x2="{x0+165}" y2="{25+k}" class="film"/>')
    box(x0,"4. Lines on the map","each line = a returning passage")
    for xa in (205,465,720):
        o.append(f'<path d="M{xa} 100 h36" class="arrow"/><path d="M{xa+36} 100 l-7 -5 v10 z" class="arrowhead"/>')
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="The process: recording, notes over time, comparison of every moment, lines on the map">' + "".join(o) + "</svg>"

def fig3():
    W,H=960,270; o=[]
    def panel(x0,title,sub,lines,cls):
        o.append(f'<rect x="{x0}" y="20" width="180" height="180" class="bg"/>')
        n=24; cw=180/n
        for r in range(n):
            for c in range(n):
                v=0
                for (r0,r1,slope,off) in lines:
                    if r0<=r<=r1 and abs(c-(off+(r-r0)*slope))<0.6: v=0.95
                if v: o.append(f'<rect x="{x0+c*cw:.1f}" y="{20+r*cw:.1f}" width="{cw:.2f}" height="{cw:.2f}" class="m {cls}" style="opacity:{v:.2f}"/>')
        o.append(f'<text x="{x0+90}" y="226" text-anchor="middle" class="lab">{title}</text>')
        o.append(f'<text x="{x0+90}" y="244" text-anchor="middle" class="sub">{sub}</text>')
        o.append(f'<text x="{x0+90}" y="14" text-anchor="middle" class="tick">track B →</text>')
        o.append(f'<text x="{x0-6}" y="110" text-anchor="middle" class="tick" transform="rotate(-90 {x0-6} 110)">track A →</text>')
    panel(30,"Same tune, same speed","a line at 45°",[(4,20,1,3)],"")
    panel(275,"Same tune, faster in B","the line tilts",[(2,22,0.55,4)],"")
    panel(520,"Same tune, another key","found after moving B by semitones",[(5,19,1,6)],"oth")
    panel(765,"A phrase that repeats","parallel lines",[(3,10,1,2),(3,10,1,12),(13,20,1,2),(13,20,1,12)],"")
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="How returning melodies look in the similarity matrix">' + "".join(o) + "</svg>"
