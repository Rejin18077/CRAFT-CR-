"""Draw the implemented C3 graph with explicit stage and skip connectivity."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig,ax=plt.subplots(figsize=(20,10),dpi=150)
ax.set_xlim(0,22);ax.set_ylim(0,12);ax.axis('off');fig.patch.set_facecolor('white')
blue='#e4efff'; amber='#fff2d9'; purple='#f1e5fa'; teal='#def5ef'; gray='#f4f5f8'
def box(x,y,w,h,text,fc,edge='#475569',fontsize=10):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=0.14',facecolor=fc,edgecolor=edge,linewidth=1.2))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fontsize,color='#15263d',linespacing=1.25)
def arrow(a,b,color='#334155',style='-',width=1.35):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,linewidth=width,color=color,linestyle=style))
def path(points,color='#334155',style='-',width=1.35):
    xs,ys=zip(*points);ax.plot(xs[:-1],ys[:-1],color=color,linestyle=style,linewidth=width)
    arrow(points[-2],points[-1],color,style,width)
ax.text(11,11.55,'CRAFT-CR: proposed cloud-aware SAR–optical fusion',ha='center',fontsize=19,weight='bold',color='#12243b')
ax.text(11,11.05,'Implemented C3 architecture  •  C = 48 in the full configuration  •  Input: 256 × 256',ha='center',fontsize=10,color='#475569')
box(.2,8.45,1.8,.85,'Cloudy S2\n13 bands',blue,fontsize=10)
box(.2,3.65,1.8,.85,'Sentinel-1\nVV + VH',amber,fontsize=10)
box(2.4,8.45,1.6,.85,'Optical\nstem 3×3',blue,fontsize=10)
box(2.4,3.65,1.6,.85,'SAR\nstem 3×3',amber,fontsize=10)
arrow((2.0,8.875),(2.4,8.875));arrow((2.0,4.075),(2.4,4.075))
xs=[4.6,7.4,10.2]; channels=[48,96,192]; size=[256,128,64]
for i,(x,c,h) in enumerate(zip(xs,channels,size),1):
    box(x,8.3,2.1,1.15,f'Optical stage {i}\nATAM + GDFN\n{c} × {h} × {h}',blue,fontsize=9)
    box(x,3.5,2.1,1.15,f'SAR stage {i}\nResidual CNN\n{c} × {h} × {h}',amber,fontsize=9)
    box(x,5.9,2.1,.95,f'Fusion {i}\nF{i}, R{i}, G{i}',purple,fontsize=10)
    arrow((x+1.05,8.3),(x+1.05,6.85));arrow((x+1.05,4.65),(x+1.05,5.9))
    if i==1:
        arrow((4.,8.875),(x,8.875));arrow((4.,4.075),(x,4.075))
    else:
        arrow((xs[i-2]+2.1,8.875),(x,8.875));arrow((xs[i-2]+2.1,4.075),(x,4.075))
        ax.text(x-.35,9.1,'↓2',fontsize=9,ha='center');ax.text(x-.35,4.3,'↓2',fontsize=9,ha='center')
box(13.35,9.65,3.0,.85,'Visibility estimator M\n(from cloudy S2 only)',purple,fontsize=10)
path([(1.1,9.3),(1.1,10.075),(13.35,10.075)],'#7c3aed','--',1.1)
for x in xs:
    path([(14.8,9.65),(14.8,7.55),(x+1.05,7.55),(x+1.05,6.85)],'#9b65bf',':',.9)
box(13.4,5.55,2.55,1.65,'Decoder D2\nUpsample F3 + F2\nConcat → 1×1 reduce\nATAM + GDFN',teal,fontsize=9)
box(17.05,5.55,2.55,1.65,'Decoder D1\nUpsample D2 + F1\nConcat → 1×1 reduce\nATAM + GDFN',teal,fontsize=9)
arrow((12.3,6.375),(13.4,6.375));arrow((15.95,6.375),(17.05,6.375))
# The skip routes originate at fusion outputs, never at the independent encoders.
path([(7.4,6.0),(7.15,6.0),(7.15,2.65),(14.68,2.65),(14.68,5.55)],'#8052a7','--',1.3)
path([(4.6,6.0),(4.35,6.0),(4.35,2.05),(18.32,2.05),(18.32,5.55)],'#8052a7','--',1.3)
ax.text(11.4,2.78,'F2 skip',fontsize=9,color='#704492');ax.text(11.4,2.18,'F1 skip',fontsize=9,color='#704492')
box(20.0,5.75,1.8,1.25,'3×3 head\nΔ: 13 bands',teal,fontsize=10);arrow((19.6,6.375),(20.,6.375))
box(20.,8.4,1.8,.8,'Yraw = O + Δ',gray,fontsize=10)
arrow((20.9,7.0),(20.9,8.4));path([(1.1,9.3),(1.1,10.65),(20.9,10.65),(20.9,9.2)],'#334155','-',1.1)
box(19.9,3.45,2.0,1.1,'Optional M-based\npreservation',gray,fontsize=9)
path([(20.,8.8),(19.8,8.8),(19.8,4.1),(19.9,4.1)]);path([(16.35,10.075),(19.65,10.075),(19.65,3.8),(19.9,3.8)],'#9b65bf',':',.9);box(19.9,1.85,2.0,.8,'13-band output',blue,fontsize=10);arrow((20.9,3.45),(20.9,2.65))
ax.text(1,1.15,'Each gate:  R = σ(frel([O, S, M]))     G = σ(fgate([O, S, M, R]))     F = (1 − G)O + GS',fontsize=11,color='#4f3575')
ax.text(1,.58,'M and R are learned scores, not calibrated opacity or confidence. The preservation head is optional (off by default).',fontsize=9,color='#475569')
fig.tight_layout(pad=.3);fig.savefig('figures/craft_cr_architecture.png',dpi=180,bbox_inches='tight');fig.savefig('figures/craft_cr_architecture.svg',bbox_inches='tight')
