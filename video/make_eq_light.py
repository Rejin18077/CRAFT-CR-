import sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"]="cm"; out=sys.argv[1]
g=lambda x:r"\sigma\left(\mathrm{Conv}_{1}\left(\mathrm{GELU}\left(\mathrm{Conv}_{3}("+x+r")\right)\right)\right)"
eqs={"low":r"O_i^{\,\mathrm{low}}=\frac{\phi(Q_i)\;\sum_{j\leq i}\phi(K_j)^{\top}V_j}{\phi(Q_i)\;\sum_{j\leq i}\phi(K_j)^{\top}}",
"up":r"O_i^{\,\mathrm{up}}=\frac{\phi(Q_i)\;\sum_{j\geq i}\phi(K_j)^{\top}V_j}{\phi(Q_i)\;\sum_{j\geq i}\phi(K_j)^{\top}}",
"phi":r"\phi(x)=\mathrm{ELU}(x)+1","fsgm":r"\hat{X}=\mathrm{FSGM}(X)\,\odot\,\mathrm{Proj}\left([\,H_1,\ldots,H_s\,]\right)",
"loss":r"\mathcal{L}=\frac{\sum\,V\,|\,\hat{Y}-Y\,|}{\sum\,V}","res":r"\hat{Y}=X+\mathrm{correction}",
"m":"M="+g("X"),"proj":r"\tilde{o}_l=\mathrm{Conv}_{1}(O_l)\qquad\tilde{s}_l=\mathrm{Conv}_{1}(S_l)",
"g":"G_l="+g(r"[\,\tilde{o}_l,\,\tilde{s}_l,\,M_l\,]"),"f":r"F_l=(1-G_l)\odot\tilde{o}_l\;+\;G_l\odot\tilde{s}_l",
"b":r"F=\mathrm{Conv}_1([\,O,\,S\,])","c1":r"G=g([\,\tilde{o},\,\tilde{s}\,])","c2":r"G=g([\,\tilde{o},\,\tilde{s},\,M\,])","c3":r"G=g([\,\tilde{o},\,\tilde{s},\,M,\,R\,])"}
for n,t in eqs.items():
    f=plt.figure(figsize=(.1,.1)); f.text(0,0,"$"+t+"$",fontsize=30,color="#EAF2F7"); f.savefig(f"{out}/eq_{n}.png",dpi=200,transparent=True,bbox_inches="tight",pad_inches=.06); plt.close(f)
print(len(eqs),"equations")
