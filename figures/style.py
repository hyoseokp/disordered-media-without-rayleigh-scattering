import os,matplotlib;HERE=os.path.dirname(os.path.abspath(__file__))+'/';DATA=HERE+'../data/'
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt,numpy as np
plt.rcParams.update({'font.size':8,'font.family':'Arial','mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold','axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.minor.width':.4,'ytick.minor.width':.4,'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.minor.size':1.5,'ytick.minor.size':1.5,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'pdf.fonttype':42,'savefig.facecolor':'white','text.color':'#191919','axes.labelcolor':'#191919','xtick.color':'#191919','ytick.color':'#191919','axes.edgecolor':'#191919','legend.frameon':False})
B,O,G,INK,GR,LG='#1f4fe0','#e3171f','#6f8ff2','#191919','#6e6e6e','#b4b4b4'
def panel(a,s,x=-.02,y=1.03,**k):a.text(x,y,s,transform=a.transAxes,va='bottom',ha='left',**k)
