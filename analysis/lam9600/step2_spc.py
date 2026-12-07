"""LAM 9600 2단계: 웨이퍼 요약값 + 관리도(SPC) + 불량 웨이퍼의 '흔적 변수' 지도.
실행: python step2_spc.py  (data/lam9600/machine_long.csv 필요)"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib import font_manager as fm
for f in ['Malgun Gothic','WenQuanYi Zen Hei','NanumGothic']:
    if any(f==x.name for x in fm.fontManager.ttflist): plt.rcParams['font.family']=f; break
plt.rcParams['axes.unicode_minus']=False
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).parent/'figures'
d=pd.read_csv(ROOT/'data/lam9600/machine_long.csv')
d=d[d.wafer_id!='l3125']                       # 기록 3줄뿐인 웨이퍼 제외
V=[c for c in d.columns[5:] if c not in('Time','Step Number')]
w=d.groupby(['wafer_id','group','fault_name','experiment','Step Number'])[V].mean().unstack('Step Number')
w.columns=[f'{v}@{int(s)}' for v,s in w.columns]; w=w.reset_index()
w['order']=w.wafer_id.str[3:].astype(int); w=w.sort_values(['experiment','order']).reset_index(drop=True)
cols=[c for c in w.columns if '@' in c]
cal=w[w.group=='calibration']
# (A) 전체 정상 웨이퍼로 한계 1세트  vs (B) 실험 회차별 한계
zA=(w[cols]-cal[cols].mean())/cal[cols].std()
zB=w[cols].copy()
for e,g in cal.groupby('experiment'):
    m=w.experiment==e; zB.loc[m]=(w.loc[m,cols]-g[cols].mean())/g[cols].std()
res={}
for k,z in [('A_전체한계',zA),('B_회차별한계',zB)]:
    out=(z.abs()>3).any(axis=1)
    res[k]=dict(불량검출=int(out[w.group=='test'].sum()),불량수=int((w.group=='test').sum()),
              정상오경보=int(out[w.group=='calibration'].sum()),정상수=int((w.group=='calibration').sum()))
print(pd.DataFrame(res).T)
w.to_csv(Path(__file__).parent/'wafer_summary.csv',index=False)

# 그림 1: Pressure(Step4) 관리도 — 회차 사이 계단 이동
BLUE,ORANGE,GRAY='#257de0','#f47230','#9c9c9c'
v='Pressure@4'; x=np.arange(len(w))
fig,ax=plt.subplots(figsize=(11,4.6),dpi=150)
n=w.group=='calibration'
ax.plot(x[n],w.loc[n,v],'o',ms=4,color=BLUE,label='정상 웨이퍼')
ax.plot(x[~n],w.loc[~n,v],'D',ms=6,color=ORANGE,mec='white',mew=1,label='불량 웨이퍼')
mu,sd=cal[v].mean(),cal[v].std()
ax.hlines([mu-3*sd,mu+3*sd],-1,len(w),colors=GRAY,lw=1.5,ls=':',label='전체 한계 ±3σ (회차 무시)')
for e,g in cal.groupby('experiment'):
    idx=x[(w.experiment==e).values]; m_,s_=g[v].mean(),g[v].std()
    ax.hlines([m_-3*s_,m_+3*s_],idx.min()-.5,idx.max()+.5,colors='#191919',lw=1.2,ls='--')
    ax.text(idx.mean(),ax.get_ylim()[1] if False else max(w[v].max(),mu+3*sd)+2,f'{e}회차',ha='center',color='#666')
ax.plot([],[],'--',color='#191919',lw=1.2,label='회차별 한계 ±3σ')
ax.set_ylim(min(w[v].min(),mu-3*sd)-5,max(w[v].max(),mu+3*sd)+8)
ax.set_xlabel('웨이퍼 순서 (회차 → 회차 안 번호)'); ax.set_ylabel('챔버 압력 (원시 단위, Step 4 평균)')
ax.set_title('압력 관리도: 회차가 바뀔 때 기준선이 계단처럼 이동',loc='left')
ax.legend(ncol=4,frameon=False,loc='upper left',bbox_to_anchor=(0,-0.16),fontsize=8)
for s in['top','right']: ax.spines[s].set_visible(False)
ax.grid(axis='y',color='#eee'); fig.tight_layout(); fig.savefig(OUT/'s2_pressure_chart.png'); plt.close(fig)

# 그림 2: 불량 웨이퍼 × 흔적 변수 |z| (회차별 한계 기준)
key=['TCP Top Pwr','TCP Tuner','TCP Load','Endpt A','RF Pwr','RF Load','Pressure','Vat Valve','Cl2 Flow','BCl3 Flow','He Press']
kc=[f'{k}@4' for k in key]
t=w[w.group=='test'].copy(); t['kind']=t.fault_name.str.split().str[0]
ordk={'TCP':0,'RF':1,'Pr':2,'Cl2':3,'BCl3':4,'He':5}; t=t.assign(o=t.kind.map(ordk)).sort_values(['o','fault_name'])
Z=zB.loc[t.index,kc].abs().clip(upper=20).values
fig,ax=plt.subplots(figsize=(9,7.5),dpi=150)
from matplotlib.colors import LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list('b',['#ffffff','#cce3fd','#84b9f3','#257de0','#0e3d7e'])
im=ax.imshow(Z,cmap=cm,vmin=0,vmax=20,aspect='auto')
ax.set_xticks(range(len(key)),key,rotation=40,ha='right'); ax.set_yticks(range(len(t)),[f'{a} ({b})' for a,b in zip(t.fault_name,t.wafer_id)])
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]):
        if Z[i,j]>3: ax.text(j,i,f'{Z[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if Z[i,j]>10 else '#191919')
for j,k in enumerate(key):
    pass
ax.set_title('불량 웨이퍼마다 어느 센서가 벗어났나 (|z|, Step 4, 3 이상만 숫자)',loc='left',fontsize=11)
cb=fig.colorbar(im,ax=ax,shrink=.6); cb.set_label('정상 대비 벗어난 정도 |z| (20 이상은 20)')
fig.tight_layout(); fig.savefig(OUT/'s2_fault_fingerprint.png'); plt.close(fig)
