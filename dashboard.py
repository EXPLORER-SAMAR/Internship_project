"""
HealthGuard Analytics Pvt. Ltd.
COVID-19 Early Case Trend Analysis & Recovery Insights — Streamlit Dashboard
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="HealthGuard — COVID-19", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")

# ── Theme Toggle (session state) ────────────────────────────
if 'theme' not in st.session_state:
    st.session_state.theme = 'dark'

# ── Theme Colors ────────────────────────────────────────────
def get_theme():
    if st.session_state.theme == 'dark':
        return dict(bg="#000000", card="#111111", card_border="#1e1e1e", text="#f4f4f5",
                    muted="#71717a", accent="#a78bfa", accent2="#f472b6", chart_bg="#0a0a0a",
                    chart_spine="#27272a", chart_text="#a1a1aa", green="#34d399", red="#f87171",
                    blue="#60a5fa", yellow="#fbbf24", purple="#a78bfa")
    return dict(bg="#f9fafb", card="#ffffff", card_border="#e5e7eb", text="#111827",
                muted="#6b7280", accent="#7c3aed", accent2="#db2777", chart_bg="#ffffff",
                chart_spine="#d1d5db", chart_text="#374151", green="#059669", red="#dc2626",
                blue="#2563eb", yellow="#d97706", purple="#7c3aed")

T = get_theme()

# ── CSS ─────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
*{{font-family:'Inter',sans-serif;}}

.stApp{{background:{T['bg']};}}
[data-testid="collapsedControl"]{{display:none;}}
#MainMenu,footer,header{{visibility:hidden;}}

/* Force text colors */
.stApp p,.stApp span,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4{{color:{T['text']} !important;}}

/* Top bar */
.topbar{{display:flex;align-items:center;justify-content:space-between;padding:1rem 0;margin-bottom:0.5rem;}}
.topbar-brand{{display:flex;align-items:center;gap:12px;}}
.topbar-logo{{width:38px;height:38px;background:linear-gradient(135deg,{T['accent']},{T['accent2']});border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:18px;}}
.topbar-name{{font-size:1.1rem;font-weight:700;color:{T['text']};}}
.topbar-tag{{font-size:0.7rem;color:{T['muted']};text-transform:uppercase;letter-spacing:1.5px;}}

/* Section */
.sec{{font-size:0.7rem;font-weight:700;color:{T['muted']};text-transform:uppercase;letter-spacing:2px;margin:2rem 0 0.8rem;}}

/* Stat cards */
.stat-row{{display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin:1rem 0;}}
.stat{{background:{T['card']};border:1px solid {T['card_border']};border-radius:14px;padding:1.3rem 1rem;text-align:center;transition:transform .15s;}}
.stat:hover{{transform:translateY(-2px);}}
.stat-val{{font-size:1.8rem;font-weight:800;line-height:1.1;}}
.stat-lbl{{font-size:0.7rem;color:{T['muted']};text-transform:uppercase;letter-spacing:1px;margin-top:6px;}}
.stat-sub{{font-size:0.75rem;margin-top:4px;}}
.c-green{{color:{T['green']} !important;}} .c-red{{color:{T['red']} !important;}}
.c-blue{{color:{T['blue']} !important;}} .c-yellow{{color:{T['yellow']} !important;}}
.c-purple{{color:{T['purple']} !important;}} .c-text{{color:{T['text']} !important;}}

/* Chart wrapper */
.chart-box{{background:{T['card']};border:1px solid {T['card_border']};border-radius:14px;padding:1.2rem;margin-bottom:1rem;}}
.chart-title{{font-size:0.95rem;font-weight:700;color:{T['text']};margin-bottom:0.8rem;}}

/* Filter bar */
.filter-bar{{background:{T['card']};border:1px solid {T['card_border']};border-radius:14px;padding:1rem 1.5rem;margin:1rem 0;}}
</style>
""", unsafe_allow_html=True)

# ── Data ────────────────────────────────────────────────────
@st.cache_data
def load_data(file=None):
    if file:
        df = pd.read_csv(file)
    else:
        try: df = pd.read_csv('covid19_patient_data.csv')
        except FileNotFoundError: return None
    for c in ['sex','infection_reason','group','region','country']:
        if c in df.columns: df[c]=df[c].fillna('unknown')
    for c in ['birth_year','contact_number','infection_order']:
        if c in df.columns: df[c]=pd.to_numeric(df[c],errors='coerce'); df[c]=df[c].fillna(df[c].median())
    for c in ['confirmed_date','released_date','deceased_date']:
        if c in df.columns: df[c]=pd.to_datetime(df[c],errors='coerce')
    df['age']=2020-df['birth_year']
    df['recovery_days']=(df['released_date']-df['confirmed_date']).dt.days
    df['age_group']=pd.cut(df['age'],bins=[0,20,40,60,80,120],labels=['0-20','21-40','41-60','61-80','80+'])
    return df

# ── Top Bar ─────────────────────────────────────────────────
t1, t2, t3 = st.columns([6, 2, 1])
with t1:
    st.markdown(f"""
    <div class="topbar-brand">
        <div class="topbar-logo">🛡️</div>
        <div><div class="topbar-name">HealthGuard Analytics</div>
        <div class="topbar-tag">COVID-19 Case Trend Analysis</div></div>
    </div>""", unsafe_allow_html=True)
with t2:
    uploaded = st.file_uploader("", type=['csv'], label_visibility="collapsed")
with t3:
    if st.button("🌙" if st.session_state.theme=='light' else "☀️", help="Toggle theme"):
        st.session_state.theme = 'light' if st.session_state.theme=='dark' else 'dark'
        st.rerun()

df = load_data(uploaded)
if df is None:
    st.error("⚠️ No dataset found. Upload a CSV or place `covid19_patient_data.csv` in the project folder.")
    st.stop()

# ── Filters ─────────────────────────────────────────────────
st.markdown('<div class="sec">FILTERS</div>', unsafe_allow_html=True)

# Row 1: Region, Gender, State, Country
fr1_1, fr1_2, fr1_3, fr1_4 = st.columns(4)
regions = ['All'] + sorted([r for r in df['region'].unique() if r!='unknown'])
sel_region = fr1_1.selectbox("Region", regions)
genders = ['All'] + sorted([g for g in df['sex'].unique() if g!='unknown'])
sel_gender = fr1_2.selectbox("Gender", genders)
states_list = ['All'] + sorted(df['state'].unique().tolist())
sel_state = fr1_3.selectbox("State", states_list)
countries = ['All'] + sorted([c for c in df['country'].unique() if c!='unknown'])
sel_country = fr1_4.selectbox("Country", countries)

# Row 2: Age Group, Infection Reason, Date Range
fr2_1, fr2_2, fr2_3, fr2_4 = st.columns(4)
age_groups = ['All'] + ['0-20','21-40','41-60','61-80','80+']
sel_age_group = fr2_1.selectbox("Age Group", age_groups)
reasons_list = ['All'] + sorted([r for r in df['infection_reason'].unique() if r!='unknown'])
sel_reason = fr2_2.selectbox("Infection Reason", reasons_list)
min_date = df['confirmed_date'].min().date()
max_date = df['confirmed_date'].max().date()
sel_date_start = fr2_3.date_input("From Date", min_date, min_value=min_date, max_value=max_date)
sel_date_end = fr2_4.date_input("To Date", max_date, min_value=min_date, max_value=max_date)

# Apply all filters
fdf = df.copy()
if sel_region!='All': fdf=fdf[fdf['region']==sel_region]
if sel_gender!='All': fdf=fdf[fdf['sex']==sel_gender]
if sel_state!='All': fdf=fdf[fdf['state']==sel_state]
if sel_country!='All': fdf=fdf[fdf['country']==sel_country]
if sel_age_group!='All': fdf=fdf[fdf['age_group']==sel_age_group]
if sel_reason!='All': fdf=fdf[fdf['infection_reason']==sel_reason]
fdf = fdf[(fdf['confirmed_date'].dt.date>=sel_date_start)&(fdf['confirmed_date'].dt.date<=sel_date_end)]

st.markdown(f"<span style='color:{T['muted']};font-size:0.85rem;'>Showing <b style=\"color:{T['text']}\">{len(fdf):,}</b> of {len(df):,} records</span>", unsafe_allow_html=True)

# ── KPI Stats ───────────────────────────────────────────────
released=(fdf['state']=='released').sum()
deceased=(fdf['state']=='deceased').sum()
isolated=(fdf['state']=='isolated').sum()
rec=fdf[(fdf['state']=='released')&(fdf['recovery_days']>0)]
avg_r=rec['recovery_days'].mean() if len(rec)>0 else 0

st.markdown(f"""
<div class="stat-row">
    <div class="stat"><div class="stat-val c-purple">{len(fdf):,}</div><div class="stat-lbl">Total Cases</div><div class="stat-sub c-purple">{len(fdf)/max(len(df),1)*100:.0f}% of data</div></div>
    <div class="stat"><div class="stat-val c-green">{released:,}</div><div class="stat-lbl">Released</div><div class="stat-sub c-green">{released/max(len(fdf),1)*100:.1f}%</div></div>
    <div class="stat"><div class="stat-val c-blue">{isolated:,}</div><div class="stat-lbl">Isolated</div><div class="stat-sub c-blue">{isolated/max(len(fdf),1)*100:.1f}%</div></div>
    <div class="stat"><div class="stat-val c-red">{deceased:,}</div><div class="stat-lbl">Deceased</div><div class="stat-sub c-red">{deceased/max(len(fdf),1)*100:.1f}%</div></div>
    <div class="stat"><div class="stat-val c-yellow">{avg_r:.1f}</div><div class="stat-lbl">Avg Recovery (days)</div><div class="stat-sub c-yellow">{"Median: "+str(int(rec['recovery_days'].median())) if len(rec)>0 else "N/A"}</div></div>
</div>""", unsafe_allow_html=True)

# ── Chart helper ────────────────────────────────────────────
def make_fig(w=7, h=3.8):
    fig, ax = plt.subplots(figsize=(w,h), facecolor=T['chart_bg'])
    ax.set_facecolor(T['chart_bg'])
    ax.tick_params(colors=T['chart_text'], labelsize=9)
    ax.xaxis.label.set_color(T['chart_text']); ax.yaxis.label.set_color(T['chart_text'])
    ax.title.set_color(T['text'])
    for s in ax.spines.values(): s.set_color(T['chart_spine'])
    return fig, ax

def show_chart(title, fig):
    st.markdown(f'<div class="chart-box"><div class="chart-title">{title}</div></div>', unsafe_allow_html=True)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ── Tabs ────────────────────────────────────────────────────
st.markdown('<div class="sec">ANALYTICS</div>', unsafe_allow_html=True)
tab1,tab2,tab3,tab4,tab5 = st.tabs(["📊 Overview","🏥 Recovery","🔗 Correlations","🤖 ML Model","📋 Data"])

# ─── TAB 1 ──────────────────────────────────────────────────
with tab1:
    c1,c2=st.columns(2)
    with c1:
        fig,ax=make_fig()
        gc=fdf['sex'].value_counts()
        bars=ax.bar(gc.index,gc.values,color=[T['purple'],T['accent2'],T['green'],T['yellow']][:len(gc)],width=0.45,edgecolor='none')
        for b in bars: ax.text(b.get_x()+b.get_width()/2,b.get_height()+max(gc.values)*0.02,int(b.get_height()),ha='center',color=T['text'],fontsize=10,fontweight='bold')
        ax.set_ylabel('Count',fontsize=9); ax.set_title('Gender Distribution',fontsize=12,fontweight='bold')
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c2:
        fig,ax=make_fig()
        va=fdf[fdf['age']>0]['age']
        ax.hist(va.dropna(),bins=20,color=T['purple'],edgecolor=T['chart_bg'],alpha=0.9)
        ax.axvline(va.mean(),color=T['accent2'],ls='--',lw=2,label=f"Mean: {va.mean():.1f}")
        ax.set_xlabel('Age',fontsize=9);ax.set_ylabel('Frequency',fontsize=9)
        ax.set_title('Age Distribution',fontsize=12,fontweight='bold')
        ax.legend(facecolor=T['chart_bg'],edgecolor=T['chart_spine'],labelcolor=T['text'],fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    c3,c4=st.columns(2)
    with c3:
        fig,ax=make_fig()
        kr=fdf[fdf['region']!='unknown']
        if len(kr)>0:
            tr=kr['region'].value_counts().head(8)
            colors_r=sns.color_palette('cool',len(tr))
            ax.barh(tr.index[::-1],tr.values[::-1],color=colors_r,height=0.5,edgecolor='none')
        ax.set_xlabel('Cases',fontsize=9);ax.set_title('Top Regions',fontsize=12,fontweight='bold')
        plt.tight_layout(); st.pyplot(fig); plt.close()
    with c4:
        fig,ax=make_fig()
        sc=fdf['state'].value_counts()
        # Explode small slices to avoid label overlap
        explode = [0.05 if v/sc.sum() < 0.05 else 0 for v in sc.values]
        wedges, texts, autotexts = ax.pie(
            sc.values, labels=None, autopct='%1.1f%%',
            colors=[T['blue'],T['green'],T['red']][:len(sc)],
            startangle=140, explode=explode,
            wedgeprops={'edgecolor':T['chart_bg'],'linewidth':2},
            textprops={'color':T['text'],'fontweight':'bold','fontsize':10},
            pctdistance=0.75
        )
        # Hide % text for very small slices (< 2%)
        for i, at in enumerate(autotexts):
            if sc.values[i]/sc.sum() < 0.02:
                at.set_text('')
        # Use legend instead of inline labels
        ax.legend(wedges, [f"{name} ({val:,})" for name, val in zip(sc.index, sc.values)],
                  loc='lower left', fontsize=8, facecolor=T['chart_bg'],
                  edgecolor=T['chart_spine'], labelcolor=T['text'])
        ax.set_title('State Distribution',fontsize=12,fontweight='bold')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # Infection reasons
    fig,ax=make_fig(12,3.5)
    kr2=fdf[fdf['infection_reason']!='unknown']
    if len(kr2)>0:
        reasons=kr2['infection_reason'].value_counts()
        ax.bar(reasons.index,reasons.values,color=sns.color_palette('cool',len(reasons)),edgecolor='none')
        ax.set_ylabel('Count',fontsize=9); ax.set_title('Infection Reasons',fontsize=12,fontweight='bold')
        plt.xticks(rotation=25,ha='right',fontsize=8,color=T['chart_text'])
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ─── TAB 2 ──────────────────────────────────────────────────
with tab2:
    if len(rec)==0:
        st.warning("No recovery data for current filters.")
    else:
        st.markdown(f"""
        <div class="stat-row" style="grid-template-columns:repeat(3,1fr);">
            <div class="stat"><div class="stat-val c-green">{rec['recovery_days'].min():.0f} days</div><div class="stat-lbl">Fastest</div></div>
            <div class="stat"><div class="stat-val c-purple">{avg_r:.1f} days</div><div class="stat-lbl">Average</div></div>
            <div class="stat"><div class="stat-val c-red">{rec['recovery_days'].max():.0f} days</div><div class="stat-lbl">Slowest</div></div>
        </div>""", unsafe_allow_html=True)

        c1,c2=st.columns(2)
        with c1:
            fig,ax=make_fig()
            sns.barplot(data=rec,x='sex',y='recovery_days',ax=ax,palette=[T['purple'],T['accent2'],T['green']],errorbar=None)
            ax.set_ylabel('Avg Days',fontsize=9);ax.set_title('Recovery by Gender',fontsize=12,fontweight='bold')
            plt.tight_layout(); st.pyplot(fig); plt.close()
        with c2:
            fig,ax=make_fig()
            sns.barplot(data=rec,x='age_group',y='recovery_days',ax=ax,palette='cool',errorbar=None)
            ax.set_ylabel('Avg Days',fontsize=9);ax.set_title('Recovery by Age Group',fontsize=12,fontweight='bold')
            plt.tight_layout(); st.pyplot(fig); plt.close()

        fig,ax=make_fig(12,3.5)
        trend=rec.set_index('released_date').resample('W')['id'].count()
        ax.plot(trend.index,trend.values,marker='o',color=T['green'],lw=2,markersize=5)
        ax.fill_between(trend.index,trend.values,alpha=0.08,color=T['green'])
        ax.set_ylabel('Recoveries',fontsize=9);ax.set_title('Weekly Recovery Trend',fontsize=12,fontweight='bold')
        plt.xticks(rotation=45,fontsize=8,color=T['chart_text'])
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ─── TAB 3 ──────────────────────────────────────────────────
with tab3:
    cols_c=['age','contact_number','infection_order','recovery_days']
    cdf=fdf[cols_c].dropna()
    if len(cdf)<5:
        cols_c=['age','contact_number','infection_order']; cdf=fdf[cols_c].dropna()
    if len(cdf)>=5:
        cm=cdf.corr()
        fig,ax=make_fig(7,5)
        hm_txt='#fff' if st.session_state.theme=='dark' else '#000'
        sns.heatmap(cm,annot=True,fmt='.3f',cmap='cool',center=0,linewidths=1,ax=ax,square=True,
                    annot_kws={'color':hm_txt,'fontweight':'bold','fontsize':10},cbar_kws={'shrink':0.8})
        ax.tick_params(colors=T['chart_text']);ax.set_title('Correlation Heatmap',fontsize=12,fontweight='bold')
        plt.tight_layout(); st.pyplot(fig); plt.close()
        if 'recovery_days' in cm.columns:
            for f in ['age','contact_number','infection_order']:
                if f in cm.index:
                    r=cm.loc[f,'recovery_days']
                    strength='Strong' if abs(r)>0.5 else 'Moderate' if abs(r)>0.3 else 'Weak'
                    st.markdown(f"- **{f}** ↔ recovery_days: `{r:.3f}` ({strength} {'positive' if r>0 else 'negative'})")
    else:
        st.warning("Not enough data for correlation.")

# ─── TAB 4 ──────────────────────────────────────────────────
with tab4:
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score, mean_absolute_error
        feats=['age','contact_number','infection_order']
        ml=fdf[feats+['recovery_days']].dropna(); ml=ml[ml['recovery_days']>0]
        if len(ml)<10:
            st.warning(f"Only {len(ml)} samples — need ≥10.")
        else:
            X,y=ml[feats],ml['recovery_days']
            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42)
            model=LinearRegression().fit(Xtr,ytr); yp=model.predict(Xte)
            r2,mae=r2_score(yte,yp),mean_absolute_error(yte,yp)

            st.markdown(f"""
            <div class="stat-row" style="grid-template-columns:repeat(3,1fr);">
                <div class="stat"><div class="stat-val c-blue">{r2:.4f}</div><div class="stat-lbl">R² Score</div></div>
                <div class="stat"><div class="stat-val c-yellow">{mae:.2f} d</div><div class="stat-lbl">Mean Abs Error</div></div>
                <div class="stat"><div class="stat-val c-green">{len(Xtr)}</div><div class="stat-lbl">Train Samples</div></div>
            </div>""", unsafe_allow_html=True)

            c1,c2=st.columns(2)
            with c1:
                fig,ax=make_fig()
                ax.scatter(yte,yp,alpha=0.7,color=T['purple'],edgecolors=T['chart_bg'],s=55)
                lims=[min(yte.min(),yp.min())-2,max(yte.max(),yp.max())+2]
                ax.plot(lims,lims,'--',color=T['red'],lw=2)
                ax.set_xlabel('Actual',fontsize=9);ax.set_ylabel('Predicted',fontsize=9)
                ax.set_title(f'Actual vs Predicted (R²={r2:.3f})',fontsize=12,fontweight='bold')
                plt.tight_layout(); st.pyplot(fig); plt.close()
            with c2:
                fig,ax=make_fig()
                ax.hist(yte-yp,bins=15,color=T['accent2'],edgecolor=T['chart_bg'],alpha=0.85)
                ax.axvline(0,color=T['yellow'],ls='--',lw=2)
                ax.set_xlabel('Residual (days)',fontsize=9);ax.set_ylabel('Frequency',fontsize=9)
                ax.set_title('Residual Distribution',fontsize=12,fontweight='bold')
                plt.tight_layout(); st.pyplot(fig); plt.close()

            st.markdown("---")
            st.markdown("#### 🔮 Predict Recovery")
            pc=st.columns(3)
            in_age=pc[0].number_input("Age",1,100,40)
            in_con=pc[1].number_input("Contacts",0,500,10)
            in_ord=pc[2].number_input("Infection Order",1,10,1)
            if st.button("⚡ Predict", type="primary"):
                pred=model.predict([[in_age,in_con,in_ord]])[0]
                st.markdown(f"""<div class="stat" style="max-width:300px;margin:1rem auto;">
                    <div class="stat-val c-green">{pred:.1f} days</div>
                    <div class="stat-lbl">Estimated Recovery</div></div>""", unsafe_allow_html=True)
    except ImportError:
        st.error("scikit-learn not installed.")

# ─── TAB 5 ──────────────────────────────────────────────────
with tab5:
    st.dataframe(fdf, use_container_width=True, height=500)
    st.download_button("⬇️ Download CSV", fdf.to_csv(index=False), "filtered_data.csv", "text/csv")

# ── Footer ──────────────────────────────────────────────────
st.markdown(f"<div style='text-align:center;padding:2rem 0;color:{T['muted']};font-size:0.75rem;'>🛡️ HealthGuard Analytics Pvt. Ltd. • COVID-19 Early Case Trend Analysis</div>", unsafe_allow_html=True)
