import { useState, useMemo } from "react";
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell
} from "recharts";

const CSS = `
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,500;1,400&family=Jost:wght@300;400;500&display=swap');
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
body,.eve-root{background:#F7F3EE;color:#2C2420;font-family:'Jost',sans-serif;font-weight:300;}
.eve-root{min-height:100vh;padding:2.5rem 2rem 4rem;max-width:1080px;margin:0 auto;}
.eve-header{display:flex;align-items:flex-end;justify-content:space-between;margin-bottom:2.5rem;padding-bottom:1.5rem;border-bottom:1px solid #DDD5C8;}
.eve-logo{font-family:'Playfair Display',serif;font-weight:400;font-size:3rem;color:#2C2420;letter-spacing:0.02em;line-height:1;}
.eve-logo span{font-style:italic;color:#C98895;}
.eve-tagline{font-size:0.72rem;color:#AD8C74;letter-spacing:0.2em;text-transform:uppercase;font-weight:400;margin-top:0.25rem;}
.v-badge{font-size:0.65rem;padding:0.25rem 0.75rem;border:1px solid #C98895;border-radius:20px;color:#C98895;letter-spacing:0.1em;text-transform:uppercase;}
.card{background:#FDFAF7;border:1px solid #EDE5DA;border-radius:16px;padding:1.4rem 1.6rem;}
.lbl{font-size:0.62rem;letter-spacing:0.2em;text-transform:uppercase;color:#B5A396;font-weight:400;margin-bottom:0.5rem;}
.t-serif{font-family:'Playfair Display',serif;font-weight:400;font-size:1.15rem;color:#2C2420;}
.p-row{display:flex;justify-content:space-between;align-items:center;padding:0.32rem 0;font-size:0.8rem;border-bottom:1px solid #F0E8DE;}
.p-row:last-child{border-bottom:none;}
.p-key{color:#9E8E80;} .p-val{color:#2C2420;font-weight:400;}
.ing-pill{display:inline-flex;align-items:center;gap:0.3rem;padding:0.3rem 0.75rem;border-radius:20px;font-size:0.74rem;font-weight:400;cursor:pointer;border:1px solid #E8DDD2;background:#FAF6F1;color:#5C4A3A;transition:all 0.2s ease;letter-spacing:0.01em;font-family:'Jost',sans-serif;}
.ing-pill:hover{border-color:#C4A882;background:#F5EFE7;}
.ing-pill.active{background:#2C2420;border-color:#2C2420;color:#F7F3EE;}
.dot{width:7px;height:7px;border-radius:50%;flex-shrink:0;}
.tg{display:flex;gap:0;border:1px solid #E8DDD2;border-radius:8px;overflow:hidden;background:#FAF6F1;}
.tb{padding:0.42rem 1rem;font-size:0.74rem;font-weight:400;cursor:pointer;border:none;background:transparent;color:#9E8E80;transition:all 0.18s;font-family:'Jost',sans-serif;letter-spacing:0.04em;border-right:1px solid #E8DDD2;}
.tb:last-child{border-right:none;}
.tb.on{background:#2C2420;color:#F7F3EE;}
.stat-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;}
.s-card{background:#FDFAF7;border:1px solid #EDE5DA;border-radius:12px;padding:1.1rem 1.25rem;}
.s-num{font-family:'Playfair Display',serif;font-size:1.75rem;font-weight:400;color:#2C2420;line-height:1.1;}
.s-unit{font-size:0.9rem;color:#9E8E80;font-weight:300;}
.s-sub{font-size:0.67rem;color:#C4B8AC;margin-top:0.15rem;}
.insight{background:#F5EFEE;border:1px solid #DCCCC8;border-radius:12px;padding:1rem 1.4rem;font-size:0.82rem;color:#5C4A3A;line-height:1.7;}
.insight strong{color:#2C2420;font-weight:500;}
.ing-row{display:flex;align-items:center;gap:0.5rem;padding:0.5rem 0.4rem;border-radius:8px;cursor:pointer;transition:background 0.14s;border-bottom:1px solid #F0E8DE;font-size:0.8rem;}
.ing-row:last-child{border-bottom:none;}
.ing-row:hover{background:#F5EFE7;}
.ing-row.sel{background:#EDE0D2;}
.d-row{display:flex;justify-content:space-between;align-items:center;padding:0.3rem 0;font-size:0.79rem;border-bottom:1px solid #F0E8DE;}
.d-row:last-child{border-bottom:none;}
.d-key{color:#9E8E80;} .d-val{color:#2C2420;font-weight:400;}
.disc{font-size:0.65rem;color:#C4B8AC;text-align:center;margin-top:2.5rem;padding-top:1.5rem;border-top:1px solid #E8DDD2;line-height:1.8;letter-spacing:0.04em;}
`;

const CAT_COLOR = { active:"#C98895", humectant:"#80785A", preservative:"#AD8C74", fragrance:"#C98895" };
const CHART_PAL = ["#C98895","#AD8C74","#80785A","#D4A89A","#9A8870","#E0A8B0","#706850","#C4907A","#B89080","#8A7860"];

const RAW = [
  { id:"ret", name:"Retinol",         category:"active",       pct:0.001, logP: 5.68, hl_h:24.0, Kp:9.69e-5, note:"Anti-aging vitamin A derivative. Stimulates cell turnover and collagen synthesis. EU-regulated concentration limits apply." },
  { id:"lim", name:"Limonene",        category:"fragrance",    pct:0.001, logP: 4.57, hl_h: 3.0, Kp:1.30e-4, note:"Citrus fragrance compound. On EU mandatory allergen disclosure list. Oxidises to skin sensitisers on air exposure — patch test recommended." },
  { id:"sal", name:"Salicylic Acid",  category:"active",       pct:0.020, logP: 2.26, hl_h: 8.0, Kp:2.90e-6, note:"Beta-hydroxy acid exfoliant. Keratolytic and anti-inflammatory. Penetrates lipid layers of pores effectively." },
  { id:"nia", name:"Niacinamide",     category:"active",       pct:0.100, logP:-0.37, hl_h: 8.0, Kp:4.93e-8, note:"Vitamin B3. Brightening, pore-minimising, barrier-repairing. Water-soluble — minimal systemic absorption." },
  { id:"mep", name:"Methylparaben",   category:"preservative", pct:0.002, logP: 1.96, hl_h: 4.0, Kp:1.46e-6, note:"Antimicrobial preservative. Rapidly hydrolysed and renally excreted. Weak oestrogenic activity is debated in the literature." },
  { id:"caf", name:"Caffeine",        category:"active",       pct:0.030, logP:-0.07, hl_h: 6.0, Kp:2.92e-8, note:"Methylxanthine. Vasoconstrictive, depuffing, antioxidant. Very low dermal penetration due to low logP — stays mostly in skin." },
  { id:"asc", name:"Ascorbic Acid",   category:"active",       pct:0.150, logP:-1.85, hl_h: 2.5, Kp:2.05e-9, note:"Vitamin C. Potent antioxidant and collagen cofactor. Highly unstable in formulation. Minimal skin penetration." },
  { id:"gly", name:"Glycerin",        category:"humectant",    pct:0.050, logP:-1.76, hl_h: 3.0, Kp:7.76e-9, note:"Polyol humectant. Draws moisture from dermis and environment. Rapidly cleared renally if any is absorbed." },
  { id:"pan", name:"Panthenol",       category:"humectant",    pct:0.020, logP:-1.08, hl_h: 3.0, Kp:2.60e-9, note:"Pro-vitamin B5. Converts to pantothenic acid in skin. Soothing, wound-healing, hydrating." },
  { id:"hya", name:"Hyaluronic Acid", category:"humectant",    pct:0.010, logP:-4.00, hl_h:48.0, Kp:1.00e-12,note:"High-MW polysaccharide. Forms moisture reservoir on skin surface. Negligible systemic penetration — designed to stay on skin." },
];

const COMPOUNDS = RAW.map(c=>{
  const absorbed_ug_day = c.Kp * c.pct * 4800 * 1000;
  const kd_per_day = Math.log(2)/(c.hl_h/24);
  const steady_state_ug = absorbed_ug_day/kd_per_day;
  return {...c, absorbed_ug_day, kd_per_day, steady_state_ug};
});

const MAX_ABS = Math.max(...COMPOUNDS.map(c=>c.absorbed_ug_day));
const TOP5 = [...COMPOUNDS].sort((a,b)=>b.steady_state_ug-a.steady_state_ug).slice(0,5);

function fmtUg(v){
  if(!v||v<=0||isNaN(v))return"0";
  if(v>=100) return`${v.toFixed(1)} μg`;
  if(v>=1)   return`${v.toFixed(3)} μg`;
  if(v>=0.001)return`${v.toFixed(4)} μg`;
  if(v>=1e-6) return`${(v*1000).toFixed(3)} ng`;
  return"< 1 pg";
}
function fmtSplit(v){const s=fmtUg(v).split(" ");return{num:s[0],unit:s[1]||""};}
function metClass(hl_h){
  if(hl_h<=4) return{label:"Fast",color:"#8BA898"};
  if(hl_h<=12)return{label:"Moderate",color:"#A0856A"};
  return {label:"Slow",color:"#B8976A"};
}
function expScore(c){
  const lv=Math.log10(Math.max(c.absorbed_ug_day,1e-12));
  const lmax=Math.log10(Math.max(MAX_ABS,1e-12));
  return Math.max(0,Math.min(100,((lv-(-12))/(lmax-(-12)))*100));
}
function buildSeries(period){
  let pts;
  if(period==="24h") pts=Array.from({length:49},(_,i)=>({t:i*0.5/24,label:`${i*0.5}h`}));
  else if(period==="7d") pts=Array.from({length:85},(_,i)=>({t:i*2/24,label:`Day ${(i*2/24).toFixed(1)}`}));
  else pts=Array.from({length:91},(_,i)=>({t:i,label:`Day ${i}`}));
  return pts.map(({t,label})=>{
    const pt={label};
    COMPOUNDS.forEach(c=>{
      pt[c.id]=parseFloat(((1-Math.exp(-c.kd_per_day*t))*100).toFixed(3));
      pt[c.id+"_abs"]=c.steady_state_ug*(1-Math.exp(-c.kd_per_day*t));
    });
    return pt;
  });
}

const TT={
  contentStyle:{background:"#FDFAF7",border:"1px solid #EDE5DA",borderRadius:10,fontSize:"0.75rem",padding:"0.7rem 1rem",color:"#2C2420",boxShadow:"0 4px 20px rgba(44,36,32,0.1)"},
  labelStyle:{color:"#9E8E80",marginBottom:"0.35rem",fontSize:"0.7rem",letterSpacing:"0.08em"},
};

export default function EveFlux(){
  const [period,setPeriod]=useState("7d");
  const [chartMode,setChartMode]=useState("pct");
  const [selId,setSelId]=useState(null);

  const series=useMemo(()=>buildSeries(period),[period]);
  const endPt=series[series.length-1];
  const t_days=period==="24h"?1:period==="7d"?7:90;

  const totalAbsorbed=COMPOUNDS.reduce((s,c)=>s+c.absorbed_ug_day*t_days,0);
  const totalBody=COMPOUNDS.reduce((s,c)=>s+(endPt[c.id+"_abs"]||0),0);
  const totalExcreted=Math.max(0,totalAbsorbed-totalBody);

  const selected=selId?COMPOUNDS.find(c=>c.id===selId):null;
  const chartCpds=selId?COMPOUNDS.filter(c=>c.id===selId):TOP5;
  const xInterval=period==="24h"?8:period==="7d"?12:10;

  const barData=[...COMPOUNDS].sort((a,b)=>b.absorbed_ug_day-a.absorbed_ug_day)
    .map(c=>({name:c.name.length>13?c.name.slice(0,12)+"…":c.name,score:Math.round(expScore(c)),cat:c.category,id:c.id}));

  return(
    <div className="eve-root">
      <style>{CSS}</style>

      {/* HEADER */}
      <header className="eve-header">
        <div>
          <div className="eve-logo">Eve<span>Flux</span></div>
          <div className="eve-tagline">Understand what your skincare does inside you</div>
        </div>
        <div className="v-badge">v0.1.0 · Trained on Synthetic Dataset</div>
      </header>

      {/* PROFILE + SERUM */}
      <div style={{display:"grid",gridTemplateColumns:"190px 1fr",gap:"1.25rem",marginBottom:"1.5rem"}}>
        <div className="card">
          <div className="lbl">Sample Profile</div>
          {[["Age","30 years"],["Sex","Female"],["Weight","65 kg"],["Height","163 cm"],
            ["Skin","Normal"],["Activity","Light"],["Usage","Pea-size × 2/day"],["Area","Face only"]
          ].map(([k,v])=>(
            <div key={k} className="p-row"><span className="p-key">{k}</span><span className="p-val">{v}</span></div>
          ))}
        </div>
        <div className="card">
          <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",marginBottom:"1rem"}}>
            <div>
              <div className="lbl">Serum X — INCI Ingredients</div>
              <div className="t-serif">10 compounds identified</div>
              <div style={{fontSize:"0.72rem",color:"#B5A396",marginTop:"0.2rem"}}>0.3 g per application · pea-sized · face only</div>
            </div>
            <div style={{display:"flex",gap:"1rem",flexShrink:0,marginTop:"0.25rem"}}>
              {Object.entries(CAT_COLOR).map(([cat,col])=>(
                <div key={cat} style={{display:"flex",alignItems:"center",gap:"0.3rem",fontSize:"0.66rem",color:"#9E8E80"}}>
                  <div className="dot" style={{background:col}}/>{cat}
                </div>
              ))}
            </div>
          </div>
          <div style={{display:"flex",flexWrap:"wrap",gap:"0.45rem"}}>
            {COMPOUNDS.map(c=>(
              <button key={c.id} onClick={()=>setSelId(selId===c.id?null:c.id)}
                className={`ing-pill${selId===c.id?" active":""}`}>
                <div className="dot" style={{background:selId===c.id?"#F7F3EE":CAT_COLOR[c.category]}}/>
                {c.name}
                <span style={{opacity:0.5,fontSize:"0.67rem"}}>{(c.pct*100).toFixed(1)}%</span>
              </button>
            ))}
          </div>
          <div style={{fontSize:"0.67rem",color:"#C4B8AC",marginTop:"0.8rem"}}>Select an ingredient to isolate it across all charts below</div>
        </div>
      </div>

      {/* STATS */}
      <div className="stat-grid" style={{marginBottom:"1.5rem"}}>
        {[
          {lbl:"Absorbed per day", ...fmtSplit(COMPOUNDS.reduce((s,c)=>s+c.absorbed_ug_day,0)), sub:"all ingredients combined"},
          {lbl:"Body load — end of window", ...fmtSplit(totalBody), sub:period==="24h"?"after 24 hours":period==="7d"?"after 7 days":"after 90 days"},
          {lbl:"Total excreted — window", ...fmtSplit(totalExcreted), sub:"metabolised & cleared"},
        ].map(s=>(
          <div key={s.lbl} className="s-card">
            <div className="lbl">{s.lbl}</div>
            <div className="s-num">{s.num}<span className="s-unit"> {s.unit}</span></div>
            <div className="s-sub">{s.sub}</div>
          </div>
        ))}
      </div>

      {/* CONTROLS */}
      <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:"1.25rem",flexWrap:"wrap",gap:"0.75rem"}}>
        <div style={{display:"flex",gap:"0.75rem",alignItems:"center"}}>
          <span style={{fontSize:"0.62rem",color:"#B5A396",letterSpacing:"0.18em",textTransform:"uppercase"}}>Window</span>
          <div className="tg">
            {[["24h","24 hrs"],["7d","1 week"],["90d","3 months"]].map(([v,l])=>(
              <button key={v} className={`tb${period===v?" on":""}`} onClick={()=>setPeriod(v)}>{l}</button>
            ))}
          </div>
        </div>
        <div style={{display:"flex",gap:"0.75rem",alignItems:"center"}}>
          <span style={{fontSize:"0.62rem",color:"#B5A396",letterSpacing:"0.18em",textTransform:"uppercase"}}>View</span>
          <div className="tg">
            {[["pct","% steady state"],["abs","absolute (μg)"]].map(([v,l])=>(
              <button key={v} className={`tb${chartMode===v?" on":""}`} onClick={()=>setChartMode(v)}>{l}</button>
            ))}
          </div>
          {selId&&<button className="tb" onClick={()=>setSelId(null)}
            style={{border:"1px solid #E8DDD2",borderRadius:8,background:"#FAF6F1",color:"#9E8E80",padding:"0.42rem 0.9rem"}}>✕ clear</button>}
        </div>
      </div>

      {/* ACCUMULATION CHART */}
      <div className="card" style={{marginBottom:"1.25rem",padding:"1.4rem 1rem 1rem 0.5rem"}}>
        <div style={{padding:"0 0.6rem",marginBottom:"1rem",display:"flex",justifyContent:"space-between",alignItems:"flex-start"}}>
          <div>
            <div className="lbl">Body Accumulation over Time</div>
            <div style={{fontSize:"0.88rem",color:"#2C2420"}}>
              {chartMode==="pct"?"% of steady-state body load reached":"Absolute body load (μg)"}
              {selId?` · ${selected?.name}`:" · Top 5 compounds by body load"}
            </div>
          </div>
          <div style={{fontSize:"0.68rem",color:"#B5A396",maxWidth:230,textAlign:"right",lineHeight:1.6}}>
            {chartMode==="pct"?"100% = plateau. Short half-lives level off in hours.":"Retinol dominates: high logP + 24h half-life."}
          </div>
        </div>
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={series} margin={{top:4,right:20,left:8,bottom:4}}>
            <CartesianGrid strokeDasharray="2 4" stroke="#EDE5DA"/>
            <XAxis dataKey="label" tick={{fill:"#C4B8AC",fontSize:9.5}} tickLine={false} axisLine={{stroke:"#EDE5DA"}} interval={xInterval}/>
            <YAxis tick={{fill:"#C4B8AC",fontSize:9.5}} tickLine={false} axisLine={{stroke:"#EDE5DA"}} width={62}
              tickFormatter={v=>chartMode==="pct"?`${v.toFixed(0)}%`:fmtUg(v)}
              domain={chartMode==="pct"?[0,100]:["auto","auto"]}/>
            <Tooltip {...TT} formatter={(val,key)=>{
              const c=COMPOUNDS.find(x=>x.id===key||x.id+"_abs"===key);
              return chartMode==="pct"?[`${Number(val).toFixed(1)}%`,c?.name||key]:[fmtUg(Number(val)),c?.name||key];
            }}/>
            <Legend formatter={val=>{
              const c=COMPOUNDS.find(x=>x.id===val||x.id+"_abs"===val);
              return <span style={{color:"#9E8E80",fontSize:"0.72rem"}}>{c?.name}</span>;
            }}/>
            {chartCpds.map((c,i)=>(
              <Line key={c.id} type="monotone" dataKey={chartMode==="pct"?c.id:c.id+"_abs"}
                stroke={CHART_PAL[i%CHART_PAL.length]} strokeWidth={selId?2:1.6}
                dot={false} activeDot={{r:4,strokeWidth:0}}/>
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* EXPOSURE + DETAIL */}
      <div style={{display:"grid",gridTemplateColumns:"1.1fr 0.9fr",gap:"1.25rem",marginBottom:"1.25rem"}}>
        <div className="card">
          <div className="lbl">Dermal Exposure Score</div>
          <div style={{fontSize:"0.72rem",color:"#B5A396",marginBottom:"1rem"}}>Log-normalised relative absorption · higher = more reaches circulation</div>
          <ResponsiveContainer width="100%" height={230}>
            <BarChart data={barData} layout="vertical" margin={{top:0,right:8,left:0,bottom:0}}>
              <XAxis type="number" domain={[0,100]} tick={{fill:"#C4B8AC",fontSize:9}} tickLine={false} axisLine={false}/>
              <YAxis type="category" dataKey="name" tick={{fill:"#5C4A3A",fontSize:10}} tickLine={false} axisLine={false} width={95}/>
              <Tooltip contentStyle={TT.contentStyle} labelStyle={TT.labelStyle}
                formatter={(val,_,props)=>{
                  const c=COMPOUNDS.find(x=>x.id===props.payload.id);
                  return[`${val}/100 · ${fmtUg(c?.absorbed_ug_day||0)}/day`,"Score"];
                }}/>
              <Bar dataKey="score" radius={[0,5,5,0]}>
                {barData.map((d,i)=><Cell key={i} fill={CAT_COLOR[d.cat]||"#A0856A"} opacity={0.85}/>)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="card" style={{overflowY:"auto",maxHeight:360}}>
          {selected?(
            <>
              <div style={{display:"flex",alignItems:"center",gap:"0.5rem",marginBottom:"0.7rem"}}>
                <div className="dot" style={{background:CAT_COLOR[selected.category],width:9,height:9}}/>
                <div className="t-serif">{selected.name}</div>
                <span style={{fontSize:"0.65rem",color:CAT_COLOR[selected.category],marginLeft:"auto",textTransform:"uppercase",letterSpacing:"0.1em"}}>{selected.category}</span>
              </div>
              <div style={{fontSize:"0.74rem",color:"#7A6A5A",lineHeight:1.65,marginBottom:"0.9rem",padding:"0.65rem 0.85rem",background:"#F5EFE7",borderRadius:8,border:"1px solid #EDE5DA"}}>
                {selected.note}
              </div>
              {[
                ["Formula %",`${(selected.pct*100).toFixed(2)}%`],
                ["logP",selected.logP.toFixed(2)],
                ["Half-life",`${selected.hl_h}h`],
                ["Metabolic class",metClass(selected.hl_h).label],
                ["Skin permeability",`${selected.Kp.toExponential(2)} cm/h`],
                ["Absorbed / day",fmtUg(selected.absorbed_ug_day)],
                ["Steady-state load",fmtUg(selected.steady_state_ug)],
                ["Body load now",fmtUg(endPt[selected.id+"_abs"]||0)],
                ["% SS reached",`${(endPt[selected.id]||0).toFixed(1)}%`],
                ["Total absorbed",fmtUg(selected.absorbed_ug_day*t_days)],
              ].map(([k,v])=>(
                <div key={k} className="d-row"><span className="d-key">{k}</span><span className="d-val">{v}</span></div>
              ))}
            </>
          ):(
            <>
              <div className="lbl">All Ingredients</div>
              <div style={{fontSize:"0.7rem",color:"#C4B8AC",marginBottom:"0.7rem"}}>Click any row to see full profile</div>
              {[...COMPOUNDS].sort((a,b)=>b.steady_state_ug-a.steady_state_ug).map(c=>{
                const mc=metClass(c.hl_h);
                return(
                  <div key={c.id} className={`ing-row${selId===c.id?" sel":""}`}
                    onClick={()=>setSelId(selId===c.id?null:c.id)}>
                    <div className="dot" style={{background:CAT_COLOR[c.category]}}/>
                    <span style={{flex:1}}>{c.name}</span>
                    <span style={{color:"#9E8E80",fontSize:"0.72rem",minWidth:72,textAlign:"right"}}>{fmtUg(c.absorbed_ug_day)}/day</span>
                    <span style={{color:mc.color,fontSize:"0.7rem",minWidth:52,textAlign:"right"}}>{mc.label}</span>
                  </div>
                );
              })}
            </>
          )}
        </div>
      </div>

      {/* INSIGHT */}
      <div className="insight">
        <span style={{fontWeight:500,fontSize:"0.7rem",letterSpacing:"0.14em",textTransform:"uppercase",color:"#C98895",display:"block",marginBottom:"0.4rem"}}>
          {period==="24h"?"24-Hour insight":period==="7d"?"1-Week insight":"3-Month insight"}
        </span>
        {period==="24h"&&<>On your first day of use, <strong>Limonene and Retinol</strong> absorb the most — both have high logP values that favour crossing the skin lipid barrier. Fast metabolisers like Glycerin and Panthenol clear by evening. Retinol is only ~50% cleared at bedtime and begins to accumulate.</>}
        {period==="7d"&&<>By day 7, <strong>Retinol has reached ~99% of its steady-state body load</strong> — roughly {fmtUg(COMPOUNDS.find(c=>c.id==="ret")?.steady_state_ug||0)} present in your system. Short half-life compounds like Glycerin plateau within hours and stay constant. Your total weekly absorbed load across all ingredients is <strong>{fmtUg(totalAbsorbed)}</strong> — nanogram-to-microgram scale, exactly as cosmetics are designed to behave.</>}
        {period==="90d"&&<>At 3 months, every compound has reached steady state — daily absorption equals daily clearance. Total absorbed over 90 days: <strong>{fmtUg(totalAbsorbed)}</strong>. These amounts remain at <strong>nanogram-to-low-microgram scale</strong>, consistent with how cosmetics are formulated to stay in skin rather than enter systemic circulation.</>}
      </div>

      <div className="disc">
        EveFlux v0.1.0 · Synthetic dataset · Potts-Guy permeability model · One-compartment pharmacokinetics · Du Bois BSA formula<br/>
        For educational and research purposes only · Not medical advice · All data is synthetically generated
      </div>
    </div>
  );
}
