"use strict";
const $=id=>document.getElementById(id);
const fmt=(x,d=3)=>Number(x).toFixed(d);
const signed=(x,d=3)=>(x>=0?"+":"")+fmt(x,d);
const pct=x=>fmt(x*100,2)+"%";
let research=null;
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
function labelName(s){return s.replace(/_/g," ").replace(/([a-z])([A-Z])/g,"$1 $2").replace(/^./,c=>c.toUpperCase());}
function bars(id,items,{max=null,signedBars=false,reference=false,format=x=>fmt(x,3)}={}){
  const box=$(id);box.replaceChildren();
  const values=items.map(i=>i.v);
  const extent=max||Math.max(...values.map(Math.abs),.00001);
  items.forEach(item=>{
    const row=el("div","bar-row"),label=el("div","label",item.label);
    if(item.n!==undefined)label.append(el("small",null,"n="+item.n.toLocaleString()));
    const track=el("div","bar-track"),fill=el("div","bar-fill"+(item.v<0?" negative":""));
    if(signedBars){
      const half=Math.min(50,Math.abs(item.v)/extent*50);
      fill.style.left=(item.v<0?50-half:50)+"%";fill.style.width=half+"%";
      const zero=el("div","zero");zero.style.left="50%";track.append(zero);
    } else {fill.style.left="0";fill.style.width=Math.max(0,Math.min(100,item.v/extent*100))+"%";}
    track.append(fill);if(reference)track.append(el("div","bar-ref"));
    row.append(label,track,el("div","bar-value",format(item.v)));box.append(row);
  });
}
function statRow(container,label,value,detail){const row=el("div","stat-row"),left=el("span",null,label);if(detail)left.append(el("small",null,detail));row.append(left,el("strong",null,value));container.append(row);}
async function getJson(path,options){
  const response=await fetch(path,options);const payload=await response.json();
  if(!response.ok)throw new Error(payload.error||"Request failed");
  return payload;
}
function readProfile(){
  const result={};
  Array.from($("profile-form").elements).filter(n=>n.name).forEach(n=>{result[n.name]=n.type==="checkbox"?Number(n.checked):Number(n.value);});
  return result;
}
function setProfile(profile){
  Object.entries(profile).forEach(([k,v])=>{const input=$("profile-form").elements.namedItem(k);if(input.type==="checkbox")input.checked=Boolean(v);else input.value=v;});
  updateRanges();
}
function updateRanges(){$("study-value").textContent=$("study").value;$("absence-value").textContent=$("absence").value;}
function renderPrediction(result){
  $("prediction").textContent=fmt(result.prediction);
  $("interval").textContent=fmt(result.interval[0])+" – "+fmt(result.interval[1]);
  $("interval-fill").style.left=result.interval[0]/4*100+"%";
  $("interval-fill").style.width=(result.interval[1]-result.interval[0])/4*100+"%";
  $("point").style.left=result.prediction/4*100+"%";
  $("delta").textContent=signed(result.prediction-research.default_prediction.prediction);
  $("baseline").textContent="Training reference: "+fmt(result.baseline)+" GPA · transformed-feature contributions";
  const terms=Object.entries(result.contributions).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
  const displayed=terms.slice(0,5).map(([k,v])=>({label:labelName(k),v}));
  displayed.push({label:"Other terms",v:terms.slice(5).reduce((a,b)=>a+b[1],0)});
  bars("contrib",displayed,{signedBars:true,format:x=>signed(x)});
  $("clipping").textContent="Raw estimate "+fmt(result.raw_prediction)+" · bound adjustment "+signed(result.clipping_adjustment)+". Contributions explain the fitted prediction, not causal change.";
}
async function predictNow(){
  $("run").disabled=true;$("reset").disabled=true;$("prediction-status").textContent="Calculating…";
  try{const result=await getJson("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(readProfile())});renderPrediction(result);$("prediction-status").textContent="Updated from the calibrated Python model.";}
  catch(e){$("prediction-status").textContent=e.message;}
  finally{$("run").disabled=false;$("reset").disabled=false;}
}
function renderExploration(){
  const key=$("explore-select").value;
  $("explore-title").textContent={attendance:"Mean GPA by absence band",study:"Mean GPA by weekly study hours",tutoring:"Mean GPA by tutoring code",support:"Mean GPA by parental support code"}[key];
  bars("explore-chart",research.sql[key].map(v=>({label:v.label,v:v.mean_gpa,n:v.n})),{max:4,format:x=>fmt(x,2)});
}
function renderCurve(points){
  const host=$("curve");host.replaceChildren();const NS="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(NS,"svg");svg.setAttribute("viewBox","0 0 430 155");svg.setAttribute("role","img");svg.setAttribute("aria-label","Training and validation MAE against training size");
  const a=Math.min(...points.flatMap(p=>[p.train_mae,p.validation_mae]))-.005;
  const b=Math.max(...points.flatMap(p=>[p.train_mae,p.validation_mae]))+.005;
  const x=p=>45+(p.fraction-points[0].fraction)/(points.at(-1).fraction-points[0].fraction)*350;
  const y=v=>20+(b-v)/(b-a)*95;
  function node(tag,attrs,text){const n=document.createElementNS(NS,tag);Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));if(text!==undefined)n.textContent=text;svg.append(n);return n;}
  for(let i=0;i<3;i++){const value=a+i*(b-a)/2;node("line",{x1:45,x2:395,y1:y(value),y2:y(value),stroke:"#dfe8ed"});node("text",{x:40,y:y(value)+4,"font-size":"10","text-anchor":"end",fill:"#5c7180"},fmt(value));}
  [["train_mae","#2563eb"],["validation_mae","#b75b25"]].forEach(([key,color])=>{node("polyline",{points:points.map(p=>x(p)+","+y(p[key])).join(" "),fill:"none",stroke:color,"stroke-width":"3"});points.forEach(p=>node("circle",{cx:x(p),cy:y(p[key]),r:4,fill:color}));});
  points.forEach(p=>node("text",{x:x(p),y:133,"font-size":"10","text-anchor":"middle",fill:"#5c7180"},Math.round(p.mean_n_train)));
  node("text",{x:60,y:151,"font-size":"10",fill:"#2563eb"},"Training MAE");node("text",{x:220,y:151,"font-size":"10",fill:"#b75b25"},"Validation MAE");
  host.append(svg);
}
function renderFairness(){
  const dim=$("audit-select").value;
  const groups=Object.entries(research.audit.groups[dim]);
  const values=groups.filter(([,v])=>!v.suppressed);
  bars("audit-chart",values.map(([k,v])=>({label:k,n:v.n,v:v.coverage})),{max:1,reference:true,format:pct});
  const gap=research.audit.group_gaps[dim];
  $("gap").textContent="90% nominal overall target"+(gap?" · observed group range "+fmt(gap.coverage_max_minus_min*100,2)+" pp":"");
  const body=$("audit-table");body.replaceChildren();
  groups.forEach(([k,v])=>{const tr=el("tr");[k,v.n.toLocaleString(),v.suppressed?"—":fmt(v.clipped.mae),v.suppressed?"—":signed(v.signed_error),v.suppressed?"Suppressed":pct(v.coverage)].forEach(s=>tr.append(el("td",null,s)));body.append(tr);});
}
function renderAll(){
  $("records").textContent=research.sql.n.toLocaleString();$("mean-gpa").textContent=fmt(research.sql.mean_gpa);
  $("mae").textContent=fmt(research.audit.overall.clipped.mae,4);$("coverage").textContent=pct(research.audit.overall.coverage);
  $("notice").textContent="Research use only · Previously inspected data; source, timing and external validity unverified. Use fictional profiles only; submitted inputs are not persisted.";
  $("connection").textContent="Model ready";
  setProfile(research.default_profile);renderPrediction(research.default_prediction);renderExploration();
  const stats=$("statistics");stats.replaceChildren();research.statistics.tests.forEach(t=>statRow(stats,t.question,fmt(t.effect,4),t.effect_name+" · Holm p="+fmt(t.p_holm,4)));
  const rank=Object.entries(research.experiments.results).sort((a,b)=>a[1].summary.mae.mean-b[1].summary.mae.mean);
  bars("model-chart",rank.map(([k,v])=>({label:labelName(k.replace("/"," / ")),v:v.summary.mae.mean})),{format:x=>fmt(x,4)});
  renderCurve(research.experiments.curve.points);
  const abl=$("ablation");abl.replaceChildren();Object.entries(research.experiments.ablation).forEach(([k,v])=>statRow(abl,labelName(k),signed(v,4),"MAE difference vs engineered Ridge"));
  const importance=Object.entries(research.audit.importance).sort((a,b)=>b[1].mean_mae_increase-a[1].mean_mae_increase);
  bars("importance",importance.map(([k,v])=>({label:labelName(k),v:v.mean_mae_increase})),{signedBars:true,format:x=>signed(x,4)});
  renderFairness();
}
$("profile-form").addEventListener("submit",e=>{e.preventDefault();if(research)predictNow();});
$("study").addEventListener("input",updateRanges);$("absence").addEventListener("input",updateRanges);
$("reset").addEventListener("click",()=>{if(research){setProfile(research.default_profile);renderPrediction(research.default_prediction);$("prediction-status").textContent="Default synthetic profile restored.";}})
$("explore-select").addEventListener("change",()=>{if(research)renderExploration();});$("audit-select").addEventListener("change",()=>{if(research)renderFairness();});
document.querySelectorAll(".navlink").forEach(link=>link.addEventListener("click",()=>{document.querySelectorAll(".navlink").forEach(a=>a.classList.remove("active"));link.classList.add("active");}));
$("run").disabled=true;$("reset").disabled=true;
getJson("/api/research").then(payload=>{research=payload;renderAll();$("run").disabled=false;$("reset").disabled=false;}).catch(e=>{$("notice").classList.add("error");$("notice").textContent="Could not load research: "+e.message;$("connection").textContent="Unavailable";});
