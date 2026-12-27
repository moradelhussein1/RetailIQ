let intel,lastPrediction,baseline;
const number=v=>v==null?'—':Number(v).toLocaleString('en-US',{maximumFractionDigits:2});
function lineItem(container,label,value){
  const row=element('div','contrib');row.append(element('span',null,label),element('b',null,value));container.append(row);
}
function renderIntelligencePrediction(r){
  lastPrediction=r;
  const c=$('customerSegments');c.replaceChildren();
  for(const [algo,p] of Object.entries(r.segments))lineItem(c,algo,'#'+p.Segment+' · '+p.Name+(p.confidence==null?'':' · '+pct(p.confidence)));
  const rec=$('recommendation');rec.replaceChildren(element('div','notice',r.recommendation.priority+' — '+r.recommendation.action),element('p','sub',r.recommendation.reason));
  $('localDrivers').replaceChildren();
  for(const f of r.risk_explanation)lineItem($('localDrivers'),name(f.feature),(f.risk_difference_pp>=0?'+':'')+f.risk_difference_pp.toFixed(2)+' pp (reference '+number(f.reference)+')');
  if(baseline&&baseline.design===$('design').value&&baseline.mode===$('riskMode').value){
    const delta=(r[baseline.mode]-baseline.risk)*100;
    $('baselineNote').textContent='Baseline '+pct(baseline.risk)+' → '+pct(r[baseline.mode])+' ('+(delta>=0?'+':'')+delta.toFixed(2)+' pp). Hypothetical, not causal.';
  }else if(baseline){$('baselineNote').textContent='Choose the same design and risk strategy, or save a new baseline.'}
}
function segmentation(){
  const algo=$('segmentAlgo').value, scores=$('segmentScores'), body=$('segmentProfiles'), cfg=intel.config.selected_configurations.find(x=>x.Algorithm===algo);
  scores.replaceChildren();body.replaceChildren();
  for(const r of intel.comparison.filter(x=>x.Algorithm===algo)){
    const row=element('div','bar-row');const bar=element('div','bar'),fill=element('div','fill'+(r.K===cfg.K?' moe':''));fill.style.width=pct(Math.max(0,r.ValidationSilhouette));bar.append(fill);row.append(element('span',null,'K = '+r.K+(r.K===cfg.K?' · selected':'')),bar,element('strong',null,r.ValidationSilhouette.toFixed(3)));scores.append(row)
  }
  $('segmentNote').textContent='Selected K='+cfg.K+' · silhouette '+cfg.ValidationSilhouette.toFixed(3)+' · training profiles, retrospective test inactivity for context only. Campaign segmentation: '+intel.config.selected_algorithm+'.';
  for(const p of intel.profiles.filter(x=>x.Algorithm===algo)){
    const row=element('tr');for(const v of [p.Segment,p.Name,fmt(p.TrainingCustomers),number(p.MedianRecency),number(p.MeanOrders),number(p.MedianMonetary),fmt(p.TestCustomers),p.TestHistoricalInactiveRate==null?'—':pct(p.TestHistoricalInactiveRate),p.TestMeanConfidence==null?'—':pct(p.TestMeanConfidence)])row.append(element('td',null,String(v)));body.append(row);
  }
}
async function runCampaign(){
  try{
    $('simulate').disabled=true;
    const r=await api('/api/campaign',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({budget:Number($('budget').value),cost:Number($('cost').value),success:Number($('success').value)/100,profit:Number($('profit').value),strategy:$('strategy').value})});
    $('campaignResult').replaceChildren();$('campaignSegments').replaceChildren();$('campaignActions').replaceChildren();
    for(const [k,v] of Object.entries({'Eligible customers':r.eligible,'Targeted customers':r.targeted,'Campaign cost':r.cost,'Expected inactive without campaign':r.expected_inactive,'Expected customers saved':r.expected_saved,'Estimated net benefit':r.net_benefit,'ROI (%)':r.roi_percent,'Break-even success (%)':r.break_even_success==null?null:100*r.break_even_success}))lineItem($('campaignResult'),k,number(v));
    for(const [k,v] of Object.entries(r.by_segment))lineItem($('campaignSegments'),'Segment '+k,fmt(v));
    for(const [k,v] of Object.entries(r.by_action))lineItem($('campaignActions'),k,fmt(v));
    $('campaignStatus').textContent='Scenario updated.';
  }catch(e){$('campaignStatus').textContent=e.message}finally{$('simulate').disabled=false}
}
async function initializeIntelligence(){
  intel=await api('/api/intelligence');
  $('segmentAlgo').value=intel.config.selected_algorithm;segmentation();
  $('globalImportance').replaceChildren();
  const max=Math.max(...intel.importance.map(r=>Math.abs(r.AUCDecrease)),.0001);
  for(const r of intel.importance.slice(0,10)){
    const row=element('div','bar-row');const bar=element('div','bar'),fill=element('div','fill'+(r.AUCDecrease<0?' negative':''));fill.style.width=pct(Math.abs(r.AUCDecrease)/max);bar.append(fill);row.append(element('span',null,name(r.Feature)),bar,element('strong',null,r.AUCDecrease.toFixed(3)));$('globalImportance').append(row);
  }
  $('campaignModel').textContent=intel.config.campaign_model+' · '+fmt(intel.config.campaign_customers)+' historical holdout customers · hypothetical monetary units.';
  $('segmentAlgo').onchange=segmentation;$('riskMode').onchange=prediction;$('simulate').onclick=runCampaign;
  $('saveBaseline').onclick=()=>{if(lastPrediction){baseline={design:$('design').value,mode:lastPrediction.risk_mode,risk:lastPrediction[lastPrediction.risk_mode]};$('baselineNote').textContent='Baseline saved: '+pct(baseline.risk)+'. Change inputs and predict again.'}};
  await runCampaign();
}
