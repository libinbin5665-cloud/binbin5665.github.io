'use strict';
function thresholdMetrics(rows,model,threshold){
 let tn=0,fp=0,fn=0,tp=0;
 for(const row of rows){const pred=row[model]>=threshold;if(row.actual===1){if(pred)tp++;else fn++;}else{if(pred)fp++;else tn++;}}
 return {tn,fp,fn,tp,sensitivity:tp/(tp+fn),specificity:tn/(tn+fp),accuracy:(tp+tn)/rows.length,precision:tp+fp?tp/(tp+fp):null};
}
if(typeof module!=='undefined')module.exports={thresholdMetrics};
if(typeof document!=='undefined'){
 const data=window.COURSE_DATA;
 const metrics=[['auc','ROC-AUC'],['ap','AP'],['accuracy','准确率'],['sensitivity','灵敏度'],['specificity','特异度'],['precision','精确率'],['f1','F1'],['brier','Brier 分数']];
 const tbody=document.getElementById('comparison-body');
 for(const [key,label] of metrics){const tr=document.createElement('tr');const th=document.createElement('th');th.scope='row';th.textContent=label;tr.append(th);for(const item of [data.models['Logistic regression'].metrics,data.models['Random forest'].metrics,data.baseline]){const td=document.createElement('td');td.textContent=item[key].toFixed(3);tr.append(td);}tbody.append(tr);}
 const model=document.getElementById('model'),slider=document.getElementById('threshold-input');
 function update(){const threshold=Number(slider.value);document.getElementById('threshold-value').textContent=threshold.toFixed(2);const m=thresholdMetrics(data.test_rows,model.value,threshold);for(const key of ['tn','fp','fn','tp'])document.getElementById(key).textContent=String(m[key]);for(const key of ['sensitivity','specificity','accuracy','precision'])document.getElementById(key).textContent=m[key]===null?'无阳性预测':(100*m[key]).toFixed(2)+'%';}
 slider.addEventListener('input',update);model.addEventListener('change',update);document.getElementById('reset').addEventListener('click',()=>{slider.value='0.50';update();});update();
}
