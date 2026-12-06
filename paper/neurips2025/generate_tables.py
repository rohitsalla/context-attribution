"""Reproduce paper tables from the published frozen aggregates."""
from pathlib import Path
import json
from statistics import mean
import hashlib
P=Path(__file__).resolve().parent
R=P.parents[1]
inputs={
 'research/v4/GENERALIZATION_RESULTS.json':P/'data/GENERALIZATION_RESULTS.json',
 'research/v5/STABILITY_FINAL_RESULTS.json':P/'data/STABILITY_FINAL_RESULTS.json'}
g=json.loads(inputs['research/v4/GENERALIZATION_RESULTS.json'].read_text())
f=json.loads(inputs['research/v5/STABILITY_FINAL_RESULTS.json'].read_text())
assert f['complete'] and all(c['complete'] for c in f['cells'].values())
M=('qwen7','llama8','mistral7','qwen14');FM=('qwen7','mistral7')
pairs=(('BM25','bm25_frozen','bm25_refitted'),('RECOMP','recomp_frozen','recomp_repacked'))
def table(name,caption,label,cols,head,rows):
 s='\\begin{table}[t]\n\\centering\\small\n\\caption{'+caption+'}\n\\label{tab:'+label+'}\n'
 s+='\\begin{tabular}{'+cols+'}\n\\toprule\n'+head+' \\\\\n\\midrule\n'
 s+='\n'.join(' & '.join(map(str,r))+' \\\\' for r in rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
 (P/'tables'/f'{name}.tex').write_text(s)
def interval(x):
 lo,hi=x['stratified_question_bootstrap_95'];return f'$[{lo:.5f}, {hi:.5f}]$'
rows=[]
for ds,label in [('hotpot400','HotpotQA'),('musique240','MuSiQue'),('2wiki200','2Wiki')]:
 for selector,l,r in pairs:
  a=mean(g['cells'][m+'/'+ds]['methods'][l]['singleton']['question_mae'] for m in M);b=mean(g['cells'][m+'/'+ds]['methods'][r]['singleton']['question_mae'] for m in M)
  c=g['dataset_level_model_average'][ds]['contrasts'][l+'-minus-'+r];lo,hi=c['question_bootstrap_95']
  rows.append([label,selector,f'{a:.4f}',f'{b:.4f}',f'{100*(b-a)/b:.1f}\\%',f'$[{lo:.4f},{hi:.4f}]$'])
table('generalization','Four-reader averages at 512 tokens, before rescaling. CI is for frozen-minus-recomputed question-average MAE; negative favors frozen deletion.','generalization','llrrrr','Dataset & Selector & Frozen & Recomputed & Reduction & 95\\% CI',rows)
rows=[]
for ds,label in [('musique','MuSiQue'),('2wiki','2Wiki')]:
 for selector,l,r in pairs:
  vals=[]
  for metric in ('uncalibrated_question_mae','rescaled_question_mae'):
   a=mean(f['cells'][m+'/'+ds]['budgets']['512'][l][metric] for m in FM);b=mean(f['cells'][m+'/'+ds]['budgets']['512'][r][metric] for m in FM);vals.extend([a,b,100*(b-a)/b])
  uf,ur,ug,cf,cr,cg=vals;rows.append([label,selector,f'{uf:.5f}',f'{ur:.5f}',f'{ug:.2f}\\%',f'{cf:.5f}',f'{cr:.5f}',f'{cg:.2f}\\%'])
table('fresh_primary','Same fresh-cohort two-reader averages at 512 tokens. U: unscaled, C: rescaled; F: frozen, R: recomputed. Reductions use ratios of averaged MAEs.','fresh','llrrrrrr','Dataset & Selector & U-F & U-R & U gain & C-F & C-R & C gain',rows)
rows=[]
for ds,label in [('musique','MuSiQue'),('2wiki','2Wiki')]:
 c=f['dataset_model_average'][ds]['contrasts']['512']
 for s in ('bm25','recomp'):
  for suffix,comparison in [('recomputed','Recomputed'),('zero','Zero')]:
   x=c[s+'_cal_frozen_minus_'+suffix];rows.append([label,s.upper(),comparison,f"${x['mean']:.5f}$",interval(x)])
table('primary_contrasts','Primary rescaled two-reader differences at 512 tokens. Every contrast is frozen minus the named comparator. Both all-settings acceptance criteria are unmet.','contrasts','lllrr','Dataset & Selector & Comparator & MAE difference & 95\\% CI',rows)
rows=[]
for ds,label in [('musique','MuSiQue'),('2wiki','2Wiki')]:
 for b in ('256','512','1024','2048'):
  c=f['dataset_model_average'][ds]['contrasts'][b];vals=[]
  for s in ('bm25','recomp'):
   x=c[s+'_cal_frozen_minus_recomputed'];vals.append(f"${x['mean']:.5f}$ "+interval(x))
  rows.append([label,b,*vals])
table('budgets','Rescaled frozen-minus-recomputed MAE at every budget, with 95\\% paired intervals. Only 512 tokens is primary.','budgets','llrr','Dataset & Tokens & BM25 difference [95\\% CI] & RECOMP difference [95\\% CI]',rows)
rows=[]
for model,label in [('qwen7','Qwen7'),('mistral7','Mistral7')]:
 for ds,dlabel in [('musique','MuSiQue'),('2wiki','2Wiki')]:
  v=f['cells'][model+'/'+ds]['replacement_controls'];vals=[]
  for s in ('bm25','recomp'):
   x=v[s]['actual_minus_donor_absolute_raw_effect_error'];vals.append(f"${x['mean']:.4f}$ $["+','.join(f'{z:.4f}' for z in x['stratified_question_bootstrap_95'])+']$')
  rows.append([label,dlabel,*vals])
table('donors','Matched-length controls: actual-minus-donor absolute raw-effect error at 512 tokens. All intervals include zero. Each cell uses 240 questions; effects are unscaled.','donors','llrr','Reader & Dataset & BM25 difference [95\\% CI] & RECOMP difference [95\\% CI]',rows)
rows=[]
for model,label in [('qwen7','Qwen7'),('mistral7','Mistral7')]:
 for ds,dlabel in [('musique','MuSiQue'),('2wiki','2Wiki')]:
  cell=f['cells'][model+'/'+ds];b=cell['budgets']['512']
  vals=[]
  for _,left,right in pairs:
   vals.append(f"{b[left]['dev_fitted_nonnegative_scale']:.5f} / {b[right]['dev_fitted_nonnegative_scale']:.5f}")
  rows.append([label,dlabel,*vals,f"{cell['zero_question_mae']:.5f}"])
table('scales','Development-fitted coefficients at 512 tokens, frozen / recomputed. Zero MAE is measured on test questions and does not depend on compression budget.','scales','llrrr','Reader & Dataset & BM25 coefficients & RECOMP coefficients & Zero MAE',rows)
provenance={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in inputs.items()}
for ds in ('musique','2wiki'):
 for selector in ('bm25','recomp'):
  rows=[]
  for budget in ('256','512','1024','2048'):
   c=f['dataset_model_average'][ds]['contrasts'][budget][selector+'_cal_frozen_minus_recomputed'];lo,hi=c['stratified_question_bootstrap_95'];v=c['mean']
   rows.append(f'{budget} {v:.17g} {v-lo:.17g} {hi-v:.17g}')
  (P/'data'/f'budget_{ds}_{selector}.dat').write_text('budget mean errlo errhi\n'+'\n'.join(rows)+'\n')
(P/'aggregate_hashes.json').write_text(json.dumps(provenance,indent=2)+'\n')
print('Generated six exact-data paper tables')
