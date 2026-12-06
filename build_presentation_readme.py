r"""Build the final academic README, report and complete numerical appendix from frozen aggregates."""
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT=Path(__file__).resolve().parent
MODELS=('qwen7','llama8','mistral7','qwen14')
DATASETS=('hotpot400','musique240','2wiki200')
NAMES={'qwen7':'Qwen2.5-7B','llama8':'Llama3.1-8B','mistral7':'Mistral7B-v0.3','qwen14':'Qwen2.5-14B',
       'hotpot400':'Hotpot (400)','musique240':'MuSiQue (240)','2wiki200':'2Wiki (200)'}
POLICIES=('bm25_frozen','bm25_fixed_rank','bm25_refitted','recomp_frozen','recomp_repacked')
SHORT=('BM25 frozen','BM25 fixed refill','BM25 recomputed','RECOMP frozen','RECOMP repacked')


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+
                     ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])


def generalization_tables():
    source=ROOT/'research/v4/GENERALIZATION_RESULTS.json';r=json.loads(source.read_text())
    assert len(r['cells'])==12 and all(c['complete'] for c in r['cells'].values())
    pairs=[('BM25','bm25_frozen','bm25_refitted'),('RECOMP','recomp_frozen','recomp_repacked')]
    mean_rows=[];mean_ci_rows=[]
    for dataset in DATASETS:
        for label,left,right in pairs:
            f=mean(r['cells'][model+'/'+dataset]['methods'][left]['singleton']['question_mae'] for model in MODELS)
            d=mean(r['cells'][model+'/'+dataset]['methods'][right]['singleton']['question_mae'] for model in MODELS)
            c=r['dataset_level_model_average'][dataset]['contrasts'][left+'-minus-'+right]
            lo,hi=c['question_bootstrap_95'];assert hi<0
            mean_rows.append([NAMES[dataset],label,f'{f:.4f}',f'{d:.4f}',f'{100*(d-f)/d:.1f}%',f'[{lo:.4f}, {hi:.4f}]'])
            mean_ci_rows.append([NAMES[dataset],label,f'{c["mean"]:.5f}',f'[{lo:.5f}, {hi:.5f}]'])
    reductions=[]
    for model in MODELS:
        row=[NAMES[model]]
        for dataset in DATASETS:
            c=r['cells'][model+'/'+dataset];values=[]
            for _,left,right in pairs:
                f=c['methods'][left]['singleton']['question_mae'];d=c['methods'][right]['singleton']['question_mae']
                uncertain=c['contrasts'][left+'-minus-'+right]['question_bootstrap_95'][1]>=0
                values.append(f'{100*(d-f)/d:.1f}%'+('†' if uncertain else ''))
            row.append(' / '.join(values))
        reductions.append(row)
    appendix=['# Complete Numerical Results','', 'The following tables preserve the four-reader generalization study and earlier historical controls. Main source: b11f39e; repaired CPU review 8951475. Displayed values are rounded; the [aggregate JSON](v4/GENERALIZATION_RESULTS.json) retains full precision.','',
      '## 1. Primary four-reader paired contrasts','',table(['Dataset','Selector','Frozen-minus-recomputed MAE','95% question-bootstrap CI'],mean_ci_rows),'',
      'All six intervals favor frozen deletion. They average fixed readers within each shared question, then resample questions. This is a statement about these readers/datasets, not a population of architectures. Individual reader contrasts below are exploratory/unadjusted.']
    for group,group_name in [('singleton','Singleton source deletion'),('joint','Two predetermined source-pair deletions per question')]:
        for metric,label,percent in [('question_mae','Question-average MAE',False),('pooled_nmae','Pooled normalized MAE',False),('top_effect_hit_rate','Top-effect recovery (%)',True)]:
            rows=[]
            for model in MODELS:
                for dataset in DATASETS:
                    c=r['cells'][model+'/'+dataset];values=[]
                    for policy in POLICIES:
                        value=c['methods'][policy][group][metric]
                        values.append('' if value is None else f'{value*100:.2f}' if percent else f'{value:.4f}')
                    rows.append([NAMES[model],NAMES[dataset],*values])
            appendix+=['',f'## {group_name}: {label}','',table(['Reader','Dataset',*SHORT],rows)]
            if metric=='pooled_nmae':appendix+=['', 'The all-zero predictor has pooled NMAE 1 on these nonzero-reference aggregates. Pooled weighting differs from the primary per-question MAE when source counts vary.']
            if metric=='top_effect_hit_rate':appendix+=['','Rank diagnostics use the source report’s eligibility rule; denominators can differ from the full cohort. Rank recovery is not answer accuracy.']
    rows=[]
    for model in MODELS:
        for dataset in DATASETS:
            c=r['cells'][model+'/'+dataset];rows.append([NAMES[model],NAMES[dataset],f"{100*c['raw_qa_f1']:.2f}",*[f"{100*c['qa_f1'][s]:.2f}" for s in ('bm25','recomp')]])
    appendix+=['','## Factual answer F1 (%)','',table(['Reader','Dataset','Raw','BM25','RECOMP'],rows),'',
       'Frozen and recomputed policies share the same factual compressed memory and factual answer by construction. These factual QA values are not separate before-deletion gains for frozen versus recomputed policies.']
    rows=[]
    for model in MODELS:
        for dataset in DATASETS:
            c=r['cells'][model+'/'+dataset];rows.append([NAMES[model],NAMES[dataset],*[f"{c['factual_positions'][s]:.1f}" for s in ('raw','bm25','recomp')]])
    appendix+=['','## Mean factual memory positions','',table(['Reader','Dataset','Raw memory','BM25 memory','RECOMP memory'],rows),'',
       'Compressed memory is capped at 512 answerer-token positions. These values exclude the surrounding question/chat prompt and answer continuation.']
    rows=[];qa=[]
    for model in MODELS:
        for dataset in DATASETS:
            c=r['cells'][model+'/'+dataset]
            rows.append([NAMES[model],NAMES[dataset],*[f"{100*c['severe_source_decision_match_to_raw'][p]:.2f}" for p in POLICIES]])
            qa.append([NAMES[model],NAMES[dataset],*[f"{100*c['qa_on_severe_source_deletion'][p]:.2f}" for p in ('raw',)+POLICIES]])
    appendix+=['','## Deletion-answer agreement with raw (%)','',table(['Reader','Dataset',*SHORT],rows),'',
       'Diagnostic deletion chooses the source with greatest absolute raw singleton effect. This severity-selected diagnostic is not prevalence over arbitrary omissions.','',
       '## Answer F1 after that severity-selected deletion (%)','',table(['Reader','Dataset','Raw',*SHORT],qa)]
    contrast_rows=[]
    for model in MODELS:
        for dataset in DATASETS:
            for name,c in r['cells'][model+'/'+dataset]['contrasts'].items():
                lo,hi=c['question_bootstrap_95'];contrast_rows.append([NAMES[model],NAMES[dataset],name,f"{c['mean']:.5f}",f'[{lo:.5f}, {hi:.5f}]'])
    appendix+=['','## All individual-reader paired contrasts','',table(['Reader','Dataset','First minus second','Mean MAE difference','95% question-bootstrap CI'],contrast_rows)]
    legacy=[('Replay prototype: mixed synthetic/facts-page data','RESULTS.md'),
            ('Earliest source-local pilot: unstable small development samples, sum-log-p effects','research/v3/PILOT_REVIEW.md'),
            ('Anchored training: adaptive development, not final confirmation','research/v4/ANCHORED_RESULTS.md'),
            ('Earlier FP32 frontier: Hotpot 96 / MuSiQue 32 per reader','research/v4/FP32_COMPLETE_RESULTS.md'),
            ('Position/replacement ablation: numerical gate failed','research/v4/REPLACEMENT_LAYOUT_RESULTS.md'),
            ('Shared 400-question Hotpot secondary follow-up','research/v4/HELDOUT_FOLLOWUP_RESULTS.md')]
    for title,relative in legacy:
        lines=(ROOT/relative).read_text().splitlines();tables=[];block=[]
        for line in lines+['']:
            if line.startswith('|'):block.append(line)
            elif block:tables.append('\n'.join(block));block=[]
        link=relative[len('research/'):] if relative.startswith('research/') else '../'+relative
        appendix+=['',f'## Historical: {title}','',f'Source and qualifications: [{Path(relative).name}]({link}). These cohorts/targets differ from the main matrix; do not pool them as independent confirmation.','', '\n\n'.join(tables)]
        if 'numerical gate' in title:appendix+=['','Three of 1,440 deletions exceeded the preset equivalence tolerance. Equal-length donor intervals included zero throughout. These are diagnostic measurements, not a validated causal-mechanism result.']
    return '\n'.join(appendix)+'\n'

FINAL_MODELS=('qwen7','mistral7')
FINAL_DATASETS=('musique','2wiki')
BUDGETS=('256','512','1024','2048')
PAIRS=(('BM25','bm25_frozen','bm25_refitted'),('RECOMP','recomp_frozen','recomp_repacked'))
LABELS={**NAMES,'musique':'MuSiQue','2wiki':'2Wiki'}


def ci(c):
    lo,hi=c['stratified_question_bootstrap_95']
    return f"{c['mean']:.5f} [{lo:.5f}, {hi:.5f}]"


def final_tables(x):
    average=[];contrasts=[];readers=[];budgets=[];donors=[];progress=[]
    for model in FINAL_MODELS:
        for dataset in FINAL_DATASETS:
            c=x['cells'][model+'/'+dataset]
            progress.append([LABELS[model],LABELS[dataset],'8/8',c['n_dev'],c['n_test'],'Complete'])
            b=c['budgets']['512'];vals=[]
            for _,left,right in PAIRS:
                f=b[left]['rescaled_question_mae'];r=b[right]['rescaled_question_mae'];vals.append(f'{100*(r-f)/r:.2f}%')
            readers.append([LABELS[model],LABELS[dataset],*vals])
            for selector,v in c['replacement_controls'].items():
                donors.append([LABELS[model],LABELS[dataset],selector.upper(),v['questions'],v['with_new_tokens'],ci(v['actual_minus_donor_absolute_raw_effect_error'])])
    for dataset in FINAL_DATASETS:
        for budget in BUDGETS:
            c=x['dataset_model_average'][dataset]['contrasts'][budget]
            budgets.append([LABELS[dataset],budget,ci(c['bm25_cal_frozen_minus_recomputed']),ci(c['recomp_cal_frozen_minus_recomputed']),ci(c['bm25_cal_frozen_minus_zero']),ci(c['recomp_cal_frozen_minus_zero'])])
            if budget!='512':continue
            for label,left,right in PAIRS:
                vals=[]
                for metric in ('uncalibrated_question_mae','rescaled_question_mae'):
                    f=mean(x['cells'][m+'/'+dataset]['budgets'][budget][left][metric] for m in FINAL_MODELS)
                    r=mean(x['cells'][m+'/'+dataset]['budgets'][budget][right][metric] for m in FINAL_MODELS)
                    vals.extend([f,r,100*(r-f)/r])
                uf,ur,ug,f,r,g=vals
                average.append([LABELS[dataset],label,f'{uf:.5f}',f'{ur:.5f}',f'{ug:.2f}%',f'{f:.5f}',f'{r:.5f}',f'{g:.2f}%'])
                selector=left.split('_')[0]
                contrasts.append([LABELS[dataset],label,ci(c[selector+'_cal_frozen_minus_recomputed']),ci(c[selector+'_cal_frozen_minus_zero']),'Supported' if c[selector+'_cal_frozen_minus_recomputed']['stratified_question_bootstrap_95'][1]<0 else 'Inconclusive'])
    return {
        'averages':table(['Dataset','Selector','Unscaled frozen','Unscaled recomputed','Reduction','Rescaled frozen','Rescaled recomputed','Reduction'],average),
        'contrasts':table(['Dataset','Selector','Frozen − recomputed MAE [95% CI]','Frozen − zero MAE [95% CI]','Cell-level result'],contrasts),
        'readers':table(['Reader','Dataset','BM25 rescaled reduction','RECOMP rescaled reduction'],readers),
        'budgets':table(['Dataset','Budget','BM25 frozen − recomputed [95% CI]','RECOMP frozen − recomputed [95% CI]','BM25 frozen − zero [95% CI]','RECOMP frozen − zero [95% CI]'],budgets),
        'donors':table(['Reader','Dataset','Selector','Questions','With replacement tokens','Actual − donor error [95% CI]'],donors),
        'progress':table(['Reader','Dataset','Shards','Development','Held-out test','Status'],progress)}


def fresh_appendix(x,t):
    lines=['## Final fresh-cohort study','',
      'All 32 full shards, both smokes and final review 8976116 completed. Source b74241d805ce. There are 644 unique questions: 164 development and 480 held-out test. Two readers give 1,288 reader–question evaluations, including 960 held-out reader–question evaluations. Four repeated budgets give 5,152 configurations; these are not independent questions.','',
      t['progress'],'','### Primary 512-token error and rescaling comparison','',t['averages'],'',
      'Percent reductions are ratios of averaged MAEs, not means of reader percentages. Each policy has its own development-fitted nonnegative scale. The unscaled and rescaled columns here use the same fresh cohort; this comparison is distinct from comparing different studies.','',
      '### Primary paired two-reader contrasts','',t['contrasts'],'',
      'Negative differences favor frozen deletion. Intervals average the two fixed readers within each shared test question before stratified bootstrap resampling (5,000 draws, seed 20261124). They condition on development-fitted scales and these fixed readers. They do not estimate uncertainty from new development samples or a population of architectures.','',
      'H1 (all four rescaled frozen-versus-recomputed cells favorable): **criterion unmet**. H2 (all four rescaled frozen-versus-zero cells favorable): **criterion unmet**. MuSiQue BM25 is inconclusive in both contrasts. The three favorable individual cells do not rescue either global conjunction. Individual-cell and secondary intervals are unadjusted for multiple comparisons.','',
      '### Per-reader primary-budget reductions','',t['readers'],'',
      'These percentages are descriptive; pooled two-reader significance is not evidence that every individual-reader interval excludes zero.','',
      '### All budgets: paired two-reader contrasts','',t['budgets'],'',
      'The 512-token comparisons are primary. Budgets 256, 1024 and 2048 are secondary, exploratory and unadjusted. Negative values favor frozen deletion. MuSiQue RECOMP favors recomputation at 256 tokens; both selectors are inconclusive against recomputation on 2Wiki at 2048 tokens. Larger budgets do not imply a monotonic protocol advantage.','']
    for metric,label in [('dev_fitted_nonnegative_scale','Development-fitted nonnegative coefficients'),('uncalibrated_question_mae','Unscaled question-average singleton MAE'),('rescaled_question_mae','Rescaled question-average singleton MAE'),('rescaled_pooled_nmae_vs_zero','Rescaled pooled normalized MAE'),('rescaled_top1_tie_credit','Rescaled top-source tie credit (%)')]:
        rows=[]
        for model in FINAL_MODELS:
            for dataset in FINAL_DATASETS:
                cell=x['cells'][model+'/'+dataset]
                for budget in BUDGETS:
                    values=[]
                    for policy in POLICIES:
                        value=cell['budgets'][budget][policy][metric]
                        values.append('N/A' if value is None else f'{100*value:.2f}' if metric=='rescaled_top1_tie_credit' else f'{value:.5f}')
                    rows.append([LABELS[model],LABELS[dataset],budget,*values])
        lines+=['### '+label,'',table(['Reader','Dataset','Budget',*SHORT],rows),'']
        if metric=='rescaled_pooled_nmae_vs_zero':lines+=['Zero prediction has pooled NMAE 1. Pooled weighting and primary question-average MAE differ when source counts vary.','']
        if metric=='rescaled_top1_tie_credit':lines+=['Fractional credit handles ties. Raw top-effect magnitude must exceed 1e-6; the next table gives denominators. A positive scalar does not change source ordering.','']
    rank=[];coverage=[];zeros=[]
    for model in FINAL_MODELS:
        for dataset in FINAL_DATASETS:
            cell=x['cells'][model+'/'+dataset];zeros.append([LABELS[model],LABELS[dataset],f"{cell['zero_question_mae']:.5f}"])
            for budget in BUDGETS:
                b=cell['budgets'][budget]
                rank.append([LABELS[model],LABELS[dataset],budget,*[b[p]['top1_eligible_questions'] for p in POLICIES]])
                for s in ('bm25','recomp'):
                    v=b[s+'_frozen'];coverage.append([LABELS[model],LABELS[dataset],budget,s.upper(),f"{100*v['omitted_source_fraction']:.2f}",f"{v['mean_abs_raw_effect_on_omitted_sources']:.5f}"])
    lines+=['### Rank diagnostic denominators','',table(['Reader','Dataset','Budget',*SHORT],rank),'',
      '### Zero-effect baseline: question-average MAE','',table(['Reader','Dataset','Zero MAE'],zeros),'',
      'The zero MAE is independent of compression budget because the raw reference is unchanged.','',
      '### Omitted evidence and source coverage','',table(['Reader','Dataset','Budget','Selector','Sources omitted (%)','Mean absolute raw effect on omitted sources'],coverage),'',
      'Coverage is shared by policies with the same selector because factual memory is identical. Frozen effects on omitted sources are exactly zero; omitted sources can still have nonzero raw effects. These are descriptive coverage statistics, not causal explained fractions.','',
      '### Matched-length donor controls at 512 tokens','',t['donors'],'',
      'All eight intervals include zero. Each question contributes one hash-selected eligible deletion per selector. Actual and donor branches share length and compact positions; only newly admitted token content changes. The BM25 actual branch uses fixed-ranking repacking. These controls use unscaled effects, are secondary/unadjusted, and include all test questions, including those admitting no new tokens. Donors are cross-question text, not neutral or guaranteed irrelevant padding. These results do not isolate a pure length effect or establish a replacement-content explanation.','',
      '### Prespecified scope and unavailable measurements','',
      'The final fresh-study aggregate reports singleton error, rescaling, top-source credit, omitted-source coverage and donor controls. It does not report fresh-study generated-answer F1 or joint-deletion accuracy; those are not inferred from likelihood errors. Earlier-study QA and source-pair tables above retain their original scope. The study is complete; no result cells are intentionally pending.','',
      '## Provenance','',
      'Main aggregate SHA256: `'+hashlib.sha256((ROOT/'research/v4/GENERALIZATION_RESULTS.json').read_bytes()).hexdigest()+'`.','',
      'Final fresh-study aggregate SHA256: `'+hashlib.sha256((ROOT/'research/v5/STABILITY_FINAL_RESULTS.json').read_bytes()).hexdigest()+'`.','',
      '[Full final aggregate](v5/STABILITY_FINAL_RESULTS.json) · [Frozen protocol](v5/STABILITY_PROTOCOL.md) · [Runtime pins](v5/STABILITY_RUNTIME.json). Display rounding does not alter interval-based decisions.']
    return '\n'.join(lines)+'\n'


PROJECT_CONCLUSION='The project establishes that the source-removal protocol materially changes attribution fidelity under context compression. The broad unscaled improvement replicates across the tested readers and selectors, but development-only effect rescaling substantially narrows it. The final evidence supports a conditional protocol advantage rather than a universally faithful attribution method, a pairing-specific training breakthrough, or a demonstrated answer-quality or efficiency improvement.'


def main():
    x=json.loads((ROOT/'research/v5/STABILITY_FINAL_RESULTS.json').read_text())
    g=json.loads((ROOT/'research/v4/GENERALIZATION_RESULTS.json').read_text())
    assert x['complete'] and all(c['complete'] and not c['missing_shards'] for c in x['cells'].values())
    assert x['primary_rescaling_robust_gain']=='criterion unmet'
    assert x['primary_absolute_usefulness_vs_zero']=='criterion unmet'
    assert sum(c['available_questions'] for c in x['cells'].values())==1288
    t=final_tables(x)
    appendix=generalization_tables()+ '\n'+fresh_appendix(x,t)
    (ROOT/'research/PRESENTATION_TABLES.md').write_text(appendix)
    first_main=table(['Dataset','Selector','Frozen MAE','Recomputed MAE','Reduction','Paired 95% CI'],[
        [LABELS[d],label,f"{mean(g['cells'][m+'/'+d]['methods'][l]['singleton']['question_mae'] for m in MODELS):.4f}",f"{mean(g['cells'][m+'/'+d]['methods'][r]['singleton']['question_mae'] for m in MODELS):.4f}",f"{100*(1-mean(g['cells'][m+'/'+d]['methods'][l]['singleton']['question_mae'] for m in MODELS)/mean(g['cells'][m+'/'+d]['methods'][r]['singleton']['question_mae'] for m in MODELS)):.1f}%",'['+', '.join(f'{v:.4f}' for v in g['dataset_level_model_average'][d]['contrasts'][l+'-minus-'+r]['question_bootstrap_95'])+']']
        for d in DATASETS for label,l,r in PAIRS])
    phases=table(['Experiment','Scope','Final interpretation'],[
        ['Replay prototype','120 mixed cases; 12 online checks','No established efficiency win over cheap source-ID tracing.'],
        ['Source-local abstractive compression','Early development profiles','No demonstrated advantage over strong lexical selection.'],
        ['Anchored paired-effect training','Three matched-state seeds; 96 development questions','No reliable pairing-specific advantage over unpaired supervision. Earlier unmatched warm-up comparison was confounded.'],
        ['FP32 budget frontier','Hotpot 96; MuSiQue 32 per reader','Larger budgets helped Hotpot, not consistently MuSiQue.'],
        ['Position/replacement diagnostics','Two readers; two benchmarks; 24 questions each','Numerical-equivalence gate failed in 3/1,440 deletions; no accepted pure mechanism claim.'],
        ['Hotpot selection and RECOMP follow-up','Same 400 questions; two readers','Fixed-ranking refill and additional BM25 refitting both raised unscaled error; their relative dominance was unresolved.'],
        ['Four-reader generalization','840 questions; 3,360 reader–question evaluations; 512 tokens','All six primary unscaled reader-average contrasts favored frozen deletion.'],
        ['Fresh rescaling and budgets','644 new questions; 1,288 reader–question evaluations; four budgets','Complete: 32/32 shards. Three of four primary rescaled cells favorable; both all-settings criteria unmet.']])
    short=r'''# Source Influence After Context Compression

Research summary · Final results · 28 November 2026

## Abstract

'''+PROJECT_CONCLUSION+r'''

The completed four-reader study spans HotpotQA, MuSiQue and 2WikiMultihopQA. At 512 tokens, frozen deletion reduces unscaled attribution error by 20.8–26.8% for BM25 and 10.6–13.3% for extractive RECOMP in the four-reader averages. A separate fresh-cohort study evaluates Qwen2.5-7B and Mistral-7B with development-fitted effect rescaling. At its primary 512-token budget, three of four dataset–selector contrasts favor frozen deletion against recomputation and zero prediction. MuSiQue BM25 is inconclusive, so both prespecified all-settings criteria are unmet.

## Measurement and policies

For a fixed answer generated from the full context, source influence is the change in mean answer-token log probability after source deletion. Attribution MAE compares compressed-context effects with this declared full-context reference; lower is better. Frozen deletion removes only the selected chunks of the deleted source. Fixed-ranking refill repacks surviving candidates under their original ordering. Recomputed BM25 refits ranking and packing; extractive RECOMP repacks independently scored sentences. All compressed deletion policies share their original memory and answer target.

![Source-removal protocols](figures/report/method_flow.png)

## Completed experiments

'''+phases+r'''

## Four-reader generalization: unscaled effects

Readers are Qwen2.5-7B, Llama-3.1-8B, Mistral-7B-v0.3 and Qwen2.5-14B. Hotpot contributes 400 questions, MuSiQue 240 and 2Wiki 200. Hotpot is a reused replication cohort; these questions are not counted as new confirmation for each follow-up.

'''+first_main+r'''

Intervals concern paired frozen-minus-recomputed question-average MAE. Negative values favor frozen deletion. Percent reductions use ratios of averaged MAEs. All six reader-average intervals favor frozen deletion. However, frozen pooled normalized error remains worse than zero prediction in 6/12 BM25 and 4/12 RECOMP reader–dataset cells; ranking and deletion-answer diagnostics improve inconsistently.

## Final fresh-cohort study: effect rescaling

Both readers and all 32 full shards completed. The 644 fresh questions comprise 164 development and 480 held-out test questions. The study contains 1,288 reader–question evaluations and 5,152 repeated reader–question–budget configurations. Language-model weights remain fixed. A nonnegative effect scale is fitted separately for each reader, dataset, budget and policy using development questions only. This is effect rescaling, not probability calibration.

'''+t['averages']+r'''

The above before/after rescaling comparison uses the same fresh questions. It does not compare different cohorts.

'''+t['contrasts']+r'''

The intervals average the two fixed readers within question before stratified bootstrap resampling. They condition on the fitted development scales. The primary rule required all four cells to pass: **H1, rescaling-robust gain, was unmet; H2, absolute usefulness against zero, was unmet.** Individual favorable cells are not a substitute for those predefined conjunctions.

![Unscaled and rescaled fresh-cohort contrasts](figures/report/rescaling_results.png)

'''+t['readers']+r'''

Individual-reader percentages are descriptive; two-reader-average significance does not establish significance for every reader separately. Full policy-by-budget MAEs, coefficients, normalized error, rankings, coverage and donor controls appear in the numerical appendix.

## Project-level conclusion

'''+PROJECT_CONCLUSION+r'''

The strongest residual evidence is 2Wiki at 512 tokens: rescaled MAE falls by 9.43% for BM25 and 10.94% for RECOMP in the two-reader averages. MuSiQue RECOMP retains a smaller 1.98% reduction; MuSiQue BM25 is inconclusive. Larger budgets do not yield a monotonic relative advantage, and all eight matched-length donor intervals include zero. A pure replacement-content or context-length mechanism remains unresolved. Factual answer quality is shared between deletion policies by construction, not improved by changing the audit protocol.

## Materials

[Eight-page paper PDF](output/pdf/context_attribution_neurips2025.pdf) · [LaTeX source and previews](paper/neurips2025/README.md) · [Academic report](FINAL_REPORT_DESIGN.md) · [Complete numerical tables and historical controls](research/PRESENTATION_TABLES.md) · [Final fresh-study JSON](research/v5/STABILITY_FINAL_RESULTS.json) · [Four-reader JSON](research/v4/GENERALIZATION_RESULTS.json) · [Frozen fresh-study protocol](research/v5/STABILITY_PROTOCOL.md) · [LaTeX figure sources](figures/report/latex/report_figures.tex)
'''
    (ROOT/'PRESENTATION_README.md').write_text(short)
    # The root README is the project report summary, followed by reproducibility instructions.
    root=short.replace('Research summary · Final results','Project report · Final results')
    root+=r'''
## Reproducibility

The frozen studies record checkpoint revisions, data hashes, source hashes, FP32 runtime settings, source ownership and restart receipts. Repeated factual scores and sampled raw-deletion endpoints passed the numerical gates in the completed final study. The primary metric weights each question equally; pooled normalized error is a separate diagnostic. Raw deletion is an explicitly chosen reference, not ground-truth causal credit or citation correctness. Question-disjointness does not establish absence of source-document, pretraining or selector-training overlap.

```sh
git clone https://github.com/rohitsalla/context-attribution.git
cd context-attribution
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python build_presentation_readme.py
python make_report_figures.py
```

The document builder reads the published aggregate JSON files; it does not rerun models or alter frozen analyses. The figure builder compiles TikZ/PGFPlots and exports PNG/SVG only. It requires Tectonic and PyMuPDF; any compilation intermediate is temporary. The separate paper builder generates the eight-page PDF. Model inference additionally requires the model dependencies, cached pinned weights and the runtime specified in [STABILITY_RUNTIME.json](research/v5/STABILITY_RUNTIME.json). Model weights are not redistributed.

The original replay and training experiments remain archived with their original scopes: [prototype](RESULTS.md), [anchored results](research/v4/ANCHORED_RESULTS.md), [FP32 controls](research/v4/FP32_COMPLETE_RESULTS.md), [selection follow-up](research/v4/HELDOUT_FOLLOWUP_RESULTS.md). The fixture backend tests infrastructure and is not research evidence. Official optimized ContextCite and AttriBoT comparisons, independent human audit, and deployment-cost validation were not completed; no efficiency or uniquely correct attribution claim is made.
'''
    (ROOT/'README.md').write_text(root)
    write_report(x,t,first_main,phases)
    print('Updated README.md, PRESENTATION_README.md, FINAL_REPORT_DESIGN.md and research/PRESENTATION_TABLES.md from final aggregates')

REPORT_INTRO_METHOD="## 2. Introduction\n\nContext compression shortens the information supplied to a language model. In an extractive system, a selector chooses sentences from a larger collection of passages and packs them into a limited memory. This changes both the evidence available for answering and the information available for auditing the answer.\n\nA source-deletion audit measures how a fixed answer's score changes when one source is removed. In the full-context setting, the operation removes that source from the supplied passages. A compressed pipeline introduces another choice: remove its selected chunks from the existing memory, or run selection and packing again. Repeated selection may introduce new chunks, displace surviving chunks or change their positions.\n\nFor example, original notes may contain sources A and B. Removing A without replacement leaves B. Repacking may instead leave B and add information from C. Both operations remove A, but they change different model inputs. The question is whether either operation more closely reproduces deletion effects in the full context.\n\nThe full-context effect is a declared reference rather than ground-truth reasoning. A source can support an answer without receiving a large deletion effect, particularly when other passages or the model's stored knowledge supply the same information. Source influence and answer correctness are therefore evaluated separately.\n\n## 3. Related Work\n\nContextCite studies the contribution of supplied context to generated responses [1](https://arxiv.org/abs/2409.00729). AttriBoT approximates leave-one-out influence using caching, hierarchical attribution and proxy models [2](https://arxiv.org/abs/2411.15102). These methods establish the attribution setting and important efficiency baselines. The present results do not establish an efficiency advantage over an optimized AttriBoT implementation.\n\nRECOMP provides extractive and abstractive compressors for retrieval-augmented language models [3](https://arxiv.org/abs/2310.04408). This study uses its released extractive sentence scorer with a source-aware packing adapter. The Attribution–Compression Frontier evaluates citation support against compressed text and retrieved source spans [5](https://arxiv.org/abs/2609.14245). Citation support differs from the fixed-answer likelihood effects measured here.\n\nIntervention choice is also an established concern. ICE shows that explanation evaluations depend on removal and replacement operators [4](https://arxiv.org/abs/2603.18579). Related tool-space work directly compares deleting recorded evidence with rerunning a tool chain [6](https://arxiv.org/abs/2609.34151). Local deletion versus re-execution is not a new distinction in general. The contribution here is a controlled comparison for budgeted evidence selection, with common answer targets and replication across fixed readers, benchmarks and selectors.\n\n## 4. Method\n\n### Reference measurement\n\nFor each question, the reader generates an answer from the full source context. Those answer tokens remain fixed throughout the attribution measurements, even when they do not match the dataset answer. A source effect is the difference in their mean token log probability before and after source removal. The full-context effect provides the reference.\n\nAbsolute differences between compressed and reference effects are averaged over source deletions within a question and then over questions. Lower mean absolute error (MAE) indicates closer agreement with the reference. Singleton deletions define the main metric; two predetermined source-pair deletions per question provide a secondary diagnostic.\n\n### Deletion policies\n\nBoth compressed protocols begin with identical factual memory for a given selector. Frozen deletion removes the selected chunks owned by the deleted source. Recomputed deletion removes the source from the candidate pool and repeats the relevant selection and packing operations. Their original compressed score is therefore shared.\n\n![Source-removal measurements. Each row compares the same answer before and after the indicated operation. The two compressed protocols share their original memory and factual score.](figures/report/method_flow.png)\n\n**Figure 1.** Source-removal measurements. Each row compares the same answer before and after the indicated operation. The two compressed protocols share their original memory and factual score.\n\nBM25 has three evaluated policies: frozen deletion, repacking under the original candidate ranking, and repacking after refitting the ranking. The intermediate policy separates fixed-ranking refill from the additional ranking refit. Extractive RECOMP scores sentences independently; its recomputed policy repacks surviving candidates without a corpus-dependent ranking refit.\n\nA source with no selected chunks has exactly zero frozen effect. This does not establish that its full-context influence is zero. A recomputation effect is not automatically spurious either: it may be appropriate for a system-removal question in which selection is intended to run again.\n\n### Execution and uncertainty\n\nThe main study uses pinned model revisions, FP32 reader and encoder weights, forced math attention, disabled TF32 and explicit causal masks. Repeated factual scores and sampled re-executed raw-deletion endpoints are checked before results are interpreted. Main intervals bootstrap question identities after averaging paired error differences across the four fixed readers. Shared questions across readers are not independent observations.\n\n"
REPORT_EXAMPLES='## 7. Examples\n\nThree Qwen7 cases illustrate relative improvement, individual failure and weak absolute accuracy. Cases were selected by declared median-contrast rules rather than maximum gains. They are illustrations, not estimates of population frequencies. The published records include trace hashes, fixed targets and complete singleton vectors.\n\n**Example A.** The Hotpot question asks, “What was the capital of India when the Taj Mahal was commissioned?” The full-context answer, Agra, matches the dataset answer. Frozen deletion has error 0.124, compared with 0.214 for recomputed selection.\n\n**Example B.** For “Are After Midnight Project and Aaroh both rock bands?”, the full-context model answers UNKNOWN while the dataset answer is yes. Recomputed selection is closer to the reference: 0.393 versus 0.435. An average improvement does not imply a gain on every question.\n\n**Example C.** A MuSiQue question asks which mountain is visible from Portland in the state containing Raven Creek. The model answers Mount Hood; the dataset answer is Tualatin Mountains. Frozen deletion reduces error from 1.848 to 0.342, but zero prediction has still lower error, 0.227. A large relative reduction can coexist with a weak absolute estimate and a mismatch with the dataset answer.\n\n| Example | Frozen MAE | Recomputed MAE | Zero MAE |\n| --- | --- | --- | --- |\n| A | 0.124 | 0.214 | 0.257 |\n| B | 0.435 | 0.393 | 0.347 |\n| C | 0.342 | 1.848 | 0.227 |\n\n**Table 6.** Question-average singleton errors in the examples. Lower is closer to the full-context reference. Zero prediction assigns no influence to every source.\n\n'
REPORT_REFERENCES='## References\n\n1. B. Cohen-Wang, H. Shah, K. Georgiev and A. Madry. *ContextCite: Attributing Model Generation to Context*. 2024. [arXiv:2409.00729](https://arxiv.org/abs/2409.00729).\n\n2. F. Liu, N. Kandpal and C. Raffel. *AttriBoT: A Bag of Tricks for Efficiently Approximating Leave-One-Out Context Attribution*. 2024/2025. [arXiv:2411.15102](https://arxiv.org/abs/2411.15102).\n\n3. F. Xu, W. Shi and E. Choi. *RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation*. 2023. [arXiv:2310.04408](https://arxiv.org/abs/2310.04408).\n\n4. A. Basu and P. Chakraborty. *ICE: Intervention-Consistent Explanation Evaluation with Statistical Grounding for LLMs*. 2026. [arXiv:2603.18579](https://arxiv.org/abs/2603.18579).\n\n5. D. Mody. *The Attribution-Compression Frontier in Retrieval-Augmented Generation*. 2026. [arXiv:2609.14245](https://arxiv.org/abs/2609.14245).\n\n6. X. Zhang et al. *Self-Evolving Agents via Likelihood-Guided Tool-Space Optimization*, Appendix E.3. 2026. [arXiv:2609.34151](https://arxiv.org/abs/2609.34151).\n\n'


def write_report(x,t,first_main,phases):
    report=r'''# Source Influence After Context Compression

**Frozen Deletion, Effect Rescaling, and the Limits of Attribution Fidelity**

Final research report · 28 November 2026

## 1. Overview

'''+PROJECT_CONCLUSION+r'''

In the four-reader generalization study, frozen deletion lowered unscaled source-effect MAE in all six primary dataset–selector comparisons at a 512-token budget. The reductions were 20.8–26.8% for BM25 and 10.6–13.3% for extractive RECOMP. The prospective fresh-cohort study then evaluated development-only effect rescaling on two fixed readers and two datasets. At 512 tokens, three of four rescaled comparisons favored frozen deletion against both recomputation and zero prediction. MuSiQue BM25 remained inconclusive. Consequently, both predefined all-settings acceptance criteria were unmet.

The final result is a replicated intervention-protocol effect with a limited rescaling-robust advantage. It is not evidence of improved answer accuracy, uniquely correct causal source credit, or a pairing-specific training benefit. All 32 final GPU shards, both model smokes and the frozen final analysis completed successfully. There are no pending final-study result cells.

'''+REPORT_INTRO_METHOD+r'''
### Formal target and development-only rescaling

Let \(C\) denote the supplied sources, \(D_i C\) remove source \(i\), and \(y=(y_1,\ldots,y_T)\) be the fixed answer generated from the raw factual context. The question and chat template are held fixed. Define

$$
s_\theta(y;C)=\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(y_t\mid C,y_{<t}),\qquad
\delta_i^{\mathrm{raw}}=s_\theta(y;C)-s_\theta(y;D_iC).
$$

For selector \(S_b\) with token budget \(b\), frozen removal \(F_i\) retains surviving factual chunks, while recomputation applies selection to the surviving source pool:

$$
\delta_i^{F}=s_\theta(y;S_b(C))-s_\theta(y;F_i(S_b(C))),\qquad
\delta_i^{R}=s_\theta(y;S_b(C))-s_\theta(y;S_b(D_iC)).
$$

The primary error first averages singleton absolute discrepancies within a question and then averages questions. A separate nonnegative scale is fitted for each reader, dataset, budget and policy:

$$
\widehat\alpha_p=\arg\min_{\alpha\geq0}\frac{1}{|\mathcal D_{\mathrm{dev}}|}
\sum_{q\in\mathcal D_{\mathrm{dev}}}\frac{1}{n_q}\sum_{i=1}^{n_q}
\left|\alpha\delta_{qi}^{p}-\delta_{qi}^{\mathrm{raw}}\right|.
$$

The weighted-median solution permits shrinkage, zero prediction and upscaling; it does not constrain the coefficient to be at most one. No test effects are used to fit coefficients. Fitting uses raw-context development effects, so it is not a cost-free deployment procedure or language-model probability calibration. A positive scalar changes magnitudes without improving source ordering.

## 5. Experiments and Results

### 5.1 Experimental history

'''+phases+r'''

Earlier adaptive development experiments, reused Hotpot follow-ups, and prospective fresh cohorts retain separate evidential status. Their measurements are not pooled into a single independent confirmation count. Across the two principal matrices there are 4,648 reader–question evaluations; this includes repeated readers, reused Hotpot questions and fresh-study development examples, and is not a count of independent held-out observations.

### 5.2 Four-reader generalization at 512 tokens

The fixed readers are Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and Qwen2.5-14B-Instruct, spanning three model families. The cohorts contain HotpotQA 400, MuSiQue 240 and 2Wiki 200 questions: 840 questions and 3,360 reader–question evaluations. Hotpot is a reused replication cohort. Both selectors use the same 512-token answerer-position cap.

'''+first_main+r'''

**Table 1.** Four-reader mean singleton MAE before effect rescaling. The paired interval is for frozen-minus-recomputed error. All six primary intervals favor frozen deletion. Reductions are ratios of averaged MAEs, not averages of percentages.

![Four-reader unscaled results](figures/report/completed_results.png)

**Figure 2.** The original four-reader study. Negative paired differences favor frozen deletion; the zero vertical line indicates equal protocol error, not zero-effect prediction. The numerical appendix contains all per-reader errors, paired contrasts, source-pair results, answer F1 and ranking diagnostics.

### 5.3 Fresh-cohort rescaling study

The new cohorts contain MuSiQue 324 questions (84 development, 240 held-out test) and 2Wiki 320 (80 development, 240 held-out test). Normalized questions were excluded against the project's existing data before selection. Source-document overlap, pretraining overlap and complete selector-training overlap were not audited. The two fixed readers, Qwen7 and Mistral7, were evaluated at 256, 512, 1024 and 2048 tokens. The resulting 1,288 reader–question evaluations include 328 development and 960 held-out evaluations; the 5,152 repeated budget configurations are not independent samples.

![Development-only effect rescaling](figures/report/calibration_flow.png)

**Figure 3.** Development-only scale fitting and held-out evaluation in the completed study. Model parameters remain unchanged.

'''+t['progress']+r'''

**Table 2.** Final completion. Both smokes, all 32 full GPU shards, the intermediate MuSiQue review and final review succeeded. Planned prelimit checkpoint requeues resumed completed questions; no unresolved process failures were found. Frozen source, runtime and cohort checks passed.

'''+t['averages']+r'''

**Table 3.** Same-cohort unscaled and rescaled error at the primary 512-token budget, averaged across the two fixed readers. Rescaling sharply reduces the apparent MuSiQue advantage. The remaining relative reductions are 0.52% BM25 and 1.98% RECOMP on MuSiQue, versus 9.43% BM25 and 10.94% RECOMP on 2Wiki. The 0.52% point reduction is not statistically conclusive.

'''+t['contrasts']+r'''

**Table 4.** Prespecified two-reader primary contrasts. Values are paired mean differences with two-sided 95% stratified question-bootstrap intervals. Negative values favor frozen deletion. Intervals condition on fitted scales and the fixed readers. MuSiQue BM25 includes zero against both comparators. The other three cells favor frozen deletion against recomputation and zero prediction.

The H1 criterion required all four rescaled frozen-minus-recomputed upper interval bounds below zero. H2 separately required all four frozen-minus-zero upper bounds below zero. **Both global criteria were unmet.** Favorable individual cells are conditional findings, not a replacement acceptance rule.

![Unscaled and rescaled contrasts on the same fresh cohorts](figures/report/rescaling_results.png)

**Figure 4.** Primary contrasts before and after development-only rescaling, using identical fresh test questions. Rescaled intervals are narrower than unscaled intervals, but MuSiQue BM25 still crosses zero. Horizontal scales differ between panels and are explicitly labelled.

'''+t['readers']+r'''

**Table 5.** Per-reader descriptive rescaled reductions at 512 tokens. A two-reader average result does not establish that every individual-reader interval excludes zero.

### 5.4 Budgets and absolute fidelity

'''+t['budgets']+r'''

**Table 6.** All four budgets, with paired two-reader differences and 95% intervals. Only 512 tokens is primary; the remaining budget analyses are secondary, exploratory and unadjusted for multiple comparisons. This table also reports the separate zero-effect baseline rather than equating relative improvement with absolute usefulness.

![Rescaled protocol differences across budgets](figures/report/budget_results.png)

**Figure 5.** Rescaled frozen-minus-recomputed error across budgets. Smaller absolute error at a larger budget does not imply a larger advantage over recomputation. At 256 tokens MuSiQue RECOMP favors recomputation; at 2048 tokens both 2Wiki protocol intervals include zero, although frozen effects outperform zero prediction in absolute error.

### 5.5 Refilling, reranking and matched-length controls

On the shared 400-question Hotpot follow-up, fixed-ranking refill increased unscaled BM25 MAE by 0.1253 for Qwen and 0.0429 for Llama. Additional ranking refitting increased it by 0.0596 and 0.0411. Each increase had a paired interval excluding zero. The direct refill-minus-refit contrasts included zero, leaving their relative dominance unresolved. These are secondary analyses on reused questions, not prospective evidence for a pure replacement mechanism. Fixed-ranking refill can add evidence, displace surviving chunks and change attended length and positions.

'''+t['donors']+r'''

**Table 7.** Final fresh-study matched-length controls at 512 tokens. Actual-minus-donor absolute raw-effect error uses unscaled effects and one predetermined source deletion per test question and selector. All eight intervals include zero. Branch length and compact positions are matched while newly admitted content changes. Donors are cross-question text and are not guaranteed neutral or irrelevant. The evidence does not isolate a pure length effect or demonstrate that replacement content explains the fidelity gap.

## 6. Findings and Limitations

The broad unscaled result replicates across four fixed readers, three benchmarks and two selectors. However, the fair comparison after development-only effect rescaling is materially narrower. MuSiQue recomputation coefficients are close to zero at the primary budget, indicating that much of the unscaled comparison concerns effect magnitude mismatch. This observation does not prove a complete causal explanation of the original gain. Residual rescaled benefits remain on 2Wiki and for MuSiQue RECOMP.

Absolute quality remains a separate requirement. In the original generalization matrix, frozen pooled NMAE exceeds zero prediction in six of twelve BM25 cells and four of twelve RECOMP cells. In the fresh rescaled study, three primary two-reader cells improve over zero in question-average MAE, but MuSiQue BM25 is inconclusive. Pooled source weighting and equal-question weighting are different estimands. Lower error does not consistently imply better top-source ranking, and positive scaling cannot change rankings.

The intervention contract defines the target. Full-context singleton deletion is not a unique allocation of causal responsibility: redundant evidence, model prior knowledge and incorrect raw answers can yield unintuitive effects. Recomputed deletion may be appropriate when the question concerns removing a source from an end-to-end system that should reselect evidence. Frozen deletion concerns retained factual memory. These interventions should not be described as interchangeable.

Factual compressed answers are identical between deletion policies because their original memory is shared. No downstream answer-quality gain is established by changing the audit protocol. Fresh-study generated-answer F1 and source-pair error are not reported by the frozen final aggregate and are not inferred from likelihood measurements. No optimized official ContextCite/AttriBoT efficiency comparison or independent human audit was completed. Development labels for rescaling require raw intervention measurements.

The reader population is fixed. Intervals resample test questions, not model architectures, and condition on the fitted scales rather than resampling development fitting. The RECOMP checkpoint was trained on Natural Questions; source or training overlap is not fully excluded. Earlier positional diagnostics failed numerical-equivalence checks, and final donor controls are inconclusive. Neither study establishes a pure positional, context-length or replacement-content mechanism.

'''+REPORT_EXAMPLES+r'''
## 8. Conclusion and End Note

'''+PROJECT_CONCLUSION+r'''

A defensible project-level claim is that context-compression audits must specify whether source deletion freezes or recomputes evidence selection, and must report both effect rescaling and an absolute zero-effect baseline. The final study supports a small MuSiQue RECOMP advantage and stronger 2Wiki advantages at the primary budget, while rejecting neither equality nor meaningful alternatives for MuSiQue BM25. The prespecified universal criteria were not met. Pairing-specific training and mechanism claims remain unestablished.

The project is complete as an empirical evaluation with reproducible positive and negative findings. This report does not claim a guaranteed publication outcome or a generally superior attribution algorithm.

'''+REPORT_REFERENCES+r'''
## Supplementary material

[Eight-page paper PDF](output/pdf/context_attribution_neurips2025.pdf) · [LaTeX source and previews](paper/neurips2025/README.md) · [Complete numerical appendix](research/PRESENTATION_TABLES.md) · [Final aggregate JSON](research/v5/STABILITY_FINAL_RESULTS.json) · [Four-reader aggregate](research/v4/GENERALIZATION_RESULTS.json) · [Traceable examples](research/REPORT_EXAMPLES.json) · [Frozen protocol](research/v5/STABILITY_PROTOCOL.md) · [Editable LaTeX figures](figures/report/latex/report_figures.tex)

## Complete Numerical Tables

The following appendix reproduces the main, historical and final fresh-study tables. Historical controls retain their original cohort, target and numerical qualifications. Displayed precision is rounded; machine-readable aggregates retain full precision.

'''
    appendix=(ROOT/'research/PRESENTATION_TABLES.md').read_text().split('\n',1)[1]
    # Rebase appendix links from research/ to the report's repository root.
    import re
    def rebase(match):
        label,target=match.groups()
        if target.startswith(('https://','http://','#','/')):return match.group(0)
        target=target[3:] if target.startswith('../') else 'research/'+target
        return '['+label+']('+target+')'
    appendix=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',rebase,appendix)
    appendix=re.sub(r'^(#{2,}) ',r'#\1 ',appendix,flags=re.MULTILINE)
    report=report.replace(chr(92)+'(', '$').replace(chr(92)+')', '$')
    (ROOT/'FINAL_REPORT_DESIGN.md').write_text(report+appendix)


if __name__=='__main__':main()
