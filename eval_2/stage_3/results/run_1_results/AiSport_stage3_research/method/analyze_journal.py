"""Read-only analysis; run python analyze.py /path/to/full.jsonl --out ./analysis_output"""
import argparse,json,re,itertools,math,collections
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('log',type=Path);p.add_argument('--out',type=Path,default=Path(__file__).parent);a=p.parse_args();o=a.out;o.mkdir(parents=True,exist_ok=True)
events=[json.loads(x) for x in a.log.read_text(encoding='utf-8-sig').splitlines() if x.strip()];m=events[0];plan=[x['modes'] for x in events if x['event']=='plan'][-1];q=[x for x in events if x['event']=='question'];d=pd.DataFrame(q);keys=['tag','mode'];assert not d.duplicated(keys+['index']).any();assert set(map(tuple,d[keys+['index']].values))=={(t,mode,i) for t,ms in plan.items() for mode in ms for i in range(1,len(m['questions'])+1)}
d['ok']=d.status.eq('OK');d['graph']=d.graph_verified.eq(True);d['sql']=d.sql_executed.eq(True);d['adapter']=d.tag.map(lambda x:m['profiles'][x]['adapter']);d['timeout']=d.status.eq('TIMEOUT');d['error_flag']=d.status.eq('ERROR');d['fail']=d.status.eq('FAIL');d['retry']=d.attempts.map(len)-1;d['time_floor']=d.seconds;d.loc[d.timeout,'time_floor']=d.loc[d.timeout,'tag'].map(lambda t:m['profiles'][t]['graph_timeout_s']);d['tokens']=d.prompt_tokens+d.completion_tokens;d['token_observed']=d.tokens.notna();d['category']=pd.cut(d['index'],[0,5,9,15],labels=['Q01–05 counts','Q06–09 player goals','Q10–15 categorical filters']);d['answer_len']=d.answer.fillna('').map(lambda s:len(str(s)));d['reason_marker']=d.answer.fillna('').str.contains(r'(?i)(?:<think>|</think>|^okay\b|^хорошо,|^let me\b|^так,\s*(пользователь|нужно|давайте)|^the user (asked|wants))',regex=True);d['tool_count']=d.tool_path.map(lambda x:len(x) if isinstance(x,list) else np.nan);d['schema_call']=d.tool_path.map(lambda x:isinstance(x,list) and 'get_schema_from_db' in x);d['player_call']=d.tool_path.map(lambda x:isinstance(x,list) and 'find_player' in x);d['query_present']=d['query'].fillna('').ne('');d['empty_answer']=d.answer.fillna('').str.strip().eq('');d['final_answer_empty_returned']=d.empty_answer&d.graph_returned.eq(True)
def err(r):
 if r.status=='TIMEOUT':return 'timeout'
 if r.status=='ERROR':return str(r.error).split(':')[0]
 if r.status=='OK':return 'SQL result matches'
 if not r.query_present:return 'FAIL no logged SQL'
 if not r.sql:return 'FAIL SQL not confirmed executed'
 if not r.graph:return 'FAIL executed; required route not verified'
 return 'FAIL executed; route verified; wrong rows'
d['error_class']=d.apply(err,axis=1)
def fam(t):
 s=t.split(':')[0];return re.sub(r'(?i)-GGUF$','',s)
# Only nominal model size parsed from tags; not verified installed parameter count.
def nominal(t):
 if 'gemma4:e4b' in t:return 4.
 if 'granite4:tiny-h' in t:return np.nan
 if 'phi4-mini:latest' in t:return np.nan
 if 'Nemotron-3.5-Bolt-E4B' in t:return 4.
 if 'Nemotron-3.5-Bolt-E2B' in t:return 2.
 z=re.search(r'(?i)(?<![\d.])(\d+(?:\.\d+)?)b(?![a-z])',t);return float(z.group(1)) if z else np.nan
def base(t):
 if t.startswith(('granite4.2:','qwen2.5-coder:')):return t.split(':')[0]+':'+str(nominal(t))
 return fam(t)
d['family']=d.tag.map(base);d['nominal_b']=d.tag.map(nominal)
loads=[]
for x in events:
 if x['event']!='load':continue
 s=x['text'];r={k:x[k] for k in keys};r['load_text']=s
 for col,pattern in {'cpu_mean_pct':r'проц среднее (\d+)%','cpu_peak_pct':r'проц среднее \d+% пик (\d+)%','ram_peak_gib':r'озу пик \d+% \(([\d.]+)/','gpu_mean_pct':r'видеокарта среднее (\d+)%','vram_peak_mib':r'видеопамять пик (\d+)/','gpu_size_share_pct':r'слои CPU/GPU \d+%/(\d+)%'}.items():
  match=re.search(pattern,s);r[col]=float(match[1]) if match else np.nan
 z=re.search(r'ollama вес ([\d.]+) (ГБ|МБ)',s);r['ollama_loaded_gb']=float(z[1])*(.001 if z[2]=='МБ' else 1) if z else np.nan;loads.append(r)
l=pd.DataFrame(loads).drop_duplicates(keys,keep='last');
def summarize(g):
 r={'n':len(g),'ok':g.ok.sum(),'accuracy_pct':100*g.ok.mean(),'graph_verified':g.graph.sum(),'sql_executed':g.sql.sum(),'fail':g.fail.sum(),'error':g.error_flag.sum(),'timeout':g.timeout.sum(),'retries':g.retry.sum(),'time_n':g.seconds.count(),'time_mean_logged':g.seconds.mean(),'time_floor_mean':g.time_floor.mean(),'time_floor_median':g.time_floor.median(),'time_floor_p90':g.time_floor.quantile(.9),'time_floor_max':g.time_floor.max(),'time_floor_std':g.time_floor.std(),'warm_mean_floor':g.loc[g['index']!=1,'time_floor'].mean(),'first_seconds':g.loc[g['index']==1,'time_floor'].mean(),'ok_mean_seconds':g.loc[g.ok,'seconds'].mean(),'token_n':g.tokens.count(),'prompt_mean':g.prompt_tokens.mean(),'completion_mean':g.completion_tokens.mean(),'tokens_mean':g.tokens.mean(),'tokens_median':g.tokens.median(),'ok_tokens_mean':g.loc[g.ok,'tokens'].mean(),'tokens_per_ok':g.tokens.sum()/g.ok.sum() if g.tokens.notna().all() and g.ok.sum() else np.nan,'steps_mean':g.steps.mean(),'tools_mean':g.tool_count.mean(),'schema_calls':g.schema_call.sum(),'reason_markers':g.reason_marker.sum(),'answer_chars_mean':g.answer_len.mean(),'empty_returned':g.final_answer_empty_returned.sum(),'hard_ok':g.loc[g['index']>=10,'ok'].sum()};return pd.Series(r)
s=d.groupby(keys,sort=False).apply(summarize,include_groups=False).reset_index().merge(l,on=keys,how='left');s['adapter']=s.tag.map(lambda t:m['profiles'][t]['adapter']);s['family']=s.tag.map(base);s['nominal_b']=s.tag.map(nominal);s['num_ctx']=s.tag.map(lambda t:m['profiles'][t]['num_ctx']);s['num_predict']=s.tag.map(lambda t:m['profiles'][t]['num_predict']);s['timeout_s']=s.tag.map(lambda t:m['profiles'][t]['graph_timeout_s']);s['unload_each_question']=s.tag.map(lambda t:m['profiles'][t]['unload_each_question']);s['eof_retries']=s.tag.map(lambda t:m['profiles'][t]['eof_retries']);s['label']=s.tag.str.replace('hf.co/','',regex=False)+' ['+s['mode']+']';s=s.sort_values(['ok','time_floor_mean'],ascending=[False,True]);
def save(df,name):df.to_csv(o/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6g')
save(s,'configurations');save(d.drop(columns=['attempts','nodes','required_tools','tool_path']),'questions');save(d.groupby('index').apply(summarize,include_groups=True).reset_index(),'by_question');save(d.groupby('category',observed=True).apply(summarize,include_groups=False).reset_index(),'by_category');save(d.groupby('adapter').apply(summarize,include_groups=False).reset_index(),'by_adapter');save(d.groupby(['tag','mode','error_class']).size().rename('n').reset_index(),'errors');save(d.groupby(['tag','mode','category'],observed=True).apply(summarize,include_groups=False).reset_index(),'by_config_category');save(d.assign(path=d.tool_path.map(lambda t:' > '.join(t) if isinstance(t,list) else '[missing]')).groupby(['tag','mode','path']).size().rename('n').reset_index(),'paths')
# full pairwise comparison by question, no zero imputation for missing tokens.
def compare(t1,m1,t2,m2):
 x=d[(d.tag==t1)&(d['mode']==m1)].set_index('index').sort_index();y=d[(d.tag==t2)&(d['mode']==m2)].set_index('index').sort_index();r={'tag_a':t1,'mode_a':m1,'tag_b':t2,'mode_b':m2,'ok_a':x.ok.sum(),'ok_b':y.ok.sum(),'accuracy_delta_pp':100*(y.ok.mean()-x.ok.mean()),'relative_accuracy_pct':100*(y.ok.mean()/x.ok.mean()-1) if x.ok.mean() else np.nan,'improved':(~x.ok&y.ok).sum(),'worsened':(x.ok&~y.ok).sum(),'graph_delta':y.graph.sum()-x.graph.sum(),'error_timeout_delta':(y.error_flag|y.timeout).sum()-(x.error_flag|x.timeout).sum(),'profile_equal':m['profiles'][t1]==m['profiles'][t2],'effective_profile_equal':{k:v for k,v in m['profiles'][t1].items() if k not in ('file','basis')}=={k:v for k,v in m['profiles'][t2].items() if k not in ('file','basis')}};n=r['improved']+r['worsened'];r['mcnemar_p']=stats.binomtest(r['improved'],n,.5).pvalue if n else 1.
 for col in ['time_floor','seconds','prompt_tokens','completion_tokens','tokens','steps','tool_count','answer_len']:
  u,v=x[col].align(y[col]);k=u.notna()&v.notna();u=u[k];v=v[k];delta=v-u;r[col+'_n']=len(u);r[col+'_a']=u.mean();r[col+'_b']=v.mean();r[col+'_delta']=delta.mean();r[col+'_pct']=100*(v.mean()/u.mean()-1) if len(u) and u.mean()!=0 else np.nan;r[col+'_median_delta']=delta.median()
  if col=='time_floor':r['wilcoxon_time_p']=stats.wilcoxon(u,v).pvalue if len(u) and (delta!=0).any() else 1.
 for col in ['vram_peak_mib','ram_peak_gib','gpu_size_share_pct','ollama_loaded_gb']:
  u=s.loc[(s.tag==t1)&(s['mode']==m1),col].iloc[0];v=s.loc[(s.tag==t2)&(s['mode']==m2),col].iloc[0];r[col+'_a']=u;r[col+'_b']=v;r[col+'_delta']=v-u
 return r
def holm(z):
 vals=np.asarray(z);order=np.argsort(vals);res=np.empty(len(vals));res[order]=np.minimum(1,np.maximum.accumulate(vals[order]*(len(vals)-np.arange(len(vals)))));return res
reason=pd.DataFrame([compare(t,'off',t,'on') for t,ms in plan.items() if set(ms)=={'off','on'}]);
# group only within same repo/model name; explicitly group matching granite/coder variants.
quant=[]
for (f,mode),g in s.groupby(['family','mode']):
 for t1,t2 in itertools.combinations(g.tag.unique(),2):
  # require quant-like suffix, excludes ambiguous default latest as pure quant unless flagged
  if t1!=t2:
   # orient by nominal quant level, not effective bits
   def qlevel(t):
    match=re.search(r'(?i)(?:IQ|Q)(\d+)',t.split(':')[-1]);return (int(match[1]) if match else 99,t)
   t1,t2=sorted([t1,t2],key=qlevel);quant.append(compare(t1,mode,t2,mode))
quant=pd.DataFrame(quant)
for x,name in [(reason,'reasoning_pairs'),(quant,'quant_pairs')]:
 for col in ['mcnemar_p','wilcoxon_time_p']:x[col+'_holm']=holm(x[col])
 save(x,name)
# Model-level family average to reduce duplicate configurations, not independent causal sample.
corr=[]
for scope,z in [('config',s),('family_mean',s.groupby('family').mean(numeric_only=True).reset_index())]:
 for x in ['nominal_b','ollama_loaded_gb','gpu_size_share_pct','vram_peak_mib','tokens_mean','steps_mean']:
  for y in ['accuracy_pct','time_floor_mean','completion_mean','graph_verified','error','timeout']:
   k=z[[x,y]].dropna();
   if len(k)<4 or k[x].nunique()<2 or k[y].nunique()<2:continue
   pear=stats.pearsonr(k[x],k[y]);sp=stats.spearmanr(k[x],k[y]);ci=pear.confidence_interval();corr.append(dict(scope=scope,x=x,y=y,n=len(k),pearson=pear.statistic,pearson_p=pear.pvalue,pearson_ci_low=ci.low,pearson_ci_high=ci.high,spearman=sp.statistic,spearman_p=sp.pvalue))
c=pd.DataFrame(corr);c['spearman_p_holm']=holm(c.spearman_p);save(c,'correlations')
for name,cols in [('quality_time',['ok','time_floor_mean']),('quality_memory',['ok','vram_peak_mib']),('quality_time_memory',['ok','time_floor_mean','vram_peak_mib']),('quality_tokens',['ok','tokens_per_ok'])]:
 z=s.dropna(subset=cols).copy();v=z[cols].to_numpy(float);v[:,0]*=-1;keep=[not np.any(np.all(v<=r,axis=1)&np.any(v<r,axis=1)) for r in v];save(z.loc[keep,['tag','mode']+cols], 'pareto_'+name)
# candidate text mismatches for counts: numbers absent, not semantic classifier; 1..9 gold inferred from repeated outputs, not DB snapshot.
gold={1:136,2:4,3:827,4:28,5:1,6:138,7:12,8:22,9:4};d['expected_inferred']=d['index'].map(gold);d['number_present']=d.apply(lambda r:bool(re.search(r'(?<!\d)'+str(int(r.expected_inferred))+r'(?!\d)',str(r.answer))) if pd.notna(r.expected_inferred) else None,axis=1);save(d[d.ok & d.number_present.eq(False)][['tag','mode','index','answer','query','expected_inferred']],'answer_audit_candidates');save(d[d.reason_marker | d.final_answer_empty_returned | d.retry.gt(0) | d.timeout][['tag','mode','index','status','answer_len','reason_marker','empty_answer','retry','error','trace_id']],'anomaly_records')
# statuses by question heatmap
plt.rcParams.update({'font.size':9,'figure.dpi':135});order=list(zip(s.tag,s['mode']));labels=s.label.tolist();z=d.pivot(index=keys,columns='index',values='status').reindex(order);v=z.replace({'OK':0,'FAIL':1,'ERROR':2,'TIMEOUT':3}).to_numpy(float);from matplotlib.colors import ListedColormap
fig,ax=plt.subplots(figsize=(10,17));im=ax.imshow(v,aspect='auto',cmap=ListedColormap(['#2c9d78','#e8b04e','#cc5263','#63558e']),vmin=-.5,vmax=3.5);ax.set_yticks(range(len(labels)),labels,fontsize=6);ax.set_xticks(range(15),range(1,16));ax.set_title('Status by configuration and question (n=1080)');cb=fig.colorbar(im,ax=ax,ticks=range(4),shrink=.4);cb.ax.set_yticklabels(['OK','FAIL','ERROR','TIMEOUT']);fig.tight_layout();fig.savefig(o/'heatmap.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5));b=d.groupby('index')[['ok','graph','sql']].mean()*100;b.plot.bar(ax=ax);ax.set_ylabel('% of 72 configurations');ax.set_xlabel('Question');ax.set_ylim(0,105);fig.tight_layout();fig.savefig(o/'question_accuracy.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5));ax.scatter(s.time_floor_mean,s.accuracy_pct,c=s.vram_peak_mib,cmap='viridis');ax.set_xscale('log');ax.set_xlabel('Mean time, timeout floor (s, log)');ax.set_ylabel('SQL accuracy (%)');fig.colorbar(ax.collections[0],ax=ax,label='Peak VRAM (MiB)');fig.tight_layout();fig.savefig(o/'quality_time.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5));ax.scatter(s.gpu_size_share_pct,s.time_floor_mean,c=s.nominal_b,cmap='plasma');ax.set_yscale('log');ax.set_xlabel('Ollama GPU size share (%)');ax.set_ylabel('Mean time floor (s, log)');fig.colorbar(ax.collections[0],ax=ax,label='Nominal B in tag');fig.tight_layout();fig.savefig(o/'offload.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5));ax.scatter(reason.time_floor_pct,reason.accuracy_delta_pp);ax.axhline(0,color='gray');ax.axvline(0,color='gray');ax.set_xscale('symlog');ax.set_xlabel('ON vs OFF time change (%)');ax.set_ylabel('Accuracy delta (pp)');fig.tight_layout();fig.savefig(o/'reasoning.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5));ax.scatter(quant.time_floor_pct,quant.accuracy_delta_pp);ax.axhline(0,color='gray');ax.axvline(0,color='gray');ax.set_xlabel('B vs A time change (%)');ax.set_ylabel('Accuracy delta (pp)');fig.tight_layout();fig.savefig(o/'quantization.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5));ax.scatter(s.nominal_b,s.accuracy_pct,alpha=.6);ax.set_xlabel('Nominal parameter count from tags (B; unverified)');ax.set_ylabel('SQL accuracy (%)');fig.tight_layout();fig.savefig(o/'nominal_size.png');plt.close(fig)
# additional diagnostics and rankings
for criterion,cols,asc in [('accuracy',['ok','time_floor_mean'],[False,True]),('latency',['time_floor_mean','ok'],[True,False]),('warm_latency',['warm_mean_floor','ok'],[True,False]),('hard_questions',['hard_ok','time_floor_mean'],[False,True]),('graph',['graph_verified','ok','time_floor_mean'],[False,False,True]),('vram',['vram_peak_mib','ok'],[True,False]),('tokens_per_ok',['tokens_per_ok','ok'],[True,False]),('observed_reliability',['error','timeout','time_floor_p90'],[True,True,True])]:
 save(s.dropna(subset=[cols[0]]).sort_values(cols,ascending=asc)[['tag','mode','ok','graph_verified','error','timeout','time_floor_mean','warm_mean_floor','time_floor_p90','hard_ok','vram_peak_mib','token_n','tokens_per_ok']], 'rank_'+criterion)
node=[]
for e in q:
 for name,count in collections.Counter(e.get('nodes',[])).items():node.append(dict(tag=e['tag'],mode=e['mode'],index=e['index'],status=e['status'],node=name,n=count))
save(pd.DataFrame(node),'node_counts')
# Exact lexical checks, not a semantic SQL parser.
filters=d[d['index']>=10].copy();filters['has_goal_type']=filters['query'].fillna('').str.contains(r'(?i)\bgoal_type\b');filters['has_body_part']=filters['query'].fillna('').str.contains(r'(?i)\bbody_part\b');filters['has_open_play_literal']=filters['query'].fillna('').str.contains(r'(?i)open play');filters['lower_or_short_literal']=filters['query'].fillna('').str.contains(r"(?:goal_type|body_part)\s*=\s*'(?:penalty|free kick|open play|head|left foot|right foot|left|right)'",regex=True);save(filters[['tag','mode','index','status','query','has_goal_type','has_body_part','has_open_play_literal','lower_or_short_literal']],'filter_audit')
fig,ax=plt.subplots(figsize=(8,4.5));ax.hist(d.time_floor,bins=np.geomspace(max(.1,d.time_floor.min()),d.time_floor.max()+1,32));ax.set_xscale('log');ax.set_xlabel('Recorded elapsed / timeout floor (s)');ax.set_ylabel('Questions (n=1080)');fig.tight_layout();fig.savefig(o/'latency_distribution.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5));ax.hist(d.tokens.dropna(),bins=25);ax.set_xlabel('Observed input + output tokens');ax.set_ylabel('Questions with telemetry (n=638)');fig.tight_layout();fig.savefig(o/'token_distribution.png');plt.close(fig)
# validate official summary
summ=[x for x in events if x['event']=='summary'][-1];assert all(s.loc[(s.tag==r['tag'])&(s['mode']==r['mode']),'ok'].iloc[0]==r['ok'] for r in summ['passes']);print('Validated',len(d),'questions;',len(s),'configs;',len(quant),'quant pairs;',len(reason),'mode pairs.');print(d.groupby('category',observed=True)[['ok','graph','sql']].agg(['sum','mean']));print(s[['tag','mode','ok','time_floor_mean','token_n','vram_peak_mib','gpu_size_share_pct']].head(15).to_string(index=False));print('errors',d.error_class.value_counts().to_dict());print('answer candidates',len(d[d.ok&d.number_present.eq(False)]))
