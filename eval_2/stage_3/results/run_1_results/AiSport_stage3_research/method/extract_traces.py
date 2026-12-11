"""Read-only trace audit. Usage: python extract_traces.py JOURNAL TRACE_JSON OUTPUT_DIR.
Only eval_2 stage 3. No separate raw reasoning field is exported; original final journal_answer and tool previews are retained. Parent-level metadata
is attributed to a generation only for a one-to-one parent/child pair and when
an AIMessage with provider counters is present. It remains a proxy, not HTTP data.
"""
import sys,json,ast,re,collections as C
from pathlib import Path
import pandas as pd
from datetime import datetime
J,T,O=map(Path,sys.argv[1:4]); O.mkdir(parents=True,exist_ok=True)
events=[json.loads(l) for l in J.read_text(encoding='utf-8-sig').splitlines() if l.strip()]; manifest=events[0]; q=[e for e in events if e['event']=='question']; ts=json.load(T.open(encoding='utf-8-sig')); byid={t['trace_id']:t for t in ts}; attempts={a['trace_id']:(r,a,i+1) for r in q for i,a in enumerate(r['attempts'])}; assert len(byid)==len(ts)==len(attempts) and byid.keys()==attempts.keys(); assert len(q)==1080 and len({(r['tag'],r['mode'],r['index']) for r in q})==len(q)
GOLD=[136,4,827,28,1,138,12,22,4,18,6,114,6,112,20]
def parse(x):
 if isinstance(x,str):
  try:return json.loads(x)
  except (ValueError,TypeError):return x
 return x

def dur(o):
 try:return (datetime.fromisoformat(o['endTime'].replace('Z','+00:00'))-datetime.fromisoformat(o['startTime'].replace('Z','+00:00'))).total_seconds()
 except (KeyError,TypeError,ValueError):return None

def messages(o):
 p=parse(o.get('output'));return [m for m in p.get('messages',[]) if isinstance(m,dict) and m.get('type')=='ai'] if isinstance(p,dict) else []
def toolkey(o):return (o['name'],json.dumps(parse(o.get('input')),sort_keys=True,ensure_ascii=False))
def canonical(o):
 p=parse(o.get('output'))
 if not isinstance(p,dict):return p
 return {k: ([{a:b for a,b in c.items() if a!='id'} for c in v] if k=='tool_calls' and isinstance(v,list) else v) for k,v in p.items() if k in ['content','tool_calls','additional_kwargs']}
def scalar(s):
 try:
  v=ast.literal_eval(s) if isinstance(s,str) else s
  if isinstance(v,(list,tuple)) and len(v)==1 and isinstance(v[0],(list,tuple)) and len(v[0])==1 and type(v[0][0])==int:return v[0][0]
 except (ValueError,SyntaxError,TypeError,MemoryError,RecursionError):pass
 return None

def sqlerr(s):
 s=str(s or '').strip().lower()
 if s.startswith('запрос отклонён'):return 'validator_rejected'
 if s.startswith('ошибка sql'):
  if 'does not exist' in s and 'column' in s:return 'sql_unknown_column'
  if 'operator does not exist' in s:return 'sql_type_mismatch'
  if 'syntax error' in s:return 'sql_syntax'
  if 'relation' in s and 'does not exist' in s:return 'sql_unknown_relation'
  return 'sql_other_error'
 return ''

def write(rows,n):pd.DataFrame(rows).to_csv(O/(n+'.csv'),index=False,encoding='utf-8-sig')
tr=[];calls=[];tools=[]; pairs=[]; sigs={}; counts=C.Counter(); rawkey=C.Counter(); unique_obs=set(); missing=[]
for t in ts:
 r,a,attempt=attempts[t['trace_id']]; final=attempt==len(r['attempts']); assert (r['tag'],r['mode'],r['index'],a['status'])==(t['tag'],t['mode'],t['index'],t['status']); adapter=manifest['profiles'][r['tag']]['adapter']; obs=sorted(t['observations'],key=lambda x:(x.get('startTime') or '',x.get('endTime') or '',x['id'])); counts.update(o['name'] for o in obs); unique_obs.update(o['id'] for o in obs); byobs={o['id']:o for o in obs}; children=C.Counter(o.get('parentObservationId') for o in obs if o['name']=='ChatOllama'); gs=[o for o in obs if o['name']=='ChatOllama']; ls=[o for o in obs if o['name']=='llm_call']; tos=[o for o in obs if o['type']=='TOOL']; root=next((o for o in obs if o['name']=='stage3-question'),{}); graph=next((o for o in obs if o['name']=='LangGraph'),{}); base=dict(tag=r['tag'],mode=r['mode'],index=r['index'],trace_id=t['trace_id'],attempt=attempt,final_attempt=final,status=t['status'],adapter=adapter); rmeta=[]; reasons=0; missing_par=0; excessive=[]; fake=0; errors=C.Counter(); dup=C.Counter(toolkey(o) for o in tos); calls_this=[]; candidates=[]
 for i,o in enumerate(gs,1):
  p=byobs.get(o.get('parentObservationId'),{}); ms=messages(p); msg=ms[-1] if len(ms)==1 and children[p.get('id')]==1 else {}; md=msg.get('response_metadata') or {}; um=msg.get('usage_metadata') or {}; out=parse(o.get('output')); out=out if isinstance(out,dict) else {}; ak=out.get('additional_kwargs') or {}; reason=ak.get('reasoning_content') or (msg.get('additional_kwargs') or {}).get('reasoning_content') or ''; content=out.get('content') or ''; content=content if isinstance(content,str) else json.dumps(content,ensure_ascii=False); reasons+=bool(reason); rawkey.update(out.keys()); fake+=bool(re.search(r'"result"\s*:',content) and re.search(r'run_sql|SELECT',content,re.I)); has=all(isinstance(md.get(k),(float,int)) for k in ['eval_count','eval_duration','prompt_eval_count','prompt_eval_duration','load_duration','total_duration']); c={**base,'call_no':i,'observation_id':o['id'],'parent_id':p.get('id'),'parent_chat_count':children[p.get('id')],'level':o['level'],'latency_s':dur(o),'ttft_s':o.get('timeToFirstToken'),'metadata_complete':has,'usage_present':bool(um),'reasoning_chars':len(str(reason)),'content_chars':len(content),'native_calls':len(out.get('tool_calls') or []),'visible_think_marker':bool(re.search(r'<think>|</think>',content,re.I)), 'done_reason':md.get('done_reason')}
  for k in ['eval_count','prompt_eval_count','eval_duration','prompt_eval_duration','load_duration','total_duration']:c[k]=md.get(k)
  c['generation_tps']=md['eval_count']*1e9/md['eval_duration'] if has and md['eval_duration']>0 else None;c['prompt_tps']=md['prompt_eval_count']*1e9/md['prompt_eval_duration'] if has and md['prompt_eval_duration']>0 else None
  c['usage_input']=um.get('input_tokens');c['usage_output']=um.get('output_tokens');calls.append(c);calls_this.append(c)
 for i,o in enumerate(tos,1):
  inp=parse(o.get('input'));out=o.get('output');out=out if isinstance(out,str) else json.dumps(out,ensure_ascii=False);e=sqlerr(out) if o['name']=='run_sql' else '';errors[e]+=bool(e);n=scalar(out) if o['name']=='run_sql' else None
  try: candidate_n=len(ast.literal_eval(out)) if o['name']=='find_player' and isinstance(ast.literal_eval(out),list) else None
  except (ValueError,TypeError,SyntaxError):candidate_n=None
  if candidate_n is not None:candidates.append(candidate_n)
  tools.append({**base,'tool_no':i,'observation_id':o['id'],'tool':o['name'],'latency_s':dur(o),'args':json.dumps(inp,ensure_ascii=False,sort_keys=True),'sql_error_type':e,'scalar_result':n,'candidate_count':candidate_n,'output_preview':out[:600]})
 last_sql=next((o for o in reversed(tos) if o['name']=='run_sql'),{}); correct_any=any(o['name']=='run_sql' and scalar(o.get('output'))==GOLD[r['index']-1] for o in tos); missing_child=[o for o in ls if not children[o['id']] and o.get('level')!='ERROR' and messages(o)]; finalmsg=messages(sorted(ls,key=lambda o:o.get('endTime') or '')[-1]) if ls else []; answer=str(a.get('answer') or ''); ans_plain=re.sub(r'\*|`','',answer).strip(); nums=re.findall(r'(?<!\w)\d+(?!\w)',ans_plain); numeric_candidate=bool(len(nums)==1 and int(nums[0])==GOLD[r['index']-1] and not re.search(r'SELECT|\{\s*"|player_id|<think>|</think>',ans_plain,re.I)); sql=a.get('query') or ''; expected_id=[None]*5+[5503,5216,12737,26199]+[5503]*6; ids=re.findall(r'(?i)\bplayer_id\s*=\s*(\d+)',sql); wrong_id=bool(ids and expected_id[r['index']-1] and any(int(i)!=expected_id[r['index']-1] for i in ids)); lower_lit=bool(re.search(r"(?:goal_type|body_part)\s*=\s*'(?:penalty|free kick|open play|head|left foot|right foot|left|right|header|normal)'",sql,re.I) and re.search(r"(?:goal_type|body_part)\s*=\s*'(?:penalty|free kick|open play|head|left foot|right foot|left|right|header|normal)'",sql));
 tr.append({**base,'root_present':bool(root),'graph_present':bool(graph),'graph_verified':t.get('graph_verified'),'llm_nodes':len(ls),'chat_calls':len(gs),'complete_provider_calls':sum(c['metadata_complete'] for c in calls_this),'usage_calls':sum(c['usage_present'] for c in calls_this),'reasoning_calls':reasons,'no_chat_llm_nodes':len(missing_child),'tool_calls':len(tos),'sql_calls':sum(o['name']=='run_sql' for o in tos),'find_player_calls':sum(o['name']=='find_player' for o in tos),'schema_calls':sum(o['name']=='get_schema_from_db' for o in tos),'repeat_tools':sum(n-1 for n in dup.values()),'sql_error_calls':sum(errors.values()),'sql_error_kinds':';'.join(k for k,v in errors.items() if v),'max_candidates':max(candidates,default=None),'chat_latency_sum_s':sum(dur(o) or 0 for o in gs),'graph_latency_s':dur(graph),'root_latency_s':dur(root),'raw_result_text_calls':fake,'last_scalar':scalar(last_sql.get('output')),'any_gold_scalar':correct_any,'numeric_candidate':numeric_candidate,'wrong_id_literal':wrong_id,'lower_or_short_literal':lower_lit,'journal_steps':a.get('steps'),'journal_token_complete':a.get('prompt_tokens') is not None and a.get('completion_tokens') is not None,'journal_seconds':a.get('seconds'),'sql_executed':a.get('sql_executed',False),'journal_query':sql,'journal_answer':answer,'error':a.get('error','')})
 if final:sigs[(r['tag'],r['mode'],r['index'])]=(tuple(json.dumps(canonical(o),ensure_ascii=False,sort_keys=True) for o in gs),tuple((toolkey(o),str(o.get('output'))) for o in tos))
for tag in manifest['tags']:
 if (tag,'off',1) not in sigs or (tag,'on',1) not in sigs:continue
 for i in range(1,16):
  x,y=sigs[tag,'off',i],sigs[tag,'on',i];
  def visible(seq):
   a=[]
   for z in seq:
    v=json.loads(z)
    if isinstance(v,dict):v.pop('additional_kwargs',None)
    a.append(v)
   return a
  pairs.append(dict(tag=tag,index=i,chat_equal=x[0]==y[0],visible_chat_equal=visible(x[0])==visible(y[0]),tools_equal=x[1]==y[1],both_equal=x==y,visible_and_tools_equal=visible(x[0])==visible(y[0]) and x[1]==y[1]))
write(tr,'trace_attempts');write(calls,'llm_calls');write(tools,'tool_calls');write(pairs,'thinking_trace_pairs'); print('trace',len(ts),'obs',sum(counts.values()),'unique',len(unique_obs),'names',counts);print('output keys',rawkey)
d=pd.DataFrame(tr);g=pd.DataFrame(calls);f=d[d.final_attempt];print('statuses',f.status.value_counts().to_dict());print('no chat OK',f[f.status=='OK'].groupby('adapter').no_chat_llm_nodes.agg(['sum','count']));print('metadata',g.groupby('adapter').metadata_complete.agg(['sum','count']));print('ttft',g.ttft_s.count());print('root missing',d[~d.root_present].status.value_counts());print('SQL errors',pd.DataFrame(tools).sql_error_type.value_counts());print('flags',f[['repeat_tools','sql_error_calls','wrong_id_literal','lower_or_short_literal','raw_result_text_calls']].sum());print('repeat traces',sum(f.repeat_tools>0));print('numeric fail candidates',f[(f.status=='FAIL')&f.numeric_candidate][['tag','mode','index','journal_answer','any_gold_scalar','last_scalar']].to_string(index=False));print('thinking pairs',pd.DataFrame(pairs).groupby('tag').both_equal.sum().to_string());print('top tps',g.groupby(['tag','mode']).generation_tps.median().sort_values(ascending=False).head(10))
