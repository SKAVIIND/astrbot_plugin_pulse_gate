import json, re, sys, time, urllib.request
from pathlib import Path
SRC=Path('/tmp/opencode/traces_msgs.jsonl'); OUT=Path('/tmp/opencode/traces_prob.jsonl')
import os
URL=os.getenv('TEACHER_URL','http://127.0.0.1:8787/v1/chat/completions')
MODEL=os.getenv('TEACHER_MODEL','Chat'); BATCH=20
SYS='''你是群聊发言判断器。Bot 的名字是 assistant。Bot 不应抢话，只在合适时自然接一句。
给每条消息打一个 0-1 的“适合 Bot 接话概率”：
- 明确对 Bot 提问、求助、接着 Bot 的话反问 → 0.8-1.0
- 对某个群友说话，Bot 不该插嘴 → 0.0-0.15
- 群友之间闲聊、复读、表情、泛问 → 0.0-0.3，少数特别适合接梗的可到 0.5
- 无法判断 → 0.1-0.3
同时给 target：BOT/OTHER/GROUP/AMBIGUOUS。
只输出 JSON 数组，每项 {"i":序号,"p":0到1,"target":"..."}。'''
def call(batch):
    user='\n'.join(f"[{i}] {b['text']}" for i,b in enumerate(batch))
    body=json.dumps({'model':MODEL,'temperature':0,'max_tokens':1600,'messages':[{'role':'system','content':SYS},{'role':'user','content':user}]}).encode()
    req=urllib.request.Request(URL,data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=120) as r: c=json.load(r)['choices'][0]['message']['content']
    m=re.search(r'\[.*\]',c,re.S)
    if not m: raise ValueError('no json')
    return {int(x['i']):x for x in json.loads(m.group(0))}
rows=[json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
done=0
with OUT.open('w',encoding='utf-8') as f:
    for s in range(0,len(rows),BATCH):
        b=rows[s:s+BATCH]
        for attempt in range(3):
            try: labs=call(b); break
            except Exception as e: print('retry',s,e,file=sys.stderr); time.sleep(2)
        else: continue
        for i,r in enumerate(b):
            l=labs.get(i)
            if not l: continue
            rec=dict(r); rec['teacher_p']=float(l.get('p',0)); rec['teacher_target']=str(l.get('target','AMBIGUOUS'))
            f.write(json.dumps(rec,ensure_ascii=False)+'\n'); done+=1
        print('labeled',done,'/',len(rows),file=sys.stderr)
print('done',done,file=sys.stderr)
