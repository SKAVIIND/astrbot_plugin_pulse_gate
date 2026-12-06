import json, re, os, sys, time, urllib.request
URL=os.getenv('TEACHER_URL','http://127.0.0.1:8787/v1/chat/completions')
MODEL=os.getenv('TEACHER_MODEL','Chat')
SYS='''你是群聊数据生成器。生成真实的 QQ 群聊片段，用于训练“机器人该不该接话”的模型。
角色：用户A、用户B、用户C（普通群友）和 {BOT}（机器人）。
要求：
- 多人对话，有群友互相聊天，也有对 {BOT} 说话、接 {BOT} 的话、@{BOT}
- 每条用户消息给出 reply（0/1，1 表示 {BOT} 应该回复这条）和 target（BOT/OTHER/GROUP/AMBIGUOUS）
- 大约 10%-20% 的用户消息 reply=1，不要全都回复
- 输出 JSON：{"scenes":[{"messages":[{"speaker":"用户A","text":"...","reply":0,"target":"OTHER"}]}]}
- 只输出 JSON，不要解释'''
def call(n):
    body=json.dumps({'model':MODEL,'temperature':0.9,'max_tokens':4000,
      'messages':[{'role':'system','content':SYS},{'role':'user','content':f'生成 {n} 段对话，每段 8-12 条消息。'}]}).encode()
    req=urllib.request.Request(URL,data=body,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as r: return json.load(r)['choices'][0]['message']['content']
out=[]
for i in range(4):
    for attempt in range(3):
        try:
            txt=call(6); m=re.search(r'\{.*\}',txt,re.S); data=json.loads(m.group(0)); break
        except Exception as e:
            print('retry',i,e,file=sys.stderr); time.sleep(2)
    else:
        continue
    for scene in data.get('scenes',[]):
        msgs=scene.get('messages') or []
        prev=None; recent=[]
        for msg in msgs:
            speaker=str(msg.get('speaker','')); text=str(msg.get('text','')).strip()
            if not text: continue
            is_bot = speaker in ('{BOT}','BOT','assistant','机器人')
            row={'speaker':'{BOT}' if is_bot else speaker,'text':text,'is_bot':is_bot,
                 'reply':int(msg.get('reply',0)) if not is_bot else 0,
                 'target':str(msg.get('target','AMBIGUOUS')) if not is_bot else 'BOT',
                 'prev_is_bot': bool(prev and prev['is_bot']),
                 'prev_has_you': bool(prev and any(x in prev['text'] for x in ('你','您'))),
                 'recent_bot_speaks': any(x['is_bot'] for x in recent[-5:])}
            out.append(row); recent.append(row); prev=row
    print('rows',len(out),file=sys.stderr)
with open('/tmp/opencode/scenes.jsonl','w',encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print('total',len(out),file=sys.stderr)
