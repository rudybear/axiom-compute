import sys, re, collections, json
def load(p):
    ins=[]
    for l in open(p):
        a,_,t=l.strip().partition(' ')
        if not t or t.startswith('NOP') or re.match(r'BRA 0x([0-9a-f]+);?$',t) and int(re.match(r'BRA 0x([0-9a-f]+)',t).group(1),16)==int(a,16): continue
        ins.append((int(a,16),t))
    return ins
def regions(ins):
    # main loop = the conditional backward branch with the largest span that precedes the first EXIT after the loop
    back=[(a,int(m.group(1),16)) for a,t in ins for m in [re.search(r'^@!?U?P\d BRA (?:\S+ )?0x([0-9a-f]+)',t)] if m and int(m.group(1),16)<a]
    la,lt=max(back,key=lambda x:x[0]-x[1])
    # fallback (divergent shuffle) region: after the last EXIT
    last_exit=max(a for a,t in ins if 'EXIT' in t)
    pro=[x for x in ins if x[0]<lt]; loop=[x for x in ins if lt<=x[0]<=la]; epi=[x for x in ins if la<x[0]<=last_exit]; fb=[x for x in ins if x[0]>last_exit]
    return dict(prologue=pro,loop=loop,epilogue=epi,fallback=fb), (lt,la)
def cls(t):
    t=re.sub(r'^@!?U?P\w+ ','',t); op=t.split()[0]
    return op.split('.')[0]
out={}
for name in sys.argv[1:]:
    ins=load(name); r,(lt,la)=regions(ins)
    d={'total':len(ins),'loop_span':[hex(lt),hex(la)]}
    for k,v in r.items():
        c=collections.Counter(cls(t) for _,t in v)
        d[k]={'n':len(v),'LDG':sum(1 for _,t in v if 'LDG' in t),'SHFL':c['SHFL'],'mem_other':sum(c[x] for x in('LDS','STS','STG','LDC','LDCU')),'top':c.most_common(8)}
    out[name]=d
    print(name, d['total'], 'loop', d['loop_span'], {k:(d[k]['n'],d[k]['LDG'],d[k]['SHFL']) for k in r})
json.dump(out,open('sass/regions.json','w'),indent=1)
