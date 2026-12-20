import sys,re
for l in open(sys.argv[1]):
    m=re.match(r'\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;',l)
    if m: print(m.group(1)[-4:] if len(m.group(1))<=4 else m.group(1), m.group(2).strip())
