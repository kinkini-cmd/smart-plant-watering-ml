p='src/smart_watering/train.py'
lines=open(p).read().splitlines()
for i in range(len(lines)-1,-1,-1):
    if lines[i].strip().startswith("print(\"imputation median EC\""):
        lines.insert(i+1, '    return yva, pva1, va["timestamp"].to_numpy(), va["generated_by"].to_numpy(), va["line"].to_numpy()')
        break
open(p,'w').write('\n'.join(lines)+'\n')
print('done')
