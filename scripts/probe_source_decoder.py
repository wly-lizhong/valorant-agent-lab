"""Compare pure decoding to a bounded extracted section of pinned author source.

No author imports or OS/device control code is executed. Requires the already
audited source script from the frozen reference checkout.
"""
import argparse,ast,contextlib,hashlib,io,json,textwrap
from pathlib import Path
import numpy as np
from valorant_lab.sequence.source_runtime import SourceDecoder,X,Y

def verify(path):
    source=Path(path).read_text()
    start=source.index('        # check for no movement')
    end=source.index('        # could apply some smoothing',start)
    code=textwrap.dedent(source[start:end])
    parsed=ast.parse(code)
    # Narrow executed subset is from the pinned reference, never from a network request.
    assert not any(isinstance(x,(ast.Import,ast.ImportFrom)) for x in ast.walk(parsed))
    reference=compile(parsed,str(path),'exec')
    class Memory:
        def __init__(self):self.resets=0
        def reset_states(self):self.resets+=1
    memory=Memory();decoder=SourceDecoder('author_runtime',seed=12042)
    ns=dict(np=np,IS_WASD=True,IS_MOUSEMOVE=True,IS_CLICKS=True,IS_JUMP=True,IS_RELOAD=True,
            IS_PROBABILISTIC_ACTIONS=True,model_name='dmexpert',n_keys=11,
            mouse_x_possibles=X,mouse_y_possibles=Y,model_run=memory,count_inaction=0)
    np.random.seed(12042);fixture=np.random.RandomState(405)
    for i in range(400):
        p=np.zeros(52);p[:13]=fixture.uniform(0,.45,13);p[51]=.1
        # Long no-move run exercises >8, >96, reset and ordered forced WASD.
        p[13:36]=.001;p[24]=1-.001*22;p[36:51]=.001;p[43]=1-.001*14
        if i%137==136:p[0]=1
        keys=[name for name,yes in zip(['w','a','s','d','space','ctrl','shift','1','2','3','r'],np.rint(p[:11])) if yes]
        ns.update(keys_pred=p[:11],clicks_pred=p[11:13],mouse_x_pred=p[13:36],mouse_y_pred=p[36:51],
                  keys_pressed=keys,mouse_x=X[np.argmax(p[13:36])],mouse_y=Y[np.argmax(p[36:51])],Lclicks=0,Rclicks=0)
        before=memory.resets
        with contextlib.redirect_stdout(io.StringIO()):exec(reference,ns)
        actual=decoder.decode(p)
        expected=tuple(name in ns['keys_pressed'] for name in ['w','a','s','d','space','r'])+(bool(ns['Lclicks']),)
        assert expected==actual.buttons,(i,expected,actual.buttons)
        assert (ns['mouse_x'],ns['mouse_y'])==(X[actual.x_index],Y[actual.y_index]),i
        assert ns['count_inaction']==actual.count_inaction,i
        assert memory.resets-before==len(actual.resets),i
        # Identical MT19937 state proves draw ordering too, including masked right click.
        r1=np.random.get_state();r2=decoder.rng.get_state()
        assert np.array_equal(r1[1],r2[1]) and r1[2:]==r2[2:],i
    return {'passed':True,'steps':400,'script_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'tested':'buttons, X/Y indices, idle counter, resets and exact RNG state'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--author-script',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    result=verify(a.author_script);Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result))
