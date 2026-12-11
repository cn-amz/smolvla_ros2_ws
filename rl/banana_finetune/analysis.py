"""Complete paired development outcomes, not a generalization estimate."""
from pathlib import Path

def verify_weights(protocols,weights,expected_paths):
    if len(protocols)!=3 or len(weights)!=2 or len(expected_paths)!=2:raise ValueError('Three method identities required')
    if protocols[0].get('weights') is not None or 'overlay' in protocols[0]:raise ValueError('Original evaluation must be frozen original')
    for protocol,expected,path,mode in zip(protocols[1:],weights,expected_paths,['bc','fpo']):
        if (expected.get('mode')!=mode or expected.get('updates')!=100
            or protocol.get('overlay')!=expected or protocol.get('weights') is None
            or Path(protocol['weights']).resolve()!=Path(path).resolve()
            or expected.get('base_checkpoint_sha256')!=protocols[0]['base_checkpoint_sha256']
            or protocol.get('base_checkpoint_sha256')!=protocols[0]['base_checkpoint_sha256']):
            raise ValueError('Evaluation overlay differs from labelled training method: '+mode)

def compare(reports,seeds):
    methods=['original','bc','rl'];allowed=['success','drop','timeout','model_limit','physics_error']
    if len(reports)!=3 or len(seeds)!=len(set(seeds)) or not seeds:raise ValueError('Three complete paired methods required')
    indexed={};counts={}
    for method,report in zip(methods,reports):
        rows=report['episodes'];keys=[r['seed'] for r in rows]
        if report['status']!='complete' or len(keys)!=len(seeds) or set(keys)!=set(seeds) or len(set(keys))!=len(keys):
            raise ValueError('Incomplete/duplicate/failed paired evaluation: '+method)
        if any(r['outcome'] not in allowed for r in rows):raise ValueError('Unknown outcome')
        indexed[method]={r['seed']:r['outcome'] for r in rows}
        counts[method]={o:sum(r['outcome']==o for r in rows) for o in allowed}
    pairs=[{'seed':s,**{m:indexed[m][s] for m in methods}} for s in seeds]
    baseline,rl=counts['original'],counts['rl']
    gate=rl['success']>baseline['success'] and rl['model_limit']<=baseline['model_limit'] and rl['physics_error']==0
    return {'seeds':seeds,'counts':counts,'pairs':pairs,'outcome_expansion_gate':gate,
            'rl_added_value_gate':rl['success']>counts['bc']['success'],
            'rl_vs_original_success_changes':{
                'gained':sum(p['rl']=='success' and p['original']!='success' for p in pairs),
                'lost':sum(p['rl']!='success' and p['original']=='success' for p in pairs)}}
