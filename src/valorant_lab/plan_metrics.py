"""Execution accounting for future-window plans; diagnostic fields only."""
from collections import defaultdict
import numpy as np


def percentiles(values):
    return dict(count=len(values),p50=float(np.percentile(values,50)) if values else None,
                p95=float(np.percentile(values,95)) if values else None,
                p99=float(np.percentile(values,99)) if values else None)


def execution_audit(rows,events):
    """Never infer execution from receipt acceptance. Neutral slots count too."""
    grouped=defaultdict(list)
    for event in events:
        grouped[(event['epoch'],event['decision'])].append(event)
    details=[]
    for row in rows:
        c=row['command'];receipt=row['receipt'];samples=grouped[(c['epoch'],c['decision'])]
        accepted=receipt['disposition']=='accepted';expected=list(range(c['start'],c['end']))
        observed=[e['tick'] for e in samples];expired=[e['tick'] for e in samples if e.get('expired_slot')]
        good=[e for e in samples if not e.get('expired_slot')]
        valid=accepted and observed==expected and not expired
        n=c['end']-c['start'];mismatch=0
        for e in good:
            slot=e['tick']-c['start']
            if not 0<=slot<n:
                mismatch+=1;continue
            mismatch+=int(e['keys']!=c['keys'][slot]
                or abs(e['requested_yaw']-c['yaw']/n)>1e-7
                or abs(e['requested_pitch']-c['pitch']/n)>1e-7)
        # Expiration must release all keys and discard angle, not replay later.
        mismatch+=sum(int(any(e['keys']) or abs(e['requested_yaw'])>1e-10 or abs(e['requested_pitch'])>1e-10)
                      for e in samples if e.get('expired_slot'))
        first=good[0]['wall'] if good else None
        effect=next((e['wall'] for e in good if any(e['keys']) or abs(e['requested_yaw'])>1e-10 or abs(e['requested_pitch'])>1e-10),None)
        sample=row['sample_wall'];target=receipt['started_wall']+c['start']/60
        details.append(dict(epoch=c['epoch'],decision=c['decision'],phase=row['phase'],disposition=receipt['disposition'],
            accepted=accepted,full_execution=valid and not mismatch,expected_ticks=expected,observed_ticks=observed,
            expired_ticks=expired,mismatch_slots=mismatch,rejected_but_executed=not accepted and bool(good),
            accepted_unexecuted=accepted and not good,accepted_partial=accepted and bool(good) and (not valid or bool(mismatch)),
            sample_to_first_slot_ms=(first-sample)*1000 if first is not None else None,
            sample_to_first_effect_ms=(effect-sample)*1000 if effect is not None else None,
            target_to_first_slot_ms=(first-target)*1000 if first is not None else None,
            target_lead_ms=(target-receipt['submit_wall'])*1000))
    groups={}
    for phase in ['all','healthy','slow','disconnect']:
        subset=[d for d in details if phase=='all' or d['phase']==phase]
        skipped=sum(max(0,b['command']['decision']-a['command']['decision']-1) for a,b in zip(rows,rows[1:])
            if a['command']['epoch']==b['command']['epoch']
            and (phase=='all' or a['phase']==b['phase']==phase))
        failed=sum(not d['full_execution'] for d in subset)
        groups[phase]=dict(submissions=len(subset),accepted=sum(d['accepted'] for d in subset),
            skipped_observations=skipped,late=sum(d['disposition']=='late' for d in subset),
            accepted_unexecuted=sum(d['accepted_unexecuted'] for d in subset),
            accepted_partial=sum(d['accepted_partial'] for d in subset),
            rejected_but_executed=sum(d['rejected_but_executed'] for d in subset),
            expired_slots=sum(len(d['expired_ticks']) for d in subset),
            mismatched_slots=sum(d['mismatch_slots'] for d in subset),
            full_execution=sum(d['full_execution'] for d in subset),
            miss_rate=(failed+skipped)/(len(subset)+skipped) if subset or skipped else None,
            sample_to_first_slot_ms=percentiles([d['sample_to_first_slot_ms'] for d in subset if d['sample_to_first_slot_ms'] is not None]),
            sample_to_first_effect_ms=percentiles([d['sample_to_first_effect_ms'] for d in subset if d['sample_to_first_effect_ms'] is not None]),
            target_to_first_slot_ms=percentiles([d['target_to_first_slot_ms'] for d in subset if d['target_to_first_slot_ms'] is not None]),
            target_lead_ms=percentiles([d['target_lead_ms'] for d in subset]))
    return dict(groups=groups,commands=details,
                latency_denominator='Only executed slots/effects have latency; failures remain separately counted in every group and miss_rate.',
                phase_assignment='Fault windows and their preceding pending plan are explicitly marked; all includes them.')
