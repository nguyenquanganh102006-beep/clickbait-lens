"""Freeze review statistics from stored before/after labels, never infer missing votes."""
import argparse,collections,hashlib,json,sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.publish_contributor_labels import read_lines,LABEL_COLUMNS
from scripts.run_contributor_batch import atomic_json,atomic_bytes

UNKNOWN={None,'','Unknown','null','None'}
def value(x):return None if x in UNKNOWN else int(x) if str(x) in {'0','1'} else str(x)
def vector(row):return {k:value(row.get(k)) for k in LABEL_COLUMNS}
def complete_vector(row):return isinstance(row,dict) and set(LABEL_COLUMNS)<=row.keys()
def full(r):return r.get('full_body_read') is True and r.get('actual_image_viewed') is True
def build(run_dir,destination):
    root_history=read_lines(run_dir/'leader_audit.jsonl')
    roots={r['article_id']:r for r in root_history if full(r)}
    # A later receipt can withdraw an earlier full-review claim or acceptance.
    latest_roots={r['article_id']:r for r in root_history}
    roots={aid:latest_roots[aid] for aid in roots if full(latest_roots[aid])}
    peers={r['article_id']:r for r in read_lines(run_dir/'independent_review_audit.jsonl') if full(r)}
    packets={r['article_id']:r for p in sorted((run_dir/'leader_review_batches').glob('*.jsonl')) for r in read_lines(p)}
    for p in sorted((run_dir/'review_completion').glob('part_*.jsonl')):
        packets.update({r['article_id']:r for r in read_lines(p)})
    priors={}
    for entry in read_lines(run_dir/'leader_reviewed_checkpoint.jsonl'):
        row=entry['result'];raw=row.get('annotation_prior_result_json')
        if raw:priors.setdefault(row['article_id'],json.loads(raw))
    for row in read_lines(run_dir/'review_sample.jsonl'):priors.setdefault(row['article_id'],row)
    # An exact stored result-hash match is valid baseline evidence; the current
    # CSV or a different model's vote is not silently substituted.
    wanted_hashes={r.get('review_source_result_hash') for aid,r in roots.items() if aid not in packets and aid not in priors and complete_vector(r.get('expected_labels'))}
    wanted_hashes.discard(None);matched={}
    paths=[run_dir/'checkpoint.jsonl',run_dir/'fast_agents_checkpoint.jsonl',run_dir/'luna_consensus_checkpoint.jsonl',run_dir/'fast_run/checkpoint.jsonl',*sorted((run_dir/'model_runs').glob('*/checkpoint.jsonl'))]
    for path in paths:
        if not wanted_hashes or not path.exists():continue
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():continue
                item=json.loads(line);row=item.get('result',{})
                if row.get('annotation_result_hash') in wanted_hashes:matched[row['annotation_result_hash']]=row
    reviews=dict(peers);reviews.update(roots)
    plan=json.loads((run_dir/'leader_review_plan.json').read_text(encoding='utf-8'))
    assert reviews.keys()<=set(plan['selected_ids'])
    details=[];hist=collections.Counter();known_hist=collections.Counter();independent_hist=collections.Counter();field_counts={k:collections.Counter() for k in LABEL_COLUMNS}
    disposition=collections.Counter();coverage=collections.Counter();change_modes=collections.Counter()
    for aid,r in sorted(reviews.items()):
        owner='root' if aid in roots else 'Sol';status=r['review_status'];disposition[status]+=1
        out=dict(article_id=aid,reviewer=owner,review_status=status)
        if status in {'disputed','quarantined'}:
            out['comparison_status']='unresolved_or_quarantined';coverage[out['comparison_status']]+=1;details.append(out);continue
        after=r.get('expected_labels')
        if not complete_vector(after):
            out['comparison_status']='legacy_acceptance_missing_explicit_labels';coverage[out['comparison_status']]+=1;details.append(out);continue
        before=packets.get(aid) or priors.get(aid) or matched.get(r.get('review_source_result_hash'))
        if before is None or not complete_vector(before):
            out['comparison_status']='missing_recoverable_before_snapshot';coverage[out['comparison_status']]+=1;details.append(out);continue
        before=vector(before);after=vector(after)
        changed=[k for k in LABEL_COLUMNS if before[k]!=after[k]]
        known=[k for k in changed if before[k] is not None and after[k] is not None]
        filled=[k for k in changed if before[k] is None and after[k] is not None]
        cleared=[k for k in changed if before[k] is not None and after[k] is None]
        hist[len(changed)]+=1;known_hist[len(known)]+=1;independent_hist[len([k for k in changed if k!='clickbait_label'])]+=1
        mode='unchanged' if not changed else 'revised_known_and_filled' if known and filled else 'revised_known' if known else 'filled_only' if filled and not cleared else 'uncertainty_or_mixed'
        change_modes[mode]+=1
        for k in changed:
            field_counts[k]['changed']+=1
            field_counts[k]['known_value_changed' if k in known else 'missing_filled' if k in filled else 'known_cleared_to_unknown']+=1
            field_counts[k][f'{before[k]} -> {after[k]}']+=1
        out.update(comparison_status='exact_before_after',before=before,after=after,changed_columns=changed,changed_count=len(changed),known_value_changed=known,missing_filled=filled,known_cleared_to_unknown=cleared,change_mode=mode)
        coverage[out['comparison_status']]+=1;details.append(out)
    compared=sum(hist.values())
    assert sum(coverage.values())==len(reviews)==len(details)
    assert sum(k*n for k,n in hist.items())==sum(c['changed'] for c in field_counts.values())
    summary=dict(timestamp=datetime.now(ZoneInfo('Asia/Saigon')).isoformat(),status='stopped_at_user_request',sample_target=plan['target'],reviewed_unique=len(reviews),root_full_input=len(roots),sol_full_input=len(peers),overlap_ids=sorted(roots.keys()&peers.keys()),remaining_to_original_target=plan['target']-len(reviews),review_dispositions=dict(disposition),comparison_coverage=dict(coverage),exact_comparison_articles=compared,change_modes=dict(change_modes),changed_any=sum(n for k,n in hist.items() if k),unchanged=hist[0],changed_columns_histogram={str(k):hist[k] for k in range(10)},known_value_change_histogram={str(k):known_hist[k] for k in range(10)},excluding_derived_detection_histogram={str(k):independent_hist[k] for k in range(9)},per_field_changes={k:dict(v) for k,v in field_counts.items()},counted_columns=LABEL_COLUMNS,limitations=['Changes are AI review decisions, not human-confirmed errors.','Sampling includes priority/problematic cases; do not estimate population error rate.','Null-to-label fills are distinguished from changes between known labels.','Detection is derived from five type fields and is counted as a separate column in the 0..9 histogram.','Legacy acceptance receipts without explicit labels or a recoverable before snapshot are excluded from the exact histogram.'])
    summary.update(known_value_revised_articles=sum(n for k,n in known_hist.items() if k),
                   total_known_value_revisions=sum(v['known_value_changed'] for v in field_counts.values()),
                   total_missing_labels_filled=sum(v['missing_filled'] for v in field_counts.values()),
                   total_labels_cleared_to_unknown=sum(v['known_cleared_to_unknown'] for v in field_counts.values()),
                   articles_with_missing_labels_filled=sum(bool(r.get('missing_filled')) for r in details),
                   articles_with_labels_cleared_to_unknown=sum(bool(r.get('known_cleared_to_unknown')) for r in details))
    summary['limitations'].append('Receipt status accepted means a review decision was accepted; it does not necessarily mean labels were unchanged. Exact change counts use the stored vectors, not status names.')
    destination.mkdir(parents=True,exist_ok=True)
    atomic_json(destination/'summary.json',summary)
    payload=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in details).encode('utf-8')
    atomic_bytes(destination/'article_changes.jsonl',payload)
    atomic_json(destination/'manifest.json',dict(sha256=hashlib.sha256(payload).hexdigest(),articles=len(details),snapshot_files=[str(p) for p in paths if p.exists()]))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();root=Path(__file__).resolve().parents[1]
    p.add_argument('--run-dir',type=Path,default=root/'data/output/tuan_run')
    p.add_argument('--destination',type=Path,default=root.parent/'data_pr/clean_final/review_statistics')
    args=p.parse_args();r=build(args.run_dir,args.destination)
    print(json.dumps({k:v for k,v in r.items() if k not in ['per_field_changes','limitations','counted_columns']},ensure_ascii=False))
