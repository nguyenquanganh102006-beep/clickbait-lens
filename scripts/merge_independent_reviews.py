"""Validate explicit Sol full-input reviews and checkpoint their AI decisions."""
import argparse,csv,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.emit_agent_votes import make_wire
from scripts.publish_contributor_labels import read_lines
from scripts.run_contributor_batch import atomic_bytes,atomic_json
from src.labeling.fast import export_vote
from src.labeling.multimodal import paragraphs
from src.labeling.quality import result_hash,TYPES,RELATIONS

KEYS=['clickbait_label',*('type_'+t for t in TYPES),*RELATIONS]
def normalized(value):return '' if value is None else str(value)

def validate_review(review,packet):
    if review.get('reviewer') not in {'sol_review_1','sol_review_2','sol_review_3'}:
        raise ValueError('Review must come from the requested Sol reviewers')
    if review.get('full_body_read') is not True or review.get('actual_image_viewed') is not True:
        raise ValueError('Full text and actual image review required')
    if review.get('prior_result_hash')!=packet['annotation_result_hash']:
        raise ValueError('Review packet checksum changed')
    if review.get('review_status') not in {'accepted','corrected','disputed','quarantined'}:
        raise ValueError('Invalid review status')
    if not review.get('notes') or not review.get('image_observation'):
        raise ValueError('Specific rationale and actual observation required')
    if review['review_status']=='quarantined':return None
    ps=paragraphs(packet)
    wire=make_wire(dict(packet,paragraphs=[{'id':i+1,'text':s} for i,s in enumerate(ps)]),review['decision'])
    actual={'clickbait_label':wire.clickbait_label,**{'type_'+t:getattr(wire.types,t).label for t in TYPES},**{t:getattr(wire,t).label for t in RELATIONS}}
    if set(review['expected_labels'])!=set(KEYS) or any(normalized(actual[k])!=normalized(review['expected_labels'][k]) for k in KEYS):
        raise ValueError('Review labels disagree with explicit grounded decision')
    if review['decision']['image_observation']!=review['image_observation']:
        raise ValueError('Image observations disagree')
    return wire

def merge(run_dir,image_root,originals=None):
    review_dir=run_dir/'review_completion'
    packets={r['article_id']:r for path in sorted(review_dir.glob('part_*.jsonl')) for r in read_lines(path)}
    if originals is None:
        originals={}
        with (run_dir/'fast_agents_checkpoint.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)['result']
                if r['article_id'] in packets:originals[r['article_id']]=r
        # Some reviewed articles were labeled exclusively by Gemini and never
        # occurred in the Luna checkpoint. Preserve their complete saved rows.
        missing=set(packets)-originals.keys()
        destination=image_root/'data_tuan_labeled.csv'
        if missing and destination.exists():
            csv.field_size_limit(50_000_000)
            with destination.open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    if row['article_id'] in missing:originals[row['article_id']]=row
        missing=set(packets)-originals.keys()
        for path in [run_dir/'checkpoint.jsonl',run_dir/'fast_run/checkpoint.jsonl',*sorted((run_dir/'model_runs').glob('*/checkpoint.jsonl'))]:
            if not missing:break
            for item in read_lines(path):
                row=item['result'];aid=row['article_id']
                if aid in missing and all(row.get(k,'')==packets[aid].get(k,'') for k in ('title','lead','content','image_path')):
                    originals[aid]=row;missing.remove(aid)
    latest={r['article_id']:r for path in sorted(review_dir.glob('reviews_*.jsonl')) for r in read_lines(path) if r.get('reviewer','').startswith('sol_review_')}
    existing={x['result']['article_id']:x for x in read_lines(run_dir/'independent_reviewed_checkpoint.jsonl')}
    receipts={r['article_id']:r for r in read_lines(run_dir/'independent_review_audit.jsonl')}
    root_receipts={r['article_id']:r for r in read_lines(run_dir/'leader_audit.jsonl')}
    root_overrides={aid for aid,r in root_receipts.items() if aid in packets and r.get('full_body_read') is True and r.get('actual_image_viewed') is True and r.get('review_packet_hash')==packets[aid]['annotation_result_hash']}
    for aid in root_overrides:
        existing.pop(aid,None);receipts.pop(aid,None)
    errors=[]
    for aid,review in latest.items():
        if aid in root_overrides:continue
        try:
            packet=packets[aid];wire=validate_review(review,packet)
            if receipts.get(aid)==review:continue
            if wire is not None and review['review_status'] not in {'disputed','quarantined'}:
                original=originals[aid]
                if any(original.get(k,'')!=packet.get(k,'') for k in ('title','lead','content','image_path')):
                    raise ValueError('Current article input differs from reviewed packet')
                row=export_vote(original,wire,image_root,model='gpt-6.2-sol',requested_model='gpt-6.2-sol',source='AI:Sol independent full-input review',provider_name='sol-review',agent_vote={'article_id':aid,'annotator':review['reviewer'],'wire_output':wire.model_dump()})
                if any(normalized(row.get(k))!=normalized(review['expected_labels'][k]) for k in KEYS):
                    raise ValueError('Export masked invalid or ungrounded review labels')
                row.update(annotation_prior_result_json=json.dumps(original,ensure_ascii=False),annotation_source_result_hash=original['annotation_result_hash'],annotation_review_receipt_json=json.dumps(review,ensure_ascii=False),annotation_notes=review['notes']+' Independent Sol full-input review; not root visual review, human gold, or consensus.')
                row['annotation_result_hash']=result_hash(row)
                existing[aid]=dict(result=row,reviewer=review['reviewer'],review_status=review['review_status'],full_body_read=True,actual_image_viewed=True)
            elif aid in existing:del existing[aid]
            receipts[aid]=review
        except (ValueError,KeyError,TypeError) as exc:
            errors.append({'article_id':aid,'error':str(exc)})
    atomic_bytes(run_dir/'independent_reviewed_checkpoint.jsonl',''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in existing.values()).encode('utf-8'))
    atomic_bytes(run_dir/'independent_review_audit.jsonl',''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in receipts.values()).encode('utf-8'))
    report=dict(reviewed=len(receipts),exported=len(existing),root_overrides=len(root_overrides),errors=errors,pending=len(set(packets)-receipts.keys()-root_overrides))
    plan_path=run_dir/'leader_review_plan.json'
    if plan_path.exists():
        plan=json.loads(plan_path.read_text(encoding='utf-8'))
        root_done={aid for aid,r in root_receipts.items() if r.get('full_body_read') is True and r.get('actual_image_viewed') is True}
        selected=set(plan['selected_ids']);done=root_done|receipts.keys()
        plan.update(root_reviewed=len(root_done&selected),sol_reviewed=len(receipts.keys()&selected),
                    reviewed_with_full_input_receipts=len(done&selected),pending=len(selected-done),
                    pending_ids=[aid for aid in plan['selected_ids'] if aid not in done])
        atomic_json(plan_path,plan)
    atomic_json(review_dir/'merge_status.json',report)
    return report,originals

if __name__=='__main__':
    p=argparse.ArgumentParser();root=Path(__file__).resolve().parents[1]
    p.add_argument('--run-dir',type=Path,default=root/'data/output/tuan_run')
    p.add_argument('--image-root',type=Path,default=root.parent/'data_pr/clean_final')
    p.add_argument('--watch',action='store_true');a=p.parse_args();originals=None;signature=None
    while True:
        current=tuple((str(f),f.stat().st_size,f.stat().st_mtime_ns) for f in sorted((a.run_dir/'review_completion').glob('reviews_*.jsonl')))
        if current!=signature:
            report,originals=merge(a.run_dir,a.image_root,originals);signature=current
            print(json.dumps(report,ensure_ascii=False),flush=True)
        if not a.watch:break
        time.sleep(15)
