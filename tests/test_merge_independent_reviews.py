import pytest
from scripts.merge_independent_reviews import validate_review,KEYS

def sample():
    packet=dict(article_id='test',title='Rain forecast',content='Rain is expected tonight.',annotation_result_hash='packet-hash')
    decision=dict(types=[0,0,0,0,0],image_assessment='usable',image_observation='Cars in rain.',relations=[dict(label='C',paragraph=1,reason='Body reports rain.'),dict(label='C',reason='Rain illustration.'),dict(label='C',paragraph=1,reason='Rain is described.')])
    labels={k:0 if k not in {'consistency_tc','consistency_ti','consistency_ic'} else 'Consistent' for k in KEYS}
    receipt=dict(article_id='test',reviewer='sol_review_1',full_body_read=True,actual_image_viewed=True,prior_result_hash='packet-hash',review_status='accepted',notes='Neutral forecast.',image_observation='Cars in rain.',decision=decision,expected_labels=labels)
    return packet,receipt

def test_review_requires_requested_reviewer_complete_inputs_and_matching_labels():
    packet,r=sample();assert validate_review(r,packet).clickbait_label==0
    r['reviewer']='old_agent'
    with pytest.raises(ValueError,match='requested Sol'):validate_review(r,packet)
    r['reviewer']='sol_review_1';r['actual_image_viewed']=False
    with pytest.raises(ValueError,match='actual image'):validate_review(r,packet)
    r['actual_image_viewed']=True;r['prior_result_hash']='stale'
    with pytest.raises(ValueError,match='checksum'):validate_review(r,packet)
    r['prior_result_hash']='packet-hash';r['expected_labels']['type_exaggeration']=1
    with pytest.raises(ValueError,match='labels disagree'):validate_review(r,packet)

def test_review_requires_relevant_schema_references_and_same_image_observation():
    packet,r=sample();r['decision']['relations'][0]['paragraph']=2
    with pytest.raises(ValueError,match='paragraph'):validate_review(r,packet)
    r['decision']['relations'][0]['paragraph']=1;r['image_observation']='Other image.'
    with pytest.raises(ValueError,match='observations disagree'):validate_review(r,packet)


def test_root_same_packet_full_input_review_supersedes_invalid_peer_receipt(tmp_path):
    import json
    from scripts.merge_independent_reviews import merge
    packet,review=sample();run=tmp_path/'run';review_dir=run/'review_completion';review_dir.mkdir(parents=True)
    (review_dir/'part_1.jsonl').write_text(json.dumps(packet)+'\n')
    review['expected_labels']['type_exaggeration']=1
    (review_dir/'reviews_1.jsonl').write_text(json.dumps(review)+'\n')
    root=dict(article_id=packet['article_id'],review_status='quarantined',review_packet_hash=packet['annotation_result_hash'],full_body_read=True,actual_image_viewed=True)
    path=run/'leader_audit.jsonl';path.write_text(json.dumps(root)+'\n')
    report,_=merge(run,tmp_path,originals={})
    assert report['root_overrides']==1 and report['pending']==0 and report['errors']==[]
    root['review_packet_hash']='different-packet';path.write_text(json.dumps(root)+'\n')
    report,_=merge(run,tmp_path,originals={})
    assert report['root_overrides']==0 and report['pending']==1 and len(report['errors'])==1
