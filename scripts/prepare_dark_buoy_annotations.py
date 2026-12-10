"""Manual visible-surface labels and fixed recording-level split. NO training."""
from pathlib import Path
import hashlib,json,shutil,sys
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from maritime.manifest_data import ManifestSegmentation,validate_split_separation,sha256,sampling_weights,sampling_distribution
from maritime.seg_data import letterbox
OUT=ROOT/'datasets/dark_buoy_annotations_v1';PACKAGE=ROOT/'datasets/buoy_finetune_v2'
OUT.mkdir(parents=True,exist_ok=True)
if PACKAGE.exists() or (OUT/'annotations.json').exists():
 raise FileExistsError('Existing package/annotations are protected; use a new version for changes.')
SEQ='kope71-01-00017650-00017825'
# Hand tracing on 4x enlarged ORIGINAL crops; not generated from model output.
annotations={
'00017750L':{'crop':[565,590,645,705], 'outline':[(144,63),(154,64),(156,80),(155,86),(174,90),(182,97),(189,123),(193,151),(199,182),(215,214),(221,231),(216,246),(216,264),(210,276),(208,294),(201,307),(191,316),(167,322),(139,318),(118,311),(111,300),(105,280),(99,259),(93,240),(94,219),(99,198),(105,171),(111,146),(117,121),(124,102),(135,90),(139,73)], 'uncertain_waterline':[295,350], 'eye_ignore':[132,55,165,95]},
'00017800L':{'crop':[520,585,640,760], 'outline':[(233,85),(246,91),(245,110),(256,130),(278,140),(295,151),(302,174),(311,207),(320,244),(330,280),(336,313),(346,349),(358,365),(359,383),(351,393),(351,412),(348,438),(341,456),(337,480),(335,508),(340,542),(334,565),(319,582),(301,593),(272,598),(232,589),(194,575),(160,555),(143,533),(136,509),(134,479),(126,455),(118,428),(111,404),(110,380),(114,355),(123,327),(130,296),(135,263),(143,229),(149,197),(157,174),(170,155),(193,144),(208,136),(217,108)], 'uncertain_waterline':[550,630], 'eye_ignore':[227,98,264,143]},
'00017825L':{'crop':[665,595,830,885], 'outline':[(305,88),(326,86),(340,98),(344,126),(360,152),(375,177),(414,180),(432,188),(449,207),(454,235),(462,271),(468,307),(481,350),(489,389),(503,427),(514,469),(526,504),(533,543),(542,574),(544,601),(531,621),(533,647),(527,673),(521,699),(511,719),(507,742),(503,768),(495,792),(488,813),(476,827),(460,838),(170,838),(151,822),(140,800),(130,779),(118,751),(109,728),(102,705),(94,676),(90,646),(92,618),(97,588),(105,558),(113,528),(124,495),(136,461),(148,428),(160,394),(174,358),(184,322),(192,290),(204,257),(215,230),(232,207),(254,189),(275,180),(281,157),(289,131),(295,104)], 'uncertain_waterline':[780,915], 'eye_ignore':[325,94,376,178]}}
all_records=[];body_stats=[]
for stem,a in annotations.items():
 path=ROOT/'Data/modd2/video_data'/SEQ/'frames'/(stem+'.jpg');image=Image.open(path).convert('RGB');w,h=image.size;x1,y1,x2,y2=a['crop']
 polygon=np.array([[round(x1+x/4),round(y1+y/4)] for x,y in a['outline']],np.int32);body=np.zeros((h,w),np.uint8);cv2.fillPoly(body,[polygon],1)
 semantic=np.full((h,w),255,np.uint8);semantic[y1:y2,x1:x2]=1
 semantic[body>0]=0
 # Do not pretend blurred silhouette/waterline boundaries have exact pixel truth.
 eroded=cv2.erode(body,np.ones((3,3),np.uint8));dilated=cv2.dilate(body,np.ones((3,3),np.uint8));semantic[(dilated-eroded)>0]=255
 ya,yb=[round(y1+y/4) for y in a['uncertain_waterline']];semantic[ya:yb,x1:x2]=255
 semantic[y1:y1+15,x1:x2]=255 # distant horizon/tiny background objects unlabelled
 ex1,ey1,ex2,ey2=a['eye_ignore'];semantic[round(y1+ey1/4):round(y1+ey2/4)+1,round(x1+ex1/4):round(x1+ex2/4)+1]=255
 core=semantic==0;assert core.sum()>100 and np.all(body[core]==1)
 mask_path=OUT/'masks'/(stem+'.png');mask_path.parent.mkdir(exist_ok=True);Image.fromarray(semantic).save(mask_path)
 Image.fromarray(body*255).save(OUT/'masks'/(stem+'_outline.png'))
 crop_paths=[OUT/'images'/(stem+'.png'),OUT/'crop_masks'/(stem+'.png')]
 for dest,value in zip(crop_paths,[image.crop(a['crop']),Image.fromarray(semantic).crop(a['crop'])]):dest.parent.mkdir(exist_ok=True);value.save(dest)
 source_sha=sha256(path);parent='modd2_kope71_'+stem+'.jpg';info={'parent_image':parent,'source_split':'train','source_group':'modd2_kope71','origin_dataset':'MODD2','recording_group':'kope71','source_image_sha256':source_sha,'source_mask_sha256':sha256(mask_path),'annotation_quality':'assistant_manual_draft_visually_checked; not independently expert verified','partial_semantic':True}
 all_records.append({**info,'kind':'full','image':path.relative_to(ROOT).as_posix(),'mask':mask_path.relative_to(ROOT).as_posix()})
 all_records.append({**info,'kind':'buoy_crop','image':crop_paths[0].relative_to(ROOT).as_posix(),'mask':crop_paths[1].relative_to(ROOT).as_posix(),'image_sha256':sha256(crop_paths[0]),'mask_sha256':sha256(crop_paths[1]),'crop_xyxy':a['crop']})
 a.update(source_path=path.relative_to(ROOT).as_posix(),source_sha256=source_sha,source_outline_xy=polygon.tolist(),mask_sha256=sha256(mask_path))
 counts={str(v):int((semantic==v).sum()) for v in [0,1,2,255]};body_stats.append({'frame':stem,'pixels':counts,'role':'train','recording_group':'kope71'})
 # Full frame/context/ground truth; labels beyond ROI remain gray (ignore).
 rgb=np.asarray(image);painted=rgb.copy();palette={0:[235,70,70],1:[30,135,240],255:[130,130,130]}
 for label,color in palette.items():
  valid=semantic==label;painted[valid]=(rgb[valid]*.5+np.array(color)*.5).astype(np.uint8)
 sheet=Image.new('RGB',(1000,380),(20,25,30));draw=ImageDraw.Draw(sheet)
 items=[('ORIGINAL CONTEXT',image.crop(a['crop'])),('MANUAL LABELS',Image.fromarray(painted).crop(a['crop'])),('BODY CORE = WHITE',Image.fromarray(core.astype(np.uint8)*255).crop(a['crop']))]
 for j,(title,im) in enumerate(items):
  scale=min(320/im.width,325/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.NEAREST);sheet.paste(im,(j*333+(333-im.width)//2,40));draw.text((j*333+4,10),title,fill='white')
 sheet.save(OUT/(stem+'_review.png'))
 # Ensure native crop labels survive the actual training preprocessor.
 _,target,_=letterbox(image.crop(a['crop']),Image.fromarray(semantic).crop(a['crop']),(512,896))
 assert {0,1}.issubset(set(target.unique().tolist())) and set(target.unique().tolist()).issubset({0,1,255})
# Frozen original validation bytes. Only train receives the three new parent images.
old=ROOT/'datasets/buoy_finetune_v1';train=json.loads((old/'train_manifest.json').read_text(encoding='utf-8'));train['samples'].extend(all_records)
train['note']='V1 plus 3 manually annotated kope71 parent images (full partial-mask and local crop views). No kope81 input. Partial masks ignore unannotated image pixels.'
train['manual_buoy_targets']=[{'parent_image':'modd2_kope71_'+stem+'.jpg','source_group':'modd2_kope71','annotation_file':'datasets/dark_buoy_annotations_v1/annotations.json','semantic_mask':f'datasets/dark_buoy_annotations_v1/masks/{stem}.png','annotation_quality':'assistant_manual_draft_visually_checked','note':'Visible physical body core and reviewed local water; uncertain pixels ignored.'} for stem in annotations]
PACKAGE.mkdir();(PACKAGE/'train_manifest.json').write_text(json.dumps(train,indent=2),encoding='utf-8');shutil.copy2(old/'val_manifest.json',PACKAGE/'val_manifest.json')
assert (PACKAGE/'val_manifest.json').read_bytes()==(old/'val_manifest.json').read_bytes()
# Explicit development challenge manifest, NOT fed to full-scene mIoU model selection.
diagnostic=[];reference=ROOT/'runs/segmentation/buoy_body_measurement_01';sources=ROOT/'runs/segmentation/resolution_comparison_01'
for frame in [100,120,140,160]:
 im=sources/f'source_{frame}.png';mask=reference/f'scoring_mask_{frame}.png'
 diagnostic.append({'kind':'full','source_split':'val','source_group':'modd2_kope81','recording_group':'kope81','parent_image':f'modd2_kope81_{10940+frame:08d}L.jpg','image':im.relative_to(ROOT).as_posix(),'mask':mask.relative_to(ROOT).as_posix(),'source_image_sha256':sha256(im),'source_mask_sha256':sha256(mask),'role':'body_coverage_development_validation_only','annotation_quality':'previous assistant draft; unchanged','partial_semantic':True})
(PACKAGE/'diagnostic_manifest.json').write_text(json.dumps({'schema_version':1,'path_base':'repository root','split':'val','samples':diagnostic,'note':'Body coverage only; not full-scene mIoU or an unseen independent test.'},indent=2))
tr=ManifestSegmentation(PACKAGE/'train_manifest.json','train',(512,896));va=ManifestSegmentation(PACKAGE/'val_manifest.json','val',(512,896),kind='full');vc=ManifestSegmentation(PACKAGE/'val_manifest.json','val',(512,896),kind='buoy_crop');di=ManifestSegmentation(PACKAGE/'diagnostic_manifest.json','val',(512,896));validate_split_separation(tr,va,vc,di)
assert all(r['source_group']!='modd2_kope81' for r in tr.records)
for i,r in enumerate(tr.records):
 if r.get('origin_dataset')=='MODD2':
  tensor,target=tr[i];assert {0,1}.issubset(set(target.unique().tolist()))
split_policy={'fixed_roles':{'MODD2_kope71':'training: only the 3 explicitly annotated left frames; all other frames unlabelled/unlisted','MODD2_kope81':'development body validation only; entire recording family excluded from training','LaRS_train':'same filtered V1 membership, including existing inhouse_seq_378 images','LaRS_val':'V1 official 198 full frames + 27 diagnostic crop views, byte-identical manifest; inhouse_seq_273 stays val','MODD2_other_recordings':'unassigned, excluded from this package'},'training_started':False,'push_performed':False,'new_parent_images':3,'new_views':6,'new_independent_recording_groups':1,'label_values':{'0':'visible obstacle body','1':'manually reviewed local water, including unambiguous reflection','255':'unlabelled or uncertain; ignored by loss'},'annotation_policy':'1px silhouette uncertainty; ambiguous waterline stripe and top opening ignored. Outside local ROI ignored. Three assistant-drafted polygons, visually checked; not expert ground truth.','validation_selection':'Existing full LaRS val only; kope81 scores reported separately as body coverage, not mIoU model selection. Already inspected development data, not fresh blind test.','limitations':['Recording prefix is conservative grouping, not proof of date/object independence.','Same physical buoy/site may occur in other recordings or LaRS; cross-dataset filming independence not established.','Only one new recording family; limited appearance diversity.','Using selected MODD2 frames for training means whole MODD2 is no longer an untouched independent benchmark.'],'checks':{'train_val_diagnostic_source_groups_disjoint':True,'train_val_diagnostic_exact_hashes_disjoint':True,'original_val_manifest_byte_identical':True,'new_pairs_loaded_and_preprocessed':6}}
sampling=sampling_distribution(tr,sampling_weights(tr));(PACKAGE/'sampling_recipe.json').write_text(json.dumps({'status':'prepared_not_trained','crop_probability':.25,'crop_sampling':'parent_image','expected_distribution':sampling},indent=2))
(OUT/'annotations.json').write_text(json.dumps({'coordinate_basis':'polygons hand traced on 4x original ROI; source coordinates saved explicitly','annotations':annotations,'pixel_counts':body_stats},indent=2))
for path in [OUT/'split_policy.json',PACKAGE/'split_policy.json']:path.write_text(json.dumps(split_policy,indent=2))
print(json.dumps({'counts':{'train_full':sum(r['kind']=='full' for r in tr.records),'train_crop':sum(r['kind']=='buoy_crop' for r in tr.records),'val_full':len(va),'val_crop':len(vc),'body_diagnostic':len(di)},'new_mask_counts':body_stats,'checks':split_policy['checks'],'training_started':False},indent=2))
