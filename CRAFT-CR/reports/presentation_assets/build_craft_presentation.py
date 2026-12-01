from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.dml import MSO_THEME_COLOR

ROOT=Path(__file__).resolve().parents[2]; A=ROOT/'reports/presentation_assets'; OUT=ROOT/'reports/CRAFT_CR_project_presentation.pptx'
r=Presentation();r.slide_width=Inches(13.333);r.slide_height=Inches(7.5)
NAVY='10263F';DARK='142E46';BLUE='1769AA';CYAN='037C80';PURPLE='75469A';ORANGE='B56909';INK='173149';MUTED='51677B';LIGHT='F2F6F9';WHITE='FFFFFF';BORDER='D5E2EC'
def rgb(h):return RGBColor.from_string(h)
def shape(slide,x,y,w,h,fill=WHITE,line=None,rounding=True):
 s=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounding else MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h));s.fill.solid();s.fill.fore_color.rgb=rgb(fill);s.line.fill.background() if not line else None
 if line:s.line.color.rgb=rgb(line)
 return s
def text(slide,x,y,w,h,txt,size=18,color=INK,bold=False,align=PP_ALIGN.LEFT):
 t=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)).text_frame;t.clear();t.word_wrap=True;t.margin_left=Pt(0);t.margin_right=Pt(0);t.margin_top=Pt(0);t.margin_bottom=Pt(0)
 for i,line in enumerate(txt.split('\n')):
  p=t.paragraphs[0] if i==0 else t.add_paragraph();p.text=line;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=rgb(color);p.alignment=align;p.space_after=Pt(5)
 return t
def box(slide,x,y,w,h,title,body,accent=BLUE):
 shape(slide,x,y,w,h,WHITE,BORDER);shape(slide,x,y,.07,h,accent,None,False);text(slide,x+.20,y+.15,w-.36,.38,title,17,accent,True);text(slide,x+.20,y+.60,w-.36,h-.72,body,15,INK)
def line(slide,x1,y1,x2,y2,color=MUTED,width=1.5):
 s=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2));s.line.color.rgb=rgb(color);s.line.width=Pt(width)
 # arrowhead set as DrawingML tail end
 from pptx.oxml.xmlchemy import OxmlElement
 end=OxmlElement('a:tailEnd');end.set('type','triangle');s.line._get_or_add_ln().append(end)
 return s
def head(title,kicker='CRAFT-CR  |  RESEARCH OVERVIEW'):
 s=r.slides.add_slide(r.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(LIGHT)
 shape(s,0,0,13.333,.14,CYAN,None,False);text(s,.50,.26,12,.22,kicker,9,CYAN,True);text(s,.50,.60,12.25,.58,title,27,NAVY,True)
 text(s,.50,7.13,9,.18,'CRAFT-CR  •  Proposed research  •  16 Nov 2026',9,MUTED);text(s,12.2,7.10,.55,.24,str(len(r.slides)),10,MUTED,align=PP_ALIGN.RIGHT)
 return s
def notes(s,txt):s.notes_slide.notes_text_frame.text=txt
def bullet(slide,x,y,w,items,size=19,spacing=.60):
 for i,item in enumerate(items):
  text(slide,x,y+i*spacing,.22,.36,'•',size,CYAN,True);text(slide,x+.30,y+i*spacing,w-.30,.55,item,size,INK)
def node(s,x,y,w,h,title,fill,color=INK,fs=12):
 shape(s,x,y,w,h,fill,BORDER);tf=text(s,x+.04,y+.06,w-.08,h-.1,title,fs,color,True,PP_ALIGN.CENTER);tf.vertical_anchor=MSO_ANCHOR.MIDDLE

def picture(s,p,x,y,w,h):s.shapes.add_picture(str(p),Inches(x),Inches(y),width=Inches(w),height=Inches(h))
# 1
s=r.slides.add_slide(r.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(NAVY)
shape(s,.65,.65,.14,5.95,CYAN,None,False);text(s,1.05,1.15,10.9,1.0,'CRAFT-CR',48,WHITE,True);text(s,1.08,2.30,10.6,1.1,'Cloud removal with optical + SAR data',29,'DBEAF2');text(s,1.08,3.75,9.5,.7,'Problem  •  Prior work  •  Proposed architecture  •  Data',18,'A9C4D2');text(s,1.08,6.55,9,.35,'Research proposal and implementation overview  |  16 Nov 2026',12,'A9C4D2')
notes(s,'Introduce CRAFT-CR as a research architecture for reconstructing multispectral optical images obscured by cloud. We will first explain the problem, then ATT-CR and DeepSARFlood, the actual prepared dataset, and the proposed C3 architecture. The claimed value of our fusion strategy is a hypothesis, not a measured result.')
#2
s=head('The problem: clouds hide information in optical imagery')
box(s,.55,1.55,3.9,2.25,'01  The observation','Clouds and their shadows obscure land-surface details across Sentinel-2 optical bands.',BLUE)
box(s,4.72,1.55,3.9,2.25,'02  A complementary signal','Sentinel-1 SAR can observe through clouds, but measures radar backscatter—not optical colour.',ORANGE)
box(s,8.88,1.55,3.9,2.25,'03  The research task','Predict the 13-band cloud-free optical reference from the cloudy optical + SAR pair.',PURPLE)
shape(s,.55,4.25,12.23,1.25,'E1EDF5');text(s,.85,4.55,11.55,.6,'Question: can the model use SAR when optical information is unreliable, while retaining useful optical detail?',21,NAVY,True)
notes(s,'Cloud cover and shadow make optical imagery incomplete, which matters for land monitoring and other remote sensing tasks. SAR is valuable because cloud does not obscure it in the same way, but it does not directly measure visible light. The supervised learning task uses a paired reference image as a target. The difficulty includes modality differences, timing, registration and unknown cloud coverage. Our question is whether learned fusion helps under a fair comparison, not whether cloud removal is already solved.')
#3
s=head('Our approach: learn to combine two complementary views')
for x,title,body,col in [(.55,'1  Extract','Separate optical and SAR feature streams',BLUE),(3.68,'2  Assess','Infer a learned score and feature reliability',PURPLE),(6.81,'3  Fuse','Combine streams at three spatial scales',CYAN),(9.94,'4  Reconstruct','Decode a 13-band correction',ORANGE)]:box(s,x,1.7,2.84,2.5,title,body,col)
for x in (3.43,6.56,9.69):text(s,x,2.65,.28,.4,'→',22,MUTED,True)
shape(s,.55,4.68,12.23,1.10,'E3EEF5');text(s,.88,4.95,11.6,.56,'Hypothesis: adaptive, multiscale fusion can outperform simpler fusion under identical data and training.',20,NAVY,True)
notes(s,'The optical pathway extracts spectral and contextual features; the SAR pathway extracts features from two radar channels. The model learns a one-channel score M and uses it with both feature streams to produce a learned reliability feature and a per-channel gate at three resolutions. A two-stage decoder predicts a residual to add to the cloudy input. The model does not have an independently validated cloud detector. We compare this design with an ATT-CR source-derived baseline and simpler fusion ablations. Whether it improves performance remains to be established.')
#4
s=head('Paper 1 · ATT-CR: attention for cloud removal')
box(s,.55,1.45,7.35,3.95,'What the authors propose','A five-stage encoder–decoder with Transformer blocks.\n\nATAM combines triangular attention, multi-scale tokens and feature-selection gating; GDFN refines features.',BLUE)
box(s,8.15,1.45,4.62,3.95,'Connection to our work','A1 is our source-derived ATT-CR baseline. For SEN12MS-CR, its input is 2 SAR + 13 optical bands.',CYAN)
text(s,.65,5.87,11.9,.55,'Our A1 uses a PyTorch attention scan; parity with the original compiled CUDA operator is unverified.',15,MUTED)
notes(s,'Paper: Yang Wu et al., ATT-CR: Adaptive Triangular Transformer for Cloud Removal, IEEE JSTARS 2025, DOI 10.1109/JSTARS.2025.3596856. Figure 2 depicts a three-level encoder and two-stage decoder. Each Transformer block uses an adaptive triangular attention module and GDFN. TAN splits heads into forward and reverse triangular directions; multi-scale token branches add spatial context and FSGM modulates features. For SEN12MS-CR the paper states that two SAR and thirteen optical channels are concatenated. In our project A1 instantiates the checked-out source architecture through an adapter, but uses a PyTorch scan instead of the native compiled CUDA operator. Native CUDA numerical parity has not been demonstrated. Our split and training schedule differ from the paper, so this is not an official benchmark reproduction. Sources: https://doi.org/10.1109/JSTARS.2025.3596856 ; https://github.com/wuyang2691/ATT-CR')
#5
s=head('Paper 2 · DeepSARFlood: SAR-based flood mapping')
box(s,.55,1.45,7.35,3.95,'What the authors do','Use SAR-based deep ensembles for flood inundation mapping, including CNN and vision-transformer models.\n\nWeak optical-derived labels help training; ensemble outputs support uncertainty estimation.',ORANGE)
box(s,8.15,1.45,4.62,3.95,'Connection to our work','It motivates treating SAR as a useful information source under cloud cover.\n\nOur SAR encoder is separately designed.',CYAN)
text(s,.65,5.87,11.9,.55,'Different task: flood segmentation ≠ cloud-free optical reconstruction. We do not reuse its weights.',15,MUTED)
notes(s,'Nirdesh K. Sharma and Manabendra Saharia, DeepSARFlood: Rapid and Automated SAR-based flood inundation mapping using Vision Transformer-based Deep Ensembles with uncertainty estimates, Scientific Remote Sensing, 2025, DOI 10.1016/j.srs.2025.100203. The project documentation describes weak flood labels from concurrent optical imagery, CNN/vision-transformer ensembles and uncertainty estimation. Its direct output is flood mapping, not a cloud-free 13-band optical image. We use the work as motivation for extracting information from SAR; our C3 uses its own lightweight residual CNN and does not load DeepSARFlood pretrained weights or implement its ensemble uncertainty. Do not transfer its published flood performance to our cloud-removal task. Sources: https://github.com/hydrosenselab/DeepSARFlood ; https://doi.org/10.1016/j.srs.2025.100203')
#6
s=head('Dataset: real paired optical and radar observations')
box(s,.55,1.45,5.95,2.0,'Frozen mirror subset','512 training patches  •  128 validation patches\n128 reserved candidate-test patches',BLUE)
box(s,6.78,1.45,6.00,2.0,'One sample','Cloudy optical: 13 × 256 × 256\nSAR: 2 × 256 × 256\nReference optical: 13 × 256 × 256',CYAN)
shape(s,.55,3.85,12.23,1.60,'E1EDF5');text(s,.86,4.10,11.6,1.1,'Four seasons  •  16 training scene IDs  •  8 validation scene IDs\nThe candidate test is reserved; this mirror subset is not the official benchmark split.',18,NAVY,True)
notes(s,'The local data is a prepared subset of a SEN12MS-CR mirror. Each paired sample includes 13-band cloudy Sentinel-2, two SAR channels and a 13-band reference. We have 512 training images from 16 scene IDs, 128 validation images from 8 scene IDs, and 128 candidate-test images from 4 scene IDs. Training and validation each include all four seasons. The candidate test is reserved from author-loader training scenes, not the official held-out benchmark. Split checks verify scene ID separation and file hashes, but do not establish independent geography, physical band identities, SAR units, original nodata or subpixel registration. We do not visualize candidate test images in this deck. Source: https://huggingface.co/datasets/Hermanni/sen12mscr ; local reports/phase2b_dataset_report.md')
#7
s=head('Actual dataset example: one training patch')
sid='spring_1_p100'; labels=['Cloudy optical RGB','SAR channel 1 (VV*)','SAR channel 2 (VH*)','Reference optical RGB']
for i,(key,label) in enumerate(zip(('cloudy','vv','vh','reference'),labels)):
 x=.52+i*3.20;picture(s,A/f'{sid}_{key}.png',x,1.65,3.02,3.02);text(s,x,4.82,3.02,.48,label,14,INK,True,PP_ALIGN.CENTER)
text(s,.55,5.58,12.2,.65,'spring:1  •  spring_1_p100  •  RGB bands [3, 2, 1]  •  *channel labels follow source convention',15,MUTED)
text(s,.55,6.30,12.0,.37,'Fixed display: optical 0–0.30 after normalization; SAR 0–2, black to white.',13,MUTED)
notes(s,'This is an actual training sample, spring_1_p100, from the local prepared mirror. These are observations and a dataset reference—not model output. RGB uses zero-based channel indices 3, 2, 1, identical linear 0 to 0.30 display stretch for cloudy and target, and SAR displays the loader-normalized 0 to 2 range in grayscale. The SAR source convention names channel 1 VV and channel 2 VH, but actual mirror physical identity and units are not independently verified. The reference image is the dataset target and may not be perfectly cloud-free at every pixel. These images do not prove co-registration. Dataset sample documentation: reports/sen12mscr_actual_samples.md.')
#8 diagram
s=head('Our proposed C3 architecture · three-scale fusion')
# rows, with aligned nodes
node(s,.45,1.57,1.63,.68,'Optical\n13 × 256²','DFEFFA',BLUE,11)
node(s,.45,3.65,1.63,.68,'SAR\n2 × 256²','FFF0D7',ORANGE,11)
node(s,2.25,1.57,1.25,.68,'Optical\nstem','DFEFFA',BLUE,11)
node(s,2.25,3.65,1.25,.68,'SAR\nstem','FFF0D7',ORANGE,11)
xs=(3.70,5.12,6.54)
for i,(x,c,res) in enumerate(zip(xs,(48,96,192),('256²','128²','64²')),1):
 node(s,x,1.57,1.20,.68,f'Optical {i}\n{c} × {res}','DFEFFA',BLUE,10)
 node(s,x,3.65,1.20,.68,f'SAR {i}\n{c} × {res}','FFF0D7',ORANGE,10)
 node(s,x,2.60,1.20,.62,f'Fusion F{i}','EEE3F5',PURPLE,11)
 line(s,x+.60,2.25,x+.60,2.60,PURPLE);line(s,x+.60,3.65,x+.60,3.22,PURPLE)
for a,b in [((2.08,1.91),(2.25,1.91)),((2.08,3.99),(2.25,3.99)),((3.50,1.91),(3.70,1.91)),((3.50,3.99),(3.70,3.99)),((4.90,1.91),(5.12,1.91)),((4.90,3.99),(5.12,3.99)),((6.32,1.91),(6.54,1.91)),((6.32,3.99),(6.54,3.99))]:line(s,*a,*b)
node(s,2.18,5.14,2.0,.62,'Learned score M','EEE3F5',PURPLE,11);line(s,1.26,2.25,1.26,5.45,PURPLE);line(s,1.26,5.45,2.18,5.45,PURPLE)
text(s,4.33,5.21,3.55,.42,'M conditions all three fusion gates',12,PURPLE,True)
node(s,8.34,2.60,1.23,.67,'Decoder\nD2','DDF4EF',CYAN,11);node(s,9.78,2.60,1.23,.67,'Decoder\nD1','DDF4EF',CYAN,11);node(s,11.24,2.60,1.55,.67,'13-band\nresidual + O','E7EDF4',BLUE,10)
line(s,7.74,2.91,8.34,2.91,CYAN);line(s,9.57,2.91,9.78,2.91,CYAN);line(s,11.01,2.91,11.24,2.91,CYAN)
# F1/F2 skip connections on upper path
line(s,6.32,2.91,6.42,2.91,PURPLE,.8);line(s,6.42,2.91,6.42,4.62,PURPLE,.8);line(s,6.42,4.62,8.95,4.62,PURPLE,.8);line(s,8.95,4.62,8.95,3.27,PURPLE,.8)
line(s,3.70,2.91,3.60,2.91,PURPLE,.8);line(s,3.60,2.91,3.60,4.88,PURPLE,.8);line(s,3.60,4.88,10.39,4.88,PURPLE,.8);line(s,10.39,4.88,10.39,3.27,PURPLE,.8)
text(s,.55,6.21,12.0,.48,'Fusion: F = (1 − G) · O + G · S     |     M and R are learned scores; preservation is OFF',15,INK,True)
mermaid=(A/'craft_cr_architecture.mmd').read_text()
notes(s,'This slide represents the actual implemented C3 computation. The optical encoder uses ATT-CR-inspired attention and GDFN; the SAR encoder uses residual depthwise/pointwise CNN blocks. F1, F2 and F3 are independent scale-specific reliability-conditioned fusion gates. The optical input generates M, which is resized and supplied to all three gates. At each gate, projected optical and SAR features and M create a one-channel learned reliability score R; these feed a channelwise sigmoid gate G, then F=(1−G)O+GS. M and R are not validated physical cloud or SAR reliability probabilities. F3 enters D2 directly, F2 is its skip, and F1 is the D1 skip. A reconstruction head predicts a 13-band residual added to the cloudy optical input. No extra independent post-fusion Transformer stack exists; preservation is disabled for the current common comparison. The editable vector diagram follows the Mermaid source below.\n\nMERMAID SOURCE:\n'+mermaid)
#9
s=head('One forward pass · from inputs to prediction')
steps=[('01','Inputs','Cloudy optical [13,256,256] + SAR [2,256,256]'),('02','Encode','Separate stems; optical attention and SAR residual CNNs'),('03','Score','M = sigmoid(CNN(optical)); learned, not calibrated'),('04','Fuse × 3','Use optical, SAR, M and reliability R to form F1, F2, F3'),('05','Decode','Upsample F3 with F2; then combine with F1'),('06','Reconstruct','Predict Δ and return cloudy optical + Δ: 13 bands')]
for i,(n,t,b) in enumerate(steps):
 y=1.45+i*.82;shape(s,.58,y,.50,.50,CYAN,None);text(s,.62,y+.09,.42,.27,n,12,WHITE,True,PP_ALIGN.CENTER);text(s,1.28,y+.02,1.53,.40,t,17,NAVY,True);text(s,2.95,y+.03,9.7,.44,b,16,INK)
notes(s,'Walk through a batch-one inference. Step 1: load normalized cloudy optical 1×13×256×256 and SAR 1×2×256×256. Step 2: two independent stems and three encoder resolutions create optical and radar feature tensors with channels 48, 96 and 192. Step 3: the score estimator operates only on cloudy optical, with 3×3 convolution, GELU, 1×1 convolution and sigmoid. It is not a supervised cloud detector or MLE fit. Step 4: three gates form fused F1, F2 and F3. The input branch features are projected and weighted by G, where G uses the optical/SAR features, M and R. Step 5: F3 is upsampled, concatenated with F2, reduced and processed by D2; this result is upsampled, concatenated with F1, reduced and processed by D1. Step 6: a final 3×3 convolution yields 13 correction bands and the model adds them to the original normalized cloudy optical input. The optional preservation operation is OFF; no actual ground-truth reference enters the forward pass.')
#10
s=head('What is new—and what we need to demonstrate')
box(s,.55,1.45,5.95,3.80,'Proposed differences','Separate modality encoders\n\nM- and R-conditioned gates at 3 scales\n\nOne decoder reconstructs 13 optical bands',PURPLE)
box(s,6.78,1.45,6.00,3.80,'Research hypothesis','SAR may help where optical features are obscured; optical features may preserve spectral detail.\n\nMultiscale fusion may improve reconstruction.',CYAN)
text(s,.64,5.75,12,.65,'To test: compare A1, B, C1, C2 and C3 with identical frozen data and training protocol.',16,INK,True)
notes(s,'The specific proposed contribution is the combination of a modality-specific optical/SAR encoder and three learnable fusion gates conditioned on the learned M and R scores. C1 tests learned gating without M or R; C2 adds M; C3 adds R; B uses simpler concatenation; A1 is the source-derived original baseline. This comparison can test whether each addition helps under the chosen data and budget. The mechanism is motivated by SAR being complementary under cloud, but SAR reliability and M are uncalibrated learned proxies, and an improvement in model performance is a hypothesis. Parameter counts are not identical and should be reported. The candidate test must remain reserved until decisions are fixed.')
#11
s=head('Evidence, limitations and next steps')
bullet(s,.72,1.50,11.9,[ 'Full-resolution FP32 smoke checks passed for all five models.', 'A1 training began; no finished five-model comparison is available.', 'M is not a validated cloud mask; physical band order and co-registration remain unverified.', 'Evaluate all models fairly; reserve the candidate test until decisions are fixed.' ],17,.85)
shape(s,.60,5.65,12.05,.75,'E2EEF4');text(s,.87,5.86,11.5,.38,'Current claim: a proposed, testable architecture—not a demonstrated performance gain.',17,NAVY,True)
notes(s,'All five model variants completed short full-resolution real-training-sample FP32 and BF16 smoke checks. The checks covered only a few samples from one scene and are not performance estimates. A1 has been trained under the common recipe but the project does not yet have a completed fair five-model comparison. Previous small exploratory crops do not establish the answer; on the earlier small validation set A1 had lower MAE than C3. Cloud score M has no verified cloud-label supervision or calibration. Geographic independence, original physical band order, SAR units, nodata and registration remain unverified for the mirror. Next complete the controlled runs, review validation, then evaluate the reserved candidate test only after decisions are locked. Native ATT-CR CUDA parity is unverified. Do not present mirror subset results as official benchmark replication.')
#12
s=head('References and project evidence')
refs=[('ATT-CR','Wu et al., IEEE JSTARS 2025  •  DOI: 10.1109/JSTARS.2025.3596856'),('DeepSARFlood','Sharma & Saharia, Scientific Remote Sensing 2025  •  DOI: 10.1016/j.srs.2025.100203'),('Dataset','SEN12MS-CR mirror  •  huggingface.co/datasets/Hermanni/sen12mscr'),('Local audit','Phase 1–3C reports; reports/sen12mscr_actual_samples.md')]
for i,(a,b) in enumerate(refs):y=1.50+i*1.05;text(s,.65,y,2.0,.35,a,16,CYAN,True);text(s,2.75,y,9.8,.60,b,16,INK)
notes(s,'References: ATT-CR paper https://doi.org/10.1109/JSTARS.2025.3596856 and source https://github.com/wuyang2691/ATT-CR. DeepSARFlood https://doi.org/10.1016/j.srs.2025.100203 and author repository https://github.com/hydrosenselab/DeepSARFlood. SEN12MS-CR original https://mediatum.ub.tum.de/1554803 and local mirror https://huggingface.co/datasets/Hermanni/sen12mscr. Internal evidence: reports/phase1_architecture_audit.md; phase2a_correctness_report.md; phase2b_dataset_report.md; phase3_gpu_readiness.md; phase3b_final_readiness.md; phase3c_training_protocol.md; sen12mscr_actual_samples.md. The Mermaid architecture source is bundled next to this deck. Sample illustrations are from the training partition and were not model predictions.')
r.save(OUT);print('saved',OUT,'slides',len(r.slides))
