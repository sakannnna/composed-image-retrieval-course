import fs from 'node:fs'
import path from 'node:path'
import {Presentation,PresentationFile} from '@oai/artifact-tool'
import {defineLayoutSlot,fillLayoutSlot,addSlideNumber} from 'file:///~/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations/container_tools/native_layout_slots.mjs'
import {makeSpeakerNotesParagraphs, applyPresentationChartFont} from 'file:///~/.codex/plugins/cache/openai-primary-runtime/presentations/26.1221.11919/skills/presentations/container_tools/artifact_tool_utils.mjs'
const fontPolicy={basis:'design',families:['Microsoft YaHei']},font=fontPolicy.families[0]
const p=Presentation.create({slideSize:{width:1280,height:720}})
const {pics,curves}=JSON.parse(fs.readFileSync('data.json'))
const talk=fs.readFileSync('script.txt','utf8').trim().split(/\r?\n/).map(a=>a.split('|'))
const bg='#FCFCFA',ink='#11233E',blue='#194CBD',warm='#AD421B',green='#006751',mut='#465971',pale='#E6EEFF',peach='#FCEDE3',faint='#EFF2F6',white='#FFFFFF'
const rect=(left,top,width,height)=>({left,top,width,height}),none={style:'solid',fill:'none',width:0}
const st=(pt=18,color=ink,bold=false,alignment='left')=>({typeface:font,fontSize:pt+'pt',color,bold,alignment,verticalAlignment:'middle',wrap:'none',autoFit:'none',insets:{top:0,left:0,right:0,bottom:0}})
const master=p.masters.add('课程答辩'),lay=p.layouts.add('实验讲解');lay.setParentLayoutId(master.id)
const slot=(name,type,index,position,style)=>defineLayoutSlot(lay,{name,type,index,position,style})
const ti=slot('Title','title',0,rect(56,47,1170,76),st(32,ink,true)),su=slot('Subtitle','subtitle',1,rect(58,128,1166,48),{...st(18,mut),verticalAlignment:'top'}),se=slot('Section','body',2,rect(58,15,1164,34),st(13,blue)),fo=slot('Footnote','body',3,rect(58,661,1115,38),st(11,mut))
addSlideNumber(master,{position:rect(1175,661,49,38),style:st(12,blue,true,'right')})
let s,k=0,meta=[],names=0
function tx(t,x,y,w,h,pt=18,c=ink,b=false,a='left',f='none',n='文字'){
 let u=s.shapes.add({name:n==='Title'||n==='Panel heading'?n:n+' '+ ++names,geometry:f==='none'?'textbox':'rect',position:rect(x,y,w,h),fill:f,line:none})
 u.text=t;u.text.style=st(pt,c,b,a);return u
}
function center(t,x,y,w,h,pt=18,c=ink,b=true,f='none'){return tx(t,x,y,w,h,pt,c,b,'center',f)}
function lab(t,x,y,w,pt=18,c=ink){return tx(t,x,y,w,48,pt,c,true,'left','none','Panel heading')}
function conn(a,b,v=false,color=blue){s.shapes.connect(a,b,{kind:'straight',fromSide:v?'bottom':'right',toSide:v?'top':'left',line:{style:'solid',fill:color,width:2.6},tail:{type:'triangle',width:'med',length:'med'}})}
function pic(id,x,y,w,h){let f=pics[id];s.images.add({name:'图片_'+id+'_'+ ++names,alt:path.basename(f),blob:fs.readFileSync(f),fit:'contain',position:rect(x,y,w,h),contentType:f.endsWith('png')?'image/png':'image/jpeg'})}
function cap(id,label,x,y,w,h,c=ink,sz=17){pic(id,x,y,w,h);center(label,x,y+h+4,w,42,sz,c)}
function table(x,y,ws,hs,v,opt={}){
 const ht=v.map((_,i)=>Array.isArray(hs)?hs[i]:hs),sum=a=>a.reduce((u,r)=>u+r,0)
 let t=s.tables.add({rows:v.length,columns:ws.length,columnWidths:ws,left:x,top:y,width:sum(ws),height:sum(ht),values:v})
 t.styleOptions={headerRow:false,firstColumn:false,bandedRows:false,bandedColumns:false,totalRow:false}
 t.borders.assign({style:'solid',fill:bg,width:2.5})
 for(let i=0;i<v.length;i++){
  t.rows[i].height=ht[i]
  for(let j=0;j<ws.length;j++){
   let q=t.getCell(i,j),highlight=opt.hi===j||opt.hr===i,post=opt.post===j,clr=highlight?blue:post?warm:ink
   let [pt,c,b,f,a]=opt.cell?.(i,j)||[]
   q.fill=f??(highlight?pale:post?peach:i===0?'#E3E9F0':i%2?'#F2F5F8':'#EBEFF4')
   q.anchor='center';q.margins={left:opt.pad??15,right:opt.pad??15,top:2,bottom:2}
   q.text.style=st(pt??(i===0?opt.head??16:opt.pt??18),c??clr,b??(i===0||highlight||post),a??(j===0?'left':opt.align??'right'))
  }
 }return t
}
function curve(x,y,w,h,cat,datasets,min,max,step,fmt='0.0',sz=13){
 const sty={typeface:font,fontSize:sz+'pt',fill:mut}
 let chart=s.charts.add('line',{position:rect(x,y,w,h),categories:cat,series:datasets.map(([name,values,color])=>({name,values,valuesFormatCode:fmt==='0%'?'0.00%':'0.000',fill:color,line:{style:'solid',fill:color,width:3.8},marker:{symbol:'circle',size:cat.length>10?4:7},smooth:false})),hasLegend:datasets.length>1,legend:{position:'top',textStyle:{...sty,fill:ink}},xAxis:{textStyle:sty,tickLabelInterval:cat.length>10?4:1},yAxis:{min,max,majorUnit:step,numberFormatCode:fmt,textStyle:sty,majorGridlines:{style:'solid',fill:'#CED6E2',width:1}}})
 applyPresentationChartFont(chart,{fontFamily:font})
}
const C='experiments/cir_pilot/results/',F=C+'固定验证_20261118/',S=C+'成对训练与新场景验收_20261126/实验结果.md',M=C+'单双图机制诊断_20261209/',P=C+'属性干预与迁移_20261209/',T=C+'双路学习重排_20261209/',U=C+'全库多路召回_20261209/',X=C+'抗捷径检索_20261209/',I='experiments/icar_20261229/',IC=I+'实验报告.md',SC='experiments/scale_20261229/',PH=I+'实拍逐对核验.html，种子 41，第 19 对，w0055 和 w0057。',tr='选题调研/组合图像检索/'
const times=['0:00','0:25','1:05','1:50','2:25','3:10','3:50','4:30','5:10','5:55','6:40','7:20','7:50']
function page(title,sub,foot,sources){
 k++;s=p.slides.add(k===1?{}:{layoutId:lay.id});s.background.fill=bg
 const sect=k<=4?'检索任务与对照题':k<=6?'视觉属性实验':k<=8?'商品检索与跨域验证':k<=12?'指令与属性约束':'答疑备查　'+talk[k-1][1]
 if(k>1)for(let [a,b] of [[ti,title],[su,sub],[se,sect],[fo,foot]])fillLayoutSlot(s,a,b)
 let [brief,cue,say]=talk[k-1];let extra=k>12?brief:(k<7?'第一位':'第二位')+'　'+times[k-1]+'–'+times[k]+'　'+cue
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues:[say,extra],sources})
 meta.push({title,sub,foot,sources,say,cue,brief,extra})
}
const H='What\'sUp 实拍图库，种子 41–45 分别计分后取均值。'
page('图文组合检索','','',[PH,IC+'，实拍示例。中文指令按原意简写。'])
tx('计算机视觉课程答辩',58,19,560,38,15,blue,true)
tx('成员　成员　成员　成员',687,19,536,38,14,mut,false,'right')
tx('图文组合检索',54,61,490,84,43,ink,true,'left','none','Title')
tx('多一句位置要求，该选哪张照片？',562,76,661,62,24,ink,true,'right')
;['ref','A','B'].forEach((id,i)=>cap(id,['参考图　墨镜在右侧','A　碗在右侧','B　碗在左侧'][i],56+396*i,163,376,282,[ink,blue,warm][i],19))
for(let i=0;i<2;i++){
 let y=516+68*i;tx(['第一问','第二问'][i],107,y,152,58,18,mut,true)
 tx('把墨镜换成碗',285,y,233,58,25)
 if(i)tx('并移到扶手椅左侧',521,y,408,58,25,warm,true)
 tx(i?'选 B':'选 A',972,y,203,58,26,i?warm:blue,true,'right')
}
page('初检漏掉的照片，复核也选不到','我们复现了 LinCIR 和 SEARLE-XL，再用千问逐张复核 LinCIR 找到的前十名','MA-CIR 留出集共 1,621 问。图示取第 0 号查询，展示两张候选。复核按千问的肯定与否定回答分差排序。',[tr+'05_首次实跑结果.md',F+'README.md',F+'same_reference_pairs_review.json，查询 0。',F+'candidate_coverage.json'])
{
 const a=center('参考图和指令',56,203,241,64,18,ink,true,faint),b=center('LinCIR 全库检索',349,203,272,64,18,ink,true,faint),c=center('Qwen 复核前十名',674,203,291,64,18,blue,true,pale),d=center('重新排序',1018,203,206,64,18,blue,true,pale)
 conn(a,b);conn(b,c);conn(c,d)
 cap('dog3','“在左侧加一只狗”',56,295,241,160,ink,16)
 cap('dog1','初检第一，狗在右侧',352,295,266,160,warm,16)
 cap('dog2','初检第二，狗在左侧',685,295,266,160,blue,16)
 center('狗在左侧　第 2\n狗在右侧　第 5',997,302,245,154,17,blue)
 tx('1,621 问中，194 问的目标没进前十。',57,554,596,72,20,ink,true)
 tx('首位命中率从 25.05% 升到 38.31%。',660,554,564,72,20,blue,true)
}
page('按变化大小选图，能绕过具体的修改要求','我们用一条简单规则做对照。改一项选更像原图的，改两项选差别更大的','合成验收集有 8 个场景、96 对题。每对共用参考图和两张候选，两问都对才计分。',[S,'experiments/cir_pilot/data/paired_preservation_20261126/manifest.json，gramophone。'])
;['g0','g2','g3'].forEach((id,i)=>cap(id,['参考图','A　只换喇叭','B　再换白底座'][i],56+i*246,194,224,224,[ink,blue,warm][i]))
tx('第一问只换喇叭颜色，选 B 就多改了底座。',58,495,722,55,20)
tx('第二问还要白底座，选 A 就漏改了底座。',58,552,722,55,20)
lab('一问改一项，另一问改两项',819,188,403,18)
tx('61 / 64 对',817,240,402,80,36,blue,true)
lab('两问都只改一项',819,340,407,18)
pic('g2',819,401,118,118);pic('g1',953,401,118,118)
center('改喇叭',819,521,118,35,15);center('改底座',953,521,118,35,15)
tx('0 / 32 对',818,558,396,82,36,warm,true)
page('物体要选对，位置也要放对','把木椅左边这本书放到扶手椅右边。六张候选中，下面列出三张','What\'sUp 受控六选一，共 384 问。整句答对 209 问，分项答对 320 问。并列第一按错计。',[X+'README.md，第一组与主表。',X+'results.json，g00，c8ba832a05802bf8。'])
;['book','bookU','bottleR','bookR'].forEach((id,i)=>cap(id,['参考图','书在椅面上','瓶子在右侧','书在右侧'][i],56+i*296,202,280,210,i===3?blue:ink,18))
;['','位置错了','物体错了','两项都对'].forEach((q,i)=>{if(i)center(q,56+i*296,457,280,44,17,i===3?blue:warm)})
tx('千问整句判断',61,545,261,79,21,mut,true);tx('54.43%',319,533,245,96,36,ink,true)
tx('分别核对后合并打分',603,545,347,79,21,blue,true);tx('83.33%',944,533,277,96,36,blue,true,'right')
page('第二张图会影响模型对第一张图的回答','只问“第一张图里的小物体是什么？”　单独看第一张图时，千问回答的首词是 book','Qwen3-VL-2B，48 组。两条曲线分别替换第二张图的全部视觉向量或最后一个提示词元的向量。正值表示原首词更可能出现。',[P+'README.md，具体替换实验。',P+'intervene.json，g00。'])
{
 const ys=[235,446]
 ;['第一张图','第二张图','提示末位'].forEach((t,i)=>center(t,[58,239,431][i],179,[158,158,181][i],43,16,i===1?warm:i===2?blue:mut))
 let prompts=[]
 ys.forEach((y,i)=>{
  pic('book',58,y,158,118.5);pic(i?'bottleR':'bookR',239,y,158,118.5)
  center('书',58,y+121,158,42,16,mut)
  center(i?'瓶子，冲突':'书，匹配',231,y+121,174,42,16,i?warm:blue)
  prompts.push(center(i?'替换后继续算':'取出向量',431,y+24,181,70,17,blue,true,pale))
 })
 conn(prompts[0],prompts[1],true)
 tx('同层复制',535,350,117,48,14,blue,true)
 lab('原首词的平均对数概率增量',663,178,563,19)
 curve(653,239,568,314,['第12层','第16层','第21层','第25层'],[['第二图视觉位置',[.373,.264,.164,.124],warm],['提示末位',[.013,.097,.219,.306],blue]],0,.4,.1)
 tx('在较深的两层，替换提示末位影响更大。',662,569,568,60,18,blue,true)
}
page('提问的属性不同，照片的相似度也会变','每张照片单独输入，分别问物体和位置。取提示末位的向量，用余弦相似度比较','左图为校准例。按家具转换方向分组。核验有 96 问，每问 3 张保留图与 3 张违反图两两比较，共 864 次，并列记半胜。',[M+'README.md，第 3 节。',M+'metrics.json，L21 与 swapped_check。',M+'ranking.json，g00，c8ba832a05802bf8，第 21 层，书 0.988645，瓶子 0.974797。'])
lab('问物体时，哪张图和参考图更像？',57,206,640,20)
;['book','bookR','bottleR'].forEach((id,i)=>cap(id,['参考图','仍然是书','换成瓶子'][i],56+i*216,278,201,151,[ink,blue,warm][i],17))
center('与参考图相比',56,475,201,51,16,mut);center('0.989',272,475,201,51,23,blue);center('0.975',488,475,201,51,23,warm)
tx('书排在瓶子前面就算赢。换成问位置后，\n仍用这条标准，检查提问本身对排序的影响。',57,542,667,95,18,ink)
lab('24 组选出第 21 层',750,205,475,21)
tx('另 24 组核验属性比较胜率',751,260,473,47,17,mut)
table(747,332,[295,180],[62,84,84],[['提示中的属性','胜率'],['与判分属性一致','94.68%'],['物体和位置对调','63.19%']],{hr:1,pt:17,cell:(i,j)=>i&&j?[23,i===1?blue:warm,true]:[]})
tx('胜率只衡量单项属性的排序。',750,572,475,47,17,blue,true)

function trunk(y,last){
 let nodes=['参考图和整句指令','LinCIR 和 MagicLens','融合后取前 20',last].map((t,i)=>center(t,[56,350,704,1014][i],y,[243,303,259,210][i],65,17,i===3?blue:ink,true,i===3?pale:faint))
 for(let i=1;i<4;i++)conn(nodes[i-1],nodes[i])
}
page('用整句搜两次，再学习怎样调整名次','真实上衣的两段描述都在说黑色，一段补充字的颜色，另一段补充字的内容','上衣示例来自 FashionIQ 第 1670 号查询。用 678 道上衣题训练重排网络，换到 Fashion200K 裤装测试，种子 41。',[U+'rows.json，i=1670，B003RKKF2I / B00BT0SHEQ。',T+'README.md','experiments/cir_pilot/scripts/transfer_rank.py'])
trunk(193,'学习修正量')
pic('t1',76,284,190,181);center('参考上衣',56,458,243,42,16)
center('“黑色，印着黄色的字”\n“黑色，印着乐队名”',318,284,369,98,18,ink)
center('LinCIR　第 29 名\nMagicLens　第 1 名',322,401,360,88,18,mut)
pic('t2',750,279,167,171);center('目标融合后排第 4',697,460,273,42,16,blue)
center('两路分数和名次\n加上属性相似度',970,282,251,89,16,ink)
center('千问提供属性信息\n只训练 256 个参数',969,398,254,88,16,blue)
tx('冻结两路检索器和千问。每路在全库标准化后取平均，再由小网络给融合底分加上修正量。',58,517,1168,50,18,ink)
tx('裤装 394 问，前五命中从 69 问增至 98 问。净增 29 问，其中 27 问是换色。',58,579,1168,60,20,blue,true)
page('扩充训练数据后，模型仍常把同一张图排在前面','从 678 道上衣题扩充到 21,944 道服装和自然场景人工题后，八个图库中七个的前五命中率均值上升','左图为 What\'sUp 第 19 对，种子 41，只列两张目标图。右侧为种子 41–45 的均值，400 对中有 268 对满足入围条件。',[SC+'实验报告.md，跨域结果。',PH,IC+'，第一节。',I+'results/paired_audit.csv'])
lab('原跨域模型的两份前 20 名单',58,190,670,20)
;[259,452].forEach((y,i)=>{
 tx(i?'第二问':'第一问',58,y+4,199,46,18,mut,true)
 tx(i?'还要移到左侧':'只换成碗',58,y+55,205,45,18,ink,true)
 tx(i?'应当 B 在 A 前':'应当 A 在 B 前',58,y+107,204,40,15,mut)
 cap('B',i?'B　第 9 名':'B　第 5 名',291,y,191,143,warm,16)
 cap('A',i?'A　第 13 名':'A　第 11 名',534,y,191,143,blue,16)
 center('先于',480,y+43,56,46,14,mut)
})
lab('268 对题的两份名单都含 A 和 B',793,218,435,17)
tx('87.2%',789,277,432,118,55,warm,true)
tx('模型两次都偏向同一张目标图，\n没有随指令交换顺序。',793,401,436,108,19,ink,true)
tx('五次训练平均为 233.6 对',794,540,431,58,18,mut)
page('位置越像原图，第一问加分，第二问减分','比较参考图和候选图时，指令决定哪些属性应该相似，哪些属性应该改变','What\'sUp 第 19 对。第一问保留相对位置，第二问指定左侧。下图为同一图库的另一张真实候选。',[PH,IC+'，第三节。',I+'signals.py'])
table(56,193,[342,240,312,274],[65,82,82],[['指令','物体','位置','家具'],['第一问　只换成碗','换成碗','保留右侧','保留扶手椅'],['第二问　还要移到左侧','换成碗','改到左侧','保留扶手椅']],{align:'center',pt:19,cell:(i,j)=>j===2?[i?21:17,i===2?warm:blue,true,i===2?peach:pale]:[]})
cap('on','碗在椅面上',56,446,214,160,ink,15)
tx('只换物体时，位置越像原图，得分越高。',315,450,867,52,20,blue,true)
tx('还要移动时，位置越像原图，得分越低。',315,506,867,52,20,warm,true)
tx('椅面上的碗也离开了右侧，还得检查它是否真的到了左侧。',315,581,897,52,19,ink)
page('怎样把“移到左侧”变成候选图的分数？','规则从英文指令中提取要保留和修改的属性。每次只输入一条指令，两问配对仅用于评测','冻结基础模型，用第 21 层向量比较位置。通用修正的 9 个系数用 21,944 道人工题拟合，字段修正的 4 个系数用 12 个合成场景的 288 问拟合。',[IC+'，第三节。',I+'language.py、signals.py、infer.py',I+'synthetic/lock.json'])
trunk(187,'原跨域底分')
{
let a=center('解析英文指令',56,300,243,66,17,blue,true,pale),b=center('通用修正',350,300,194,66,17,blue,true,pale)
conn(a,b)
tx('CLIP 分别匹配新旧短语，按指令调整分数',577,298,642,71,18)
let d=center('to the left of\n位置改到左侧',56,421,243,90,16,warm,true,peach),e=center('字段修正',350,430,194,72,17,warm,true,peach)
conn(a,d,true,warm);conn(d,e,false,warm)
tx('保留位置时加上相似度，要求移动时减去相似度',577,403,652,52,17,ink)
tx('核对新值　CLIP 匹配“左侧”，千问看单图判断是否在左侧',577,462,652,52,16.5,ink)
center('候选总分  =  原跨域底分  +  通用修正  +  字段修正',56,553,1168,78,23,ink,true,faint)
}
page('首轮成对通过率升至 25.67%，补测升至 65.67%','第一问 A 在 B 前、第二问 B 在 A 前就算通过。其他照片仍可能排在它们前面',H+'全库前五按三种操作的 1,200 问统计。全部 400 对中，补测平均有 69 对两问都拿第一。',[IC+'，主表与第三节。',I+'results/paired_audit.csv',I+'results/whatsup_scale.json'])
table(56,203,[418,224,247,279],[76,113,105],[['What\'sUp 实拍','原跨域','首轮锁定','事后尺度补测'],['两问次序都对（268 对）','5.52%','25.67%','65.67%'],['全库前五命中（1,200 问）','58.12%','71.50%','70.92%']],{hi:2,post:3,pt:19,head:18,pad:19,cell:(i,j)=>i&&j?[i===1?31:24,undefined,i===1||j>1]:[]})
tx('首轮',57,522,120,50,18,blue,true);tx('采用合成训练集的统一尺度，同一问里候选的位置分差距很小。',195,522,1007,50,18)
tx('补测',57,581,120,50,18,warm,true);tx('保持系数不变，改在每问的 20 张候选图内，按属性和证据来源分别标准化。',195,581,1020,50,18)
page('首轮让两只碗换了顺序，补测让正解排到第一','第一问只换成碗，应该选 A。第二问还要移到左侧，应该选 B','What\'sUp 第 19 对，种子 41。下表只展示这一对的实际名次。首轮两问的第一名都是椅面上的碗。',[PH,I+'results/paired_audit.csv，armchair-03，i=54，j=56。'])
;['ref','A','B','on'].forEach((id,i)=>cap(id,['参考图　右侧墨镜','A　右侧的碗','B　左侧的碗','首轮都选了椅面上的碗'][i],56+296*i,183,280,210,[ink,blue,warm,ink][i],16))
table(56,463,[357,265,266,280],[52,65,65],[['正解名次','原跨域','首轮锁定','事后尺度补测'],['第一问　A 右侧的碗','第 11 名','第 2 名','第 1 名'],['第二问　B 左侧的碗','第 9 名','第 2 名','第 1 名']],{hi:2,post:3,pt:19,head:16,cell:(i,j)=>j===0&&i?[18,i===1?blue:warm,true]:[]})

page('局部特征依赖画面对齐，查询微调也有迁移代价','复现 LinCIR 和 SEARLE-XL 时，MA-CIR 用 100 问试跑，CIRCO 用全部 220 条公开验证题','左表为已多次查看的 MA-CIR 留出集，固定前十。右表只看初检，LoRA 用 292 道开发题训练，CIRCO 允许多张相关图。',[tr+'05_首次实跑结果.md',tr+'06_CIRCO实跑结果.md',C+'语义变化_20261123/进一步研究实测.md',C+'查询编码器微调_20261124/实验结果.md'])
lab('局部复核能否改善同底图排序？',58,196,555,20)
lab('微调后的检索器能否迁移？',667,196,552,20)
table(56,263,[333,224],57,[['MA-CIR，1,621 问','首位命中'],['LinCIR','406'],['加入千问复核','621'],['再加方向和轮廓','793'],['再核对对象变化','876']],{hr:4,pt:17})
table(668,263,[188,184,184],[57,68,68],[['初检方法','MA-CIR 前十','CIRCO 精度'],['LinCIR','1,427','12.27%'],['普通 LoRA','1,557','10.25%']],{pt:17,head:15,pad:11,cell:(i,j)=>i===2&&j?[18,j===1?blue:warm,true]:[]})
tx('CIRCO 使用 mAP@10。\n微调增加了本库覆盖，跨库精度却下降。',668,464,560,93,17,mut)
tx('拍摄角度变化时，背景差异也会进入局部框。固定候选后，可以单独检查排序有没有用对指令。',57,579,1167,63,17.5,blue,true)
page('固定两张候选，交换参考图和修改要求','两问都只改一项。换一张参考图后，同一条指令的正确答案也随之交换','20 个合成场景，每个场景重组两次，共 40 组、160 问。各问独立打分，四问都对才通过。交互模型按场景留一验证。',[C+'交叉四问_20261209/README.md',C+'交叉四问_20261209/results.json，gramophone。'])
cap('g2','候选 A',56,232,167,167,blue);cap('g1','候选 B',241,232,167,167,warm)
tx('两张候选固定。\n每次只给一张参考图\n和一句修改要求。',59,478,347,132,17,mut)
center('参考图',433,197,144,49,16,mut);center('改喇叭',590,197,120,49,16,mut);center('改底座',724,197,120,49,16,mut)
;['g0','g3'].forEach((id,i)=>{
 let y=263+i*183;pic(id,439,y,139,139)
 for(let j=0;j<2;j++)center(i===j?'A':'B',591+j*134,y,120,139,36,i===j?blue:warm)
})
table(859,222,[167,94,104],61,[['方法','单题','整组'],['LinCIR','85','0'],['MagicLens','80','0'],['CLIP4Cir','87','0'],['交互模型','87','4']],{hr:4,pt:15.5,head:15,pad:10})
tx('即使单题都答对 87 问，\n整组表现也有差异。',859,543,360,89,16,mut)
page('六张候选中，只有一本书在扶手椅右侧','把木椅左边的书放在扶手椅右边。下方按物体和位置重排展示全部候选','What\'sUp 第 1 组，48 组共 384 问。两种语序均计分，首位并列算错。分项法使用模板解析、保留项判断和指定值核验。',[X+'README.md',X+'results.json，g00。'])
;['左侧','椅面上','右侧'].forEach((v,j)=>center(v,55+219*j,182,204,45,17,j===2?blue:mut))
;['bookL','bookU','bookR','bottleL','bottleU','bottleR'].forEach((id,i)=>cap(id,['书','书','书，正确','瓶子','瓶子','瓶子'][i],56+219*(i%3),237+201*Math.floor(i/3),204,153,i===2?blue:ink,15))
table(743,193,[243,102,137],55,[['六选一','答对','正确率'],['SEARLE','127','33.07%'],['LinCIR','133','34.64%'],['CLIP4Cir','128','33.33%'],['MagicLens','142','36.98%'],['千问只核对新值','180','46.88%'],['千问整句判断','209','54.43%'],['千问分项核对','320','83.33%']],{hr:7,pt:16,head:15,pad:10})
page('双图替换测回答变化，单图选层看属性比较','双图实验每次只替换一个解码块输出处的指定向量。单图实验另按家具转换方向分组','按家具转换方向编号分组。0、2、4 校准，1、3、5 核验，各 24 组、96 问，共用 48 张照片。核验时第 21、25、26 层胜率并列。',[P+'README.md，替换层表。',M+'metrics.json，summary.L1–L28 的 cal 和 check。',M+'README.md，第 3 节。'])
lab('双图干预的原首词对数概率增量',56,191,523,18)
table(56,260,[83,157,141,128],56,[['层','第二图','提示末位','第一图'],['12','+0.373','+0.013','0'],['16','+0.264','+0.097','0'],['21','+0.164','+0.219','0'],['25','+0.124','+0.306','0']],{hi:2,pt:16,head:15,pad:10})
tx('两列图像均替换全部视觉位置。\n第一图不变，替换后增量为零。',57,554,513,88,16,mut)
lab('单图逐层比较胜率（横轴为解码层）',608,191,615,18)
curve(600,247,624,285,curves[0].map((_,i)=>String(i+1)),[['校准组',curves[0],blue],['核验组',curves[1],warm]],.4,1,.15,'0%',12)
tx('校准最高并列取较早层，选第 21 层。\n核验胜率为 94.68%，末层（第 28 层）为 91.90%。',608,541,616,101,16,ink)
page('拆句在合成题上有效，真实上衣更适合保留整句','合成题用 12 个场景训练、8 个场景验收。上衣保留原始英文描述，首位按官方指定商品计','早期四种方法共用各自任务的候选，上衣固定 LinCIR 前十。后续双路重排另按关联商品分组，训练 1,497 问、开发 354 问。',[S,C+'真实商品多改与漏改_20261126/实验结果.md',U+'README.md',T+'README.md','experiments/cir_pilot/scripts/transfer_rank.py'])
lab('在同一打分方式下比较训练前后',56,198,605,18)
table(56,262,[233,171,185],56,[['方法','合成 96 对','上衣 1,851 问'],['原整句模型','59 对','199 问'],['整句追加训练','65 对','219 问'],['拆句固定打分','72 对','125 问'],['拆句再训练','76 对','126 问']],{pt:16,head:15,pad:10,cell:(i,j)=>i===2&&j===2||i===4&&j===1?[17,blue,true,pale]:[]})
tx('合成题要求两问都对，上衣统计首位命中。',57,563,597,65,16,mut)
lab('保留整句后，固定前 20 个名额',694,198,531,18)
tx('1,851 问中目标入围的次数',695,254,523,47,16,mut)
tx('LinCIR  690　 MagicLens  796　 融合  835',694,303,538,54,16.5,blue,true)
tx('用 678 道入围训练题拟合小网络，\n另用 157 道入围开发题选择轮次。',694,386,525,98,17)
tx('14 维输入、16 个隐藏单元、1 个修正量。\n用 3 倍融合分加修正量，计算列表交叉熵。',694,512,536,111,16,mut)
page('裤装前五净增 29 问，换色贡献了 27 问','394 问来自 197 对裤装，每对正反各搜一次。各方法用同一批前 20 名，只有 120 问的目标入围','Fashion200K 裤装，3,072 件商品，种子 41。指令根据标题差异构造。个例取记录 i=332，颜色以标题为准。',[T+'README.md',T+'rows.json，i=332，90417960 / 90416871。',T+'summary.json'])
table(56,212,[292,145,145,145],61,[['排序方法','首位','前五','前二十'],['直接融合','34','69','120'],['只用两路分数和名次','39','78','120'],['去掉属性','52','88','120'],['去掉显式分歧','57','99','120'],['完整模型','51','98','120']],{hr:5,pt:17,head:16})
tx('另有 274 问没入围，重排无法改变这部分结果。',57,592,727,52,17,mut)
lab('换色题占 334 / 394',825,190,400,19)
tx('换色题前五从 66 问增至 93 问。\n其余 60 问中只有 8 问入围。',824,247,405,92,16)
cap('p1','参考商品',836,356,155,188,ink,15);cap('p2','指定商品',1027,356,155,188,blue,15)
tx('红色换黑色，目标从第 10 升至第 1。',803,597,421,49,15,blue,true)
page('七个图库的前五命中率均值上升，同源扩充增幅较小','人工跨域版使用 21,944 问。最大混合版加入自动构造题，共 24,617 问，只有 MIT-States 超过人工跨域版','各列为种子 41–45 的全量 R@5 均值。跨域版还调整了领域权重和开发集。相对 678 题版，四库的配对 95% 区间完全高于零。',[SC+'实验报告.md',SC+'results/general/transfer.csv',SC+'results/general/means.csv，CIRR 同源学习曲线。'])
{
 const csv=f=>fs.readFileSync('../../../'+SC+'results/general/'+f+'.csv','utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split(','))
 const trans=csv('transfer'),rr=csv('means').filter(r=>/^cirr[0-9]+$/.test(r[0])&&r[2]==='cirrval')
 let data=Object.entries({cirrval:'CIRR',mitval:'MIT-States',macir:'MA-CIR',whatsup:'What\'sUp',zapval:'鞋类',pants:'裤装',skirts:'半身裙',shirt:'衬衫'}).map(([key,label])=>[label,...['old678','human_balanced','all_sources'].map(m=>Number(trans.find(r=>r[0]===m&&r[2]===key)[7]).toFixed(2)+'%')])
 table(56,196,[164,133,164,167],50,[['图库','上衣 678','人工跨域','最大混合'],...data],{pt:15.5,head:15,pad:11,hi:2})
 lab('只用 CIRR 训练时的前五命中率',733,191,489,18)
 curve(718,251,506,265,rr.map(r=>r[1]),[['CIRR',rr.map(r=>+r[7]/100),blue]],.694,.702,.002,'0.0%',11.5)
 tx('训练题数从 678 增至 18,136，\n前五命中率从 69.59% 升至 70.04%。',724,538,500,97,17,ink)
}
page('修正分要对应指令，学出的权重与配平等权表现接近','同一候选换用另一问的修正分，成对通过数大幅下降。保持修正强度相近时，等权也能取得接近的成绩','左侧为 What\'sUp 事后补测，268 对、五种子均值。交换通用和字段修正之和。右侧用原图重写 150 条英文指令，核对改留操作和新值。',[IC+'，第四节及改写压力测试。',I+'results/common_summary.csv',I+'results/scale_control.csv',I+'results/rewrite/parse.csv',I+'challenge/rewrites.json，i=55。'])
lab('两问的相对次序都正确',56,201,550,19)
table(56,266,[346,199],65,[['补测对照','通过对数'],['学习权重','176.0'],['交换两问的修正分','5.2'],['等权，配平系数总和','173.6'],['等权，逐问配平标准差','183.2']],{pt:17,hr:1,cell:(i,j)=>i===2&&j?[19,warm,true,peach]:[]})
tx('等权配平借用了学习版的系数或分数尺度。',58,598,550,45,15,mut)
lab('换一种说法，规则容易漏掉条件',657,201,565,19)
tx('“Give the bowl the spot the sunglasses had\nrelative to the armchair.”',658,256,565,90,17,blue,true)
tx('意思仍是让碗放在墨镜原来的位置。\n原规则没能完整提取这条指令的要求。',658,354,566,95,17)
table(657,469,[313,253],55,[['解析方式','完整正确 / 150'],['原规则','1'],['规则优先，千问补充','81']],{pt:16,head:15})
if(k!==20)throw Error(k)
fs.writeFileSync('meta.json',JSON.stringify(meta))
await(await PresentationFile.exportPptx(p)).save('raw.pptx')

